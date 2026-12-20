import pickle

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.special import expit

from .config import NN_CATS
from .features import make_block, numeric_columns
from .gbdt import cb_logits, lgb_logits
from .neural import cat_codes, cat_encode, cat_vocab, nn_logits, quantize_block


def single_row_inputs(ws, n_groups=3, rows_per_group=100, seed=2026):
    """Rebuild every model input for sampled test rows from one-row Arrow tables."""
    cfg = ws.cfg
    pf = pq.ParquetFile(cfg.test_path)
    num_cols = numeric_columns(pf.schema_arrow)
    rgs = cfg.test_row_groups if cfg.test_row_groups is not None else list(range(pf.metadata.num_row_groups))
    starts = np.cumsum([0] + [pf.metadata.row_group(r).num_rows for r in rgs][:-1])
    rs = np.random.RandomState(seed)
    vocab = cat_vocab(cfg.work, ws.n_tr)
    pick, xs, es, cs = [], [], [], []
    for gi in sorted(rs.choice(len(rgs), min(n_groups, len(rgs)), replace=False)):
        t = pf.read_row_group(rgs[gi])
        for r in np.sort(rs.choice(t.num_rows, rows_per_group, replace=False)):
            one = t.slice(int(r), 1)
            xb, _, eb = make_block(one, num_cols)
            xs.append(xb[0, ws.col_of])
            es.append(eb[0])
            cs.append(cat_encode(pl.from_arrow(one.select(NN_CATS)), vocab)[0])
            pick.append(int(starts[gi] + r))
        del t
    return np.array(pick), np.stack(xs), np.stack(es), np.stack(cs)


def serve_logits(ws, key, model, X, Q, C, E):
    if key == "lgb":
        return lgb_logits(ws, model, X)
    if key == "cb":
        return cb_logits(ws, model, X, C)
    return nn_logits(ws, model, Q, C, E)


def serving_check(ws, models, weights, tol=1e-3):
    """Max |single row - batch| for every input and output; raises if any exceeds tol."""
    work = ws.cfg.work
    pick, Xs, Es, Cs = single_row_inputs(ws)
    Xb = np.asarray(ws.X_te[pick])
    Eb = np.asarray(np.load(work / "te_emb.npy", mmap_mode="r")[pick])
    Cb = cat_codes(work, ws.n_tr)[1][pick]
    Qs = quantize_block(Xs, pickle.load(open(work / "q_edges.pkl", "rb")))
    Qb = np.asarray(np.load(work / "te_Q.npy", mmap_mode="r")[pick])
    checks = {
        "features": float(np.nanmax(np.abs(np.where(np.isnan(Xs) & np.isnan(Xb), 0, Xs - Xb)))),
        "missing pattern": float((np.isnan(Xs) != np.isnan(Xb)).sum()),
        "embeddings": float(np.abs(Es.astype(np.float32) - Eb.astype(np.float32)).max()),
        "categorical codes": float(np.abs(Cs - Cb).max()),
        "nn quantile codes": float(np.abs(Qs.astype(int) - Qb.astype(int)).max()),
    }
    n = len(pick)
    one_by_one = {
        k: np.concatenate(
            [serve_logits(ws, k, m, Xs[i : i + 1], Qs[i : i + 1], Cs[i : i + 1], Es[i : i + 1]) for i in range(n)]
        )
        for k, m in models.items()
    }
    batched = {k: serve_logits(ws, k, m, Xb, Qb, Cb, Eb) for k, m in models.items()}
    for k in models:
        checks[f"{k} logit"] = float(np.abs(one_by_one[k] - batched[k]).max())
    single = expit(sum(weights[k] * one_by_one[k] for k in models))
    batch = expit(sum(weights[k] * batched[k] for k in models))
    checks["blend probability"] = float(np.abs(single - batch).max())
    for name, value in checks.items():
        print(f"  {name:20s} {value:.2e}")
    assert max(checks.values()) < tol, "single-row predictions differ from the batch pipeline"
    print(f"serving check passed on {n} test rows scored one at a time")
    return checks
