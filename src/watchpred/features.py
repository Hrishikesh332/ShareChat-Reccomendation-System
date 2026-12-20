import gc
import json

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import CAT_COLS, DRIFT_DROP, NON_FEAT, POST_EMB, RATIO_PAIRS, STRONG_PAIRS, TS_COLS, USER_EMB, WATCH_COLS
from .utils import elapsed


def list_to_np(col, d=32):
    """Arrow list column -> (n, d) float32 matrix and a mask of rows whose vector is missing."""
    n = len(col)
    out = np.zeros((n, d), np.float32)
    miss = np.ones(n, bool)
    pos = 0
    for chunk in col.chunks:
        m = len(chunk)
        lens = pc.list_value_length(chunk).fill_null(0).to_numpy(zero_copy_only=False)
        flat = chunk.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        ok = lens == d
        if ok.all():
            out[pos : pos + m] = flat.reshape(m, d)
        else:
            starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
            for i in np.where(ok)[0]:
                out[pos + i] = flat[starts[i] : starts[i] + d]
        miss[pos : pos + m] = ~ok
        pos += m
    return out, miss


def make_block(t, num_cols, extra=None):
    """Features of every row of an Arrow table from that row alone; `extra` columns are appended as given."""
    req = t.column("feature1").cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.float64) / 1000.0
    cols, names, raw = [], [], {}
    for c in num_cols:
        x = pc.cast(t.column(c), pa.float64()).to_numpy(zero_copy_only=False)
        if c in TS_COLS:
            x = np.where(x > 1e11, x / 1000.0, x)
            cols.append((req - x) / 3600.0)
            names.append(f"age_{c}")
        else:
            raw[c] = x
            if c not in DRIFT_DROP:
                cols.append(x)
                names.append(c)
    dur = np.where(raw["feature54"] > 0, raw["feature54"], np.nan)
    for c in WATCH_COLS:
        cols.append(raw[c] / dur)
        names.append(f"r_{c}_dur")
    for a, b in RATIO_PAIRS:
        den = raw[f"feature{b}"]
        cols.append(np.where(den > 0, raw[f"feature{a}"] / np.where(den > 0, den, 1), np.nan))
        names.append(f"R_{a}_{b}")
    ue = {c: list_to_np(t.column(c)) for c in USER_EMB}
    pe = {c: list_to_np(t.column(c)) for c in POST_EMB}
    for u in USER_EMB:
        a, ma = ue[u]
        cols.append(np.where(ma, np.nan, np.linalg.norm(a, axis=1)))
        names.append(f"n_{u}")
        for p in POST_EMB:
            b, mb = pe[p]
            cols.append(np.where(ma | mb, np.nan, np.einsum("ij,ij->i", a, b)))
            names.append(f"dot_{u[7:]}_{p[7:]}")
    for p in POST_EMB:
        b, mb = pe[p]
        cols.append(np.where(mb, np.nan, np.linalg.norm(b, axis=1)))
        names.append(f"n_{p}")
    for u, p in STRONG_PAIRS:
        a, ma = ue[f"feature{u}"]
        b, mb = pe[f"feature{p}"]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)
        cols.append(np.where(ma | mb, np.nan, cos))
        names.append(f"cos_{u}_{p}")
    cols.append((req % 86400) / 3600.0)
    names.append("hour_frac")
    for name, values in (extra or {}).items():
        cols.append(values)
        names.append(name)
    X = np.empty((t.num_rows, len(cols)), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = c
    emb = np.concatenate([ue[u][0] for u in USER_EMB] + [pe[p][0] for p in POST_EMB], axis=1).astype(np.float16)
    return X, names, emb


def numeric_columns(schema):
    lists = {n for n in schema.names if str(schema.field(n).type).startswith("list")}
    return [n for n in schema.names if n not in lists | set(CAT_COLS) | NON_FEAT]


def request_sizes(path):
    """Number of rows sharing each row's request_id, in file order. Depends on other rows of the file."""
    ids = pl.read_parquet(path, columns=["request_id"])
    return ids.select(pl.len().over("request_id")).to_series().to_numpy().astype(np.float32)


def build_features(path, prefix, work, row_groups=None, request_context=False):
    """Write {prefix}_X.npy (features), {prefix}_emb.npy (raw embeddings), categorical and meta tables."""
    done = work / f"{prefix}_done.json"
    if done.exists():
        return json.loads(done.read_text())
    pf = pq.ParquetFile(path)
    num_cols = numeric_columns(pf.schema_arrow)
    meta_cols = [c for c in ["id", "feature1", "watched"] if c in pf.schema_arrow.names]
    sizes = [pf.metadata.row_group(r).num_rows for r in range(pf.metadata.num_row_groups)]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    rgs = list(range(pf.metadata.num_row_groups)) if row_groups is None else row_groups
    n = sum(sizes[r] for r in rgs)
    req_rows = request_sizes(path) if request_context else None
    X = E = None
    pos, cats, metas = 0, [], []
    for rg in rgs:
        t = pf.read_row_group(rg)
        extra = {"request_rows": req_rows[offsets[rg] : offsets[rg + 1]]} if request_context else None
        xb, names, eb = make_block(t, num_cols, extra)
        if X is None:
            X = np.lib.format.open_memmap(work / f"{prefix}_X.npy", mode="w+", dtype=np.float32, shape=(n, xb.shape[1]))
            E = np.lib.format.open_memmap(
                work / f"{prefix}_emb.npy", mode="w+", dtype=np.float16, shape=(n, eb.shape[1])
            )
        X[pos : pos + len(xb)] = xb
        E[pos : pos + len(xb)] = eb
        pos += len(xb)
        cats.append(pl.from_arrow(t.select(CAT_COLS)))
        metas.append(pl.from_arrow(t.select(meta_cols)))
        del t, xb, eb
        gc.collect()
    X.flush()
    E.flush()
    del X, E
    pl.concat(cats).write_parquet(work / f"{prefix}_cat.parquet")
    pl.concat(metas).write_parquet(work / f"{prefix}_meta.parquet")
    done.write_text(json.dumps(names))
    print(f"{prefix}: {n:,} rows x {len(names)} features | {elapsed()}")
    return names
