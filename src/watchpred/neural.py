import gc
import math
import pickle
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .config import NN_CATS
from .utils import elapsed

MISSING = 255


def quantize_block(B, edges):
    """Map each feature to its training quantile code in 0..254; 255 marks a missing value."""
    out = np.empty(B.shape, np.uint8)
    for j in range(B.shape[1]):
        b = B[:, j]
        q = np.round(np.searchsorted(edges[j], b, side="right") / max(1, len(edges[j])) * 254)
        q[np.isnan(b)] = MISSING
        out[:, j] = q
    return out


def quantize_all(ws):
    work = ws.cfg.work
    if (work / "te_Q.npy").exists() and (work / "q_edges.pkl").exists():
        if np.load(work / "te_Q.npy", mmap_mode="r").shape[1] == len(ws.feats):
            return
    samp = np.sort(np.random.RandomState(0).choice(ws.n_tr, min(300_000, ws.n_tr), replace=False))
    S = np.asarray(ws.X_tr[samp])
    edges = []
    for j in range(S.shape[1]):
        v = S[:, j]
        v = v[~np.isnan(v)]
        q = (
            np.unique(np.quantile(v, np.linspace(0, 1, 256)[1:-1])).astype(np.float32)
            if len(v)
            else np.zeros(1, np.float32)
        )
        edges.append(q)
    pickle.dump(edges, open(work / "q_edges.pkl", "wb"))
    for X, prefix in [(ws.X_tr, "tr"), (ws.X_te, "te")]:
        Q = np.lib.format.open_memmap(work / f"{prefix}_Q.npy", mode="w+", dtype=np.uint8, shape=X.shape)
        for s in range(0, X.shape[0], 100_000):
            Q[s : s + 100_000] = quantize_block(np.asarray(X[s : s + 100_000]), edges)
        Q.flush()
        del Q
    print("quantized |", elapsed())


def cat_vocab(work, n_fit_rows):
    """Categorical values seen at least 10 times in the fit rows; code 0 is reserved for unseen values."""
    ctr = pl.read_parquet(work / "tr_cat.parquet", columns=NN_CATS)[:n_fit_rows]
    vocab = {}
    for c in NN_CATS:
        vals = ctr[c].value_counts().filter(pl.col("count") >= 10)[c].sort(nulls_last=True).to_list()
        vocab[c] = dict(zip(vals, range(1, len(vals) + 1)))
    return vocab


def cat_encode(df, vocab):
    codes = [df[c].replace_strict(vocab[c], default=0, return_dtype=pl.Int32).to_numpy() for c in NN_CATS]
    return np.stack(codes, 1).astype(np.int64)


def cat_codes(work, n_fit_rows):
    vocab = cat_vocab(work, n_fit_rows)
    ct = cat_encode(pl.read_parquet(work / "tr_cat.parquet", columns=NN_CATS), vocab)
    ce = cat_encode(pl.read_parquet(work / "te_cat.parquet", columns=NN_CATS), vocab)
    return ct, ce, [len(vocab[c]) + 1 for c in NN_CATS]


class PLR(nn.Module):
    """Periodic embedding per feature: sin/cos of learned frequencies, then a per-feature linear map + ReLU."""

    def __init__(self, n_features, k=8, d=8, sigma=1.0):
        super().__init__()
        self.c = nn.Parameter(torch.randn(n_features, k) * sigma)
        self.W = nn.Parameter(torch.randn(n_features, 2 * k, d) / math.sqrt(2 * k))
        self.b = nn.Parameter(torch.zeros(n_features, d))

    def forward(self, x):
        v = 2 * math.pi * self.c[None] * x[..., None]
        periodic = torch.cat([torch.sin(v), torch.cos(v)], -1)
        return torch.relu(torch.einsum("bfk,fkd->bfd", periodic, self.W) + self.b).flatten(1)


class WatchNet(nn.Module):
    """MLP over PLR features, missing flags, categorical and raw embeddings, and 7x7 user-post bilinear scores."""

    def __init__(
        self, n_features, cards, demb=16, hidden=(1024, 512, 256), drop=0.4, plr=True, plr_k=8, plr_d=8, plr_sigma=1.0
    ):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, demb) for c in cards])
        self.nan_val = nn.Parameter(torch.zeros(n_features))
        self.bil = nn.ModuleList([nn.Linear(32, 32 * 7, bias=False) for _ in range(7)])
        self.plr = PLR(n_features, k=plr_k, d=plr_d, sigma=plr_sigma) if plr else None
        d = (n_features * plr_d if plr else n_features) + n_features + demb * len(cards) + 448 + 49
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)

    def forward(self, q, c, e):
        isn = q == MISSING
        xq = torch.where(isn, self.nan_val.expand_as(q.float()), q.float() / 254.0)
        xn = self.plr(xq) if self.plr is not None else (xq - 0.5) * 3.4
        ce = torch.cat([emb(c[:, i]) for i, emb in enumerate(self.embs)], 1)
        u = e[:, :224].view(-1, 7, 32)
        p = e[:, 224:].view(-1, 7, 32)
        bl = torch.cat([(self.bil[i](u[:, i]).view(-1, 7, 32) * p).sum(-1) for i in range(7)], 1)
        return self.head(self.mlp(torch.cat([xn, isn.float(), ce, e, bl], 1))).squeeze(1)


def to_device(q, c, e, device):
    return (
        torch.from_numpy(np.asarray(q)).to(device),
        torch.from_numpy(np.asarray(c)).to(device),
        torch.from_numpy(np.asarray(e).astype(np.float32)).to(device),
    )


def nn_logits(ws, model, Q, C, E, bs=16384):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, Q.shape[0], bs):
            batch = to_device(Q[s : s + bs], C[s : s + bs], E[s : s + bs], ws.cfg.device)
            out.append(model(*batch).float().cpu().numpy())
    model.train()
    return np.concatenate(out) + np.log(ws.cfg.nn_params["neg_keep"])


def nn_train(ws, n_rows, seed, epochs, valid=True):
    """Fit on the first n_rows; with valid=True, also return day-3 logits after every epoch."""
    cfg, prm, work = ws.cfg, ws.cfg.nn_params, ws.cfg.work
    Qtr = np.load(work / "tr_Q.npy", mmap_mode="r")
    Etr = np.load(work / "tr_emb.npy", mmap_mode="r")
    Ctr, Cte, cards = cat_codes(work, n_rows)
    rs = np.random.RandomState(seed)
    torch.manual_seed(seed)
    fit = np.arange(n_rows)
    fit = fit[(ws.y[:n_rows] == 1) | (rs.rand(n_rows) < prm["neg_keep"])]
    Qfit, Efit, Cfit, yfit = np.asarray(Qtr[fit]), np.asarray(Etr[fit]), Ctr[fit], ws.y[fit]
    model = WatchNet(
        Qfit.shape[1],
        cards,
        hidden=prm["hidden"],
        plr=prm["plr"],
        plr_k=prm["plr_k"],
        plr_d=prm["plr_d"],
        plr_sigma=prm["plr_sigma"],
        demb=prm["demb"],
        drop=prm["drop"],
    ).to(cfg.device)
    bs = prm["bs"]
    steps_per_epoch = math.ceil(len(fit) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=prm["lr"], weight_decay=prm["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=prm["lr"], total_steps=epochs * steps_per_epoch, pct_start=0.1
    )
    lossf = nn.BCEWithLogitsLoss()
    val_logits = []
    for ep in range(epochs):
        t0 = time.time()
        perm = rs.permutation(len(fit))
        total = 0.0
        for s in range(0, len(perm), bs):
            b = perm[s : s + bs]
            q, c, e = to_device(Qfit[b], Cfit[b], Efit[b], cfg.device)
            yb = torch.from_numpy(yfit[b]).to(cfg.device)
            opt.zero_grad()
            loss = lossf(model(q, c, e), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        msg = f"  nn seed {seed} epoch {ep + 1}/{epochs} loss {total / steps_per_epoch:.5f} {time.time() - t0:.0f}s"
        if valid:
            val_logits.append(nn_logits(ws, model, Qtr[ws.cut :], Ctr[ws.cut :], Etr[ws.cut :]))
            msg += f" | day-3 AUC {roc_auc_score(ws.y_val, val_logits[-1]):.5f}"
        print(msg, flush=True)
    del Qfit, Efit
    gc.collect()
    return model, Cte, val_logits
