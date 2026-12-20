import datetime as dt
import json

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from .config import VALID_START
from .utils import elapsed, sample_rows, take_rows


def select_features(X, y, timestamps, cut, names, work, n_cpu):
    """Fit a quick LightGBM on day 1 and drop every feature whose shuffling raises its AUC on day 3."""
    cache = work / "sel_done.json"
    if cache.exists():
        return json.loads(cache.read_text())["keep"]
    d1 = int((timestamps < VALID_START - dt.timedelta(days=1)).sum())
    rows = sample_rows(y, d1, seed=42, keep=0.25)
    prm = dict(
        objective="binary",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=500,
        feature_fraction=0.4,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=30.0,
        verbose=-1,
        num_threads=n_cpu,
        seed=0,
    )
    model = lgb.train(prm, lgb.Dataset(take_rows(X, rows), y[rows], feature_name=names), 220)
    n = len(y)
    half = np.random.RandomState(7).rand(n - cut) < 0.5
    ia = cut + np.where(half)[0]
    ia = np.sort(np.random.RandomState(1).choice(ia, min(150_000, len(ia)), replace=False))
    va, ya = np.asarray(X[ia]), y[ia]
    base = roc_auc_score(ya, model.predict(va, raw_score=True))
    used = model.feature_importance("split") > 0
    imp = np.zeros(len(names))
    pr = np.random.RandomState(3)
    for j in np.where(used)[0]:
        col = va[:, j].copy()
        va[:, j] = col[pr.permutation(len(col))]
        imp[j] = base - roc_auc_score(ya, model.predict(va, raw_score=True))
        va[:, j] = col
    keep = [names[j] for j in range(len(names)) if imp[j] >= 0]
    cache.write_text(json.dumps({"keep": keep, "imp": dict(zip(names, imp.round(7).tolist())), "base_auc": base}))
    print(f"selection: one-day-gap AUC {base:.5f}, kept {len(keep)} of {len(names)} | {elapsed()}")
    return keep


def write_selected(work, arrays, keep_idx):
    """Write the kept columns of each cached matrix to {prefix}_Xs.npy."""
    for prefix, X in arrays.items():
        path = work / f"{prefix}_Xs.npy"
        if path.exists() and np.load(path, mmap_mode="r").shape[1] == len(keep_idx):
            continue
        Y = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(X.shape[0], len(keep_idx)))
        for s in range(0, X.shape[0], 100_000):
            Y[s : s + 100_000] = np.asarray(X[s : s + 100_000])[:, keep_idx]
        Y.flush()
        del Y
