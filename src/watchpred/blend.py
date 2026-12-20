import numpy as np
from sklearn.metrics import roc_auc_score


def blend_auc(w, P, y):
    return roc_auc_score(y, (w / w.sum()) @ P)


def fit_blend(val, y, grid=np.arange(0, 1.0001, 0.05), sweeps=3):
    """Start from the best single model and change one weight at a time while AUC improves."""
    keys = list(val)
    P = np.stack([val[k] for k in keys])
    w = np.zeros(len(keys))
    w[int(np.argmax([roc_auc_score(y, p) for p in P]))] = 1.0
    best = blend_auc(w, P, y)
    for _ in range(sweeps):
        improved = False
        for j in range(len(keys)):
            for a in grid:
                trial = w.copy()
                trial[j] = a
                if trial.sum() == 0:
                    continue
                score = blend_auc(trial, P, y)
                if score > best + 1e-7:
                    best, w, improved = score, trial, True
        if not improved:
            break
    return {k: float(v) for k, v in zip(keys, w / w.sum())}, best
