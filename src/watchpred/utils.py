import time

import numpy as np
from scipy.special import logit

T_START = time.time()


def elapsed():
    return f"{(time.time() - T_START) / 60:.1f} min"


def to_logit(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def sample_rows(y, n_rows, seed, keep):
    """All positives of the first n_rows plus a random share `keep` of the negatives."""
    rs = np.random.RandomState(seed)
    return np.where((y[:n_rows] == 1) | (rs.rand(n_rows) < keep))[0]


def take_rows(X, rows, bs=100_000):
    A = np.empty((len(rows), X.shape[1]), np.float32)
    for s in range(0, len(rows), bs):
        A[s : s + bs] = X[rows[s : s + bs]]
    return A


def predict_chunks(fn, X, bs=200_000):
    return np.concatenate([fn(np.asarray(X[s : s + bs])) for s in range(0, X.shape[0], bs)])
