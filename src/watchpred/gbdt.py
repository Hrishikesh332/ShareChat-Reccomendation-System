import gc

import catboost as cbt
import lightgbm as lgb
import numpy as np

from .config import NN_CATS, SEED
from .utils import predict_chunks, sample_rows, take_rows, to_logit


def lgb_train(ws, n_rows, bag, n_iter=None):
    """Fit on the first n_rows; without n_iter, early-stop on day 3."""
    cfg = ws.cfg
    rows = sample_rows(ws.y, n_rows, SEED + 101 * bag, cfg.neg_keep)
    params = cfg.lgb_params
    dfit = lgb.Dataset(
        take_rows(ws.X_tr, rows),
        ws.y[rows],
        feature_name=ws.feats,
        free_raw_data=True,
        params={"linear_tree": params.get("linear_tree", False)},
    )
    prm = dict(params, seed=SEED + bag, bagging_seed=SEED + bag, feature_fraction_seed=SEED + bag)
    if n_iter is not None:
        return lgb.train(prm, dfit, n_iter)
    dval = lgb.Dataset(ws.X_tr[ws.cut :], ws.y_val, reference=dfit)
    return lgb.train(
        prm, dfit, 20000, valid_sets=[dval], callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)]
    )


def lgb_logits(ws, model, X, n_iter=None):
    """Logits corrected back to the full-data base rate (undoes the negative subsampling)."""
    return to_logit(predict_chunks(lambda b: model.predict(b, num_iteration=n_iter), X)) + np.log(ws.cfg.neg_keep)


def cb_pool(ws, X, C, rows=None, y=None):
    F = take_rows(X, rows) if rows is not None else np.ascontiguousarray(X, dtype=np.float32)
    Cs = (C if rows is None else C[rows]).astype(str).astype(object)
    data = cbt.FeaturesData(
        num_feature_data=F, cat_feature_data=Cs, num_feature_names=ws.feats, cat_feature_names=NN_CATS
    )
    return cbt.Pool(data, label=y)


def cb_train(ws, n_rows, bag, C, n_iter=None):
    """Fit on the first n_rows with categorical codes C; without n_iter, early-stop on day 3."""
    cfg = ws.cfg
    rows = sample_rows(ws.y, n_rows, SEED + 303 * bag, cfg.neg_keep)
    pfit = cb_pool(ws, ws.X_tr, C, rows, ws.y[rows])
    prm = dict(cfg.cb_params, random_seed=SEED + bag)
    if n_iter is not None:
        model = cbt.CatBoostClassifier(iterations=n_iter, verbose=0, **prm)
        model.fit(pfit)
    else:
        pval = cb_pool(ws, ws.X_tr[ws.cut :], C[ws.cut :], y=ws.y_val)
        model = cbt.CatBoostClassifier(
            iterations=20000,
            eval_metric="AUC",
            metric_period=50,
            od_type="Iter",
            od_wait=200,
            use_best_model=True,
            verbose=250,
            **prm,
        )
        model.fit(pfit, eval_set=pval)
        del pval
    del pfit
    gc.collect()
    return model


def cb_logits(ws, model, X, C, bs=200_000):
    parts = [
        model.predict(cb_pool(ws, X[s : s + bs], C[s : s + bs]), prediction_type="RawFormulaVal")
        for s in range(0, X.shape[0], bs)
    ]
    return np.concatenate(parts) + np.log(ws.cfg.neg_keep)
