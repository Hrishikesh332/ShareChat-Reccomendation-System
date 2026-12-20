import gc
import json
import shutil
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from .blend import fit_blend
from .config import SEED, VALID_START
from .features import build_features
from .gbdt import cb_logits, cb_train, lgb_logits, lgb_train
from .neural import cat_codes, nn_logits, nn_train, quantize_all
from .selection import select_features, write_selected
from .serving import serving_check
from .utils import elapsed


@dataclass
class Workspace:
    cfg: object
    all_feats: list
    feats: list
    col_of: list
    X_tr: np.ndarray
    X_te: np.ndarray
    meta_te: pl.DataFrame
    y: np.ndarray
    cut: int
    selection_auc: float

    @property
    def n_tr(self):
        return len(self.y)

    @property
    def n_te(self):
        return self.X_te.shape[0]

    @property
    def y_val(self):
        return self.y[self.cut :]


def prepare(cfg):
    """Build (or load) the feature cache and select features. Rows before VALID_START fit, the rest validate."""
    work = cfg.work
    names = build_features(cfg.train_path, "tr", work, cfg.train_row_groups, cfg.request_context)
    assert names == build_features(cfg.test_path, "te", work, cfg.test_row_groups, cfg.request_context)
    X_tr = np.load(work / "tr_X.npy", mmap_mode="r")
    X_te = np.load(work / "te_X.npy", mmap_mode="r")
    meta_tr = pl.read_parquet(work / "tr_meta.parquet")
    meta_te = pl.read_parquet(work / "te_meta.parquet")
    y = meta_tr["watched"].to_numpy().astype(np.float32)
    assert meta_tr["feature1"].is_sorted()
    cut = int((meta_tr["feature1"] < VALID_START).sum())
    print(f"features: {len(names)} | fit rows: {cut:,} | valid rows: {len(y) - cut:,} | test rows: {X_te.shape[0]:,}")

    feats = select_features(X_tr, y, meta_tr["feature1"], cut, names, work, cfg.n_cpu)
    col_of = [names.index(f) for f in feats]
    write_selected(work, {"tr": X_tr, "te": X_te}, col_of)
    selection = json.loads((work / "sel_done.json").read_text())
    (cfg.out_dir / "selection.json").write_text(json.dumps(selection))
    print(f"features used: {len(feats)} | {elapsed()}")
    return Workspace(
        cfg=cfg,
        all_feats=names,
        feats=feats,
        col_of=col_of,
        X_tr=np.load(work / "tr_Xs.npy", mmap_mode="r"),
        X_te=np.load(work / "te_Xs.npy", mmap_mode="r"),
        meta_te=meta_te,
        y=y,
        cut=cut,
        selection_auc=selection["base_auc"],
    )


def validate(ws):
    """Fit every learner on days 1-2 and score day 3; sets rounds, epochs and the inputs of the blend."""
    cfg, val, best = ws.cfg, {}, {}

    t0, logits = time.time(), []
    for bag in range(cfg.lgb_bags):
        model = lgb_train(ws, ws.cut, bag, n_iter=None if bag == 0 else best["lgb"])
        if bag == 0:
            best["lgb"] = model.best_iteration
        logits.append(lgb_logits(ws, model, ws.X_tr[ws.cut :], best["lgb"]))
        print(f"  LightGBM bag {bag}: day-3 AUC {roc_auc_score(ws.y_val, logits[-1]):.5f}", flush=True)
        del model
        gc.collect()
    val["lgb"] = np.mean(logits, 0)
    print(
        f"LightGBM {cfg.lgb_bags}-bag day-3 AUC {roc_auc_score(ws.y_val, val['lgb']):.5f} @ {best['lgb']} rounds "
        f"({(time.time() - t0) / 60:.1f} min)"
    )

    t0, logits = time.time(), []
    C_fit, _, _ = cat_codes(cfg.work, ws.cut)
    for bag in range(cfg.cb_bags):
        model = cb_train(ws, ws.cut, bag, C_fit, n_iter=None if bag == 0 else best["cb"])
        if bag == 0:
            best["cb"] = model.get_best_iteration() + 1
        logits.append(cb_logits(ws, model, ws.X_tr[ws.cut :], C_fit[ws.cut :]))
        print(f"  CatBoost bag {bag}: day-3 AUC {roc_auc_score(ws.y_val, logits[-1]):.5f}", flush=True)
        del model
        gc.collect()
    val["cb"] = np.mean(logits, 0)
    del C_fit
    print(
        f"CatBoost {cfg.cb_bags}-bag day-3 AUC {roc_auc_score(ws.y_val, val['cb']):.5f} @ {best['cb']} rounds "
        f"({(time.time() - t0) / 60:.1f} min)"
    )

    quantize_all(ws)
    t0 = time.time()
    epochs = cfg.nn_params["epochs"]
    per_seed = [nn_train(ws, ws.cut, seed=SEED + sd, epochs=epochs, valid=True)[2] for sd in range(cfg.nn_seeds)]
    per_epoch = [np.mean([ps[ep] for ps in per_seed], 0) for ep in range(epochs)]
    epoch_auc = [float(roc_auc_score(ws.y_val, v)) for v in per_epoch]
    best["nn"] = int(np.argmax(epoch_auc)) + 1
    val["nn"] = per_epoch[best["nn"] - 1]
    print(
        "nn seed-avg day-3 AUC per epoch:",
        np.round(epoch_auc, 5),
        f"-> {best['nn']} epochs ({(time.time() - t0) / 60:.1f} min)",
    )
    return val, best, epoch_auc


def refit(ws, best, weights):
    """Refit every learner with a non-zero blend weight on all training days and score the test rows."""
    cfg, test, serve = ws.cfg, {}, {}
    if "lgb" in weights:
        t0, n_iter, outs = time.time(), int(best["lgb"] * cfg.round_scale), []
        for bag in range(cfg.lgb_bags):
            model = lgb_train(ws, ws.n_tr, bag, n_iter=n_iter)
            outs.append(lgb_logits(ws, model, ws.X_te))
            serve["lgb"] = model
            gc.collect()
        test["lgb"] = np.mean(outs, 0)
        print(f"LightGBM final: {cfg.lgb_bags} bags x {n_iter} rounds ({(time.time() - t0) / 60:.1f} min)")
    if "cb" in weights:
        t0, n_iter, outs = time.time(), int(best["cb"] * cfg.round_scale), []
        C_all, C_test, _ = cat_codes(cfg.work, ws.n_tr)
        for bag in range(cfg.cb_bags):
            model = cb_train(ws, ws.n_tr, bag, C_all, n_iter=n_iter)
            outs.append(cb_logits(ws, model, ws.X_te, C_test))
            serve["cb"] = model
            gc.collect()
        test["cb"] = np.mean(outs, 0)
        print(f"CatBoost final: {cfg.cb_bags} bags x {n_iter} rounds ({(time.time() - t0) / 60:.1f} min)")
    if "nn" in weights:
        t0, outs = time.time(), []
        Q_test = np.load(cfg.work / "te_Q.npy", mmap_mode="r")
        E_test = np.load(cfg.work / "te_emb.npy", mmap_mode="r")
        for sd in range(cfg.nn_seeds):
            model, C_test, _ = nn_train(ws, ws.n_tr, seed=SEED + sd, epochs=best["nn"], valid=False)
            outs.append(nn_logits(ws, model, Q_test, C_test, E_test))
            serve["nn"] = model
            gc.collect()
        test["nn"] = np.mean(outs, 0)
        print(f"nn final: {cfg.nn_seeds} seeds x {best['nn']} epochs ({(time.time() - t0) / 60:.1f} min)")
    return test, serve


def write_submission(ws, test, weights):
    cfg = ws.cfg
    blend_logit = sum(w * test[k] for k, w in weights.items())
    sub = pd.DataFrame({"id": ws.meta_te["id"].to_numpy(), "watched": expit(blend_logit)})
    sub = sub.sort_values("id").reset_index(drop=True)
    sample_path = cfg.data_dir / "sample_submission.csv"
    if sample_path.exists() and not cfg.debug:
        sample = pd.read_csv(sample_path)
        assert len(sub) == len(sample) and set(sub["id"]) == set(sample["id"])
    assert sub["watched"].between(0, 1).all() and sub["watched"].notna().all()
    sub.to_csv(cfg.out_dir / "submission.csv", index=False)
    print(f"predictions: {len(sub):,} rows, mean {sub['watched'].mean():.4f} -> {cfg.out_dir / 'submission.csv'}")
    return sub


def run(cfg):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    t0 = time.time()
    print(f"method: {cfg.method} | data: {cfg.data_dir} | device: {cfg.device} | cpus: {cfg.n_cpu}")
    ws = prepare(cfg)

    val, best, epoch_auc = validate(ws)
    blend, blend_score = fit_blend(val, ws.y_val)
    day3 = {k: float(roc_auc_score(ws.y_val, v)) for k, v in val.items()}
    day3["blend"] = float(blend_score)
    for k, v in day3.items():
        print(f"  {k:5s} day-3 AUC {v:.5f}" + (f"  weight {blend[k]:.3f}" if k in blend else ""))
    for k, v in val.items():
        np.save(cfg.out_dir / f"val_{k}.npy", v.astype(np.float32))

    weights = {k: w for k, w in blend.items() if w > 0}
    test, serve = refit(ws, best, weights)
    for k, v in test.items():
        np.save(cfg.out_dir / f"test_{k}.npy", v.astype(np.float32))
    write_submission(ws, test, weights)

    if cfg.request_context:
        checks = None
        print("serving check skipped: request_rows is computed from the other rows of each request")
    else:
        checks = serving_check(ws, serve, weights)

    metrics = {
        "method": cfg.method,
        "debug": cfg.debug,
        "rows": {"fit": ws.cut, "valid": ws.n_tr - ws.cut, "test": ws.n_te},
        "features": {"built": len(ws.all_feats), "kept": len(ws.feats), "selection_auc": ws.selection_auc},
        "best_iterations": best,
        "nn_epoch_auc": epoch_auc,
        "day3_auc": day3,
        "blend_weights": blend,
        "serving_check": checks,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (cfg.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not cfg.keep_cache:
        shutil.rmtree(cfg.work, ignore_errors=True)
    print(f"finished | {elapsed()} | outputs in {cfg.out_dir}")
    return metrics
