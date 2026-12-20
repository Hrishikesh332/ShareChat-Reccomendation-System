import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from watchpred.config import ENTITIES, VALID_START

INK, MUTED, GRID, NEUTRAL = "#222222", "#6b6b6b", "#ececec", "#bdbdbd"
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
MODEL_COLOR = {"lgb": BLUE, "cb": ORANGE, "nn": GREEN, "blend": INK}
MODEL_NAME = {"lgb": "LightGBM", "cb": "CatBoost", "nn": "Neural net", "blend": "Blend"}
SPLIT_COLOR = {"train": BLUE, "test": ORANGE}
ENTITY_COLOR = dict(zip(ENTITIES, [BLUE, ORANGE, GREEN]))
SEQUENTIAL = LinearSegmentedColormap.from_list("soft_blue", ["#f4f8fb", "#9ecae1", BLUE])

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8c8c8c",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 2.4,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "patch.linewidth": 0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
    }
)


def panel(ax, letter, title):
    ax.set_title(title, color=INK)
    ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-10, 9),
        textcoords="offset points",
        ha="right",
        va="baseline",
        fontsize=12,
        fontweight="bold",
    )


def marker(color, size=6):
    return dict(marker="o", markersize=size, markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.9)


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)


def day_column():
    return (pl.col("feature1") - pl.duration(hours=18)).dt.date().alias("day")


def data_overview(data_dir, out):
    tr = pl.read_parquet(data_dir / "train.parquet", columns=["feature1", *ENTITIES.values(), "watched"])
    te = pl.read_parquet(data_dir / "test.parquet", columns=["feature1", *ENTITIES.values()])
    tr = tr.with_columns(day_column(), pl.col("feature1").dt.hour().alias("hour"))
    te = te.with_columns(day_column())
    by_day = tr.group_by("day").agg(pl.len().alias("rows"), pl.col("watched").mean().alias("rate")).sort("day")
    te_day = te.group_by("day").agg(pl.len().alias("rows")).sort("day")
    by_hour = tr.group_by("hour").agg(pl.col("watched").mean().alias("rate")).sort("hour")
    in_valid = tr["feature1"] >= VALID_START
    unseen = {}
    for name, col in ENTITIES.items():
        before = tr.filter(~in_valid)[col].unique().implode()
        seen = tr[col].unique().implode()
        unseen[name] = (
            float(1 - tr.filter(in_valid)[col].is_in(before).mean()),
            float(1 - te[col].is_in(seen).mean()),
        )
    post_n = tr.group_by("feature18").agg(pl.len().alias("n"))
    pop = (
        tr.join(post_n, on="feature18")
        .with_columns(pl.col("n").log(2).floor().alias("bucket"))
        .group_by("bucket")
        .agg(pl.col("watched").mean().alias("rate"), pl.col("n").median().alias("n"), pl.len().alias("rows"))
        .filter(pl.col("rows") >= 1000)
        .sort("n")
    )
    overall = tr["watched"].mean() * 100

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.4))
    labels = [d.strftime("%b %d") for d in by_day["day"]] + [d.strftime("%b %d") for d in te_day["day"]]
    n_tr = len(by_day)
    a = ax[0, 0]
    a.bar(range(n_tr), by_day["rows"] / 1e3, color=BLUE, width=0.68, label="train")
    a.bar(range(n_tr, len(labels)), te_day["rows"] / 1e3, color=ORANGE, width=0.68, label="test")
    a.set_xticks(range(len(labels)), labels)
    a.set(ylabel="impressions (thousands)")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    panel(a, "a", "Impressions per day (18:00 to 18:00)")

    a = ax[0, 1]
    a.axhline(overall, color=NEUTRAL, ls="--", lw=1, label=f"overall {overall:.2f}%")
    a.plot(labels[:n_tr], by_day["rate"] * 100, color=BLUE, **marker(BLUE, 7))
    a.set(ylabel="watch rate (%)")
    a.margins(x=0.15)
    a.legend(loc="upper right")
    panel(a, "b", "Watch rate per training day")

    a = ax[0, 2]
    a.bar(by_hour["hour"], by_hour["rate"] * 100, color=BLUE, width=0.72)
    a.axhline(overall, color=NEUTRAL, ls="--", lw=1, label="overall")
    a.set(xlabel="hour of day", ylabel="watch rate (%)", xticks=range(0, 24, 3), ylim=(0, 7.2))
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    panel(a, "c", "Watch rate by hour of day")

    a = ax[1, 0]
    xs = np.arange(len(unseen))
    a.bar(xs - 0.18, [v[0] * 100 for v in unseen.values()], 0.34, color=BLUE, label="day 3 vs days 1-2")
    a.bar(xs + 0.18, [v[1] * 100 for v in unseen.values()], 0.34, color=ORANGE, label="test vs train")
    for x, (v0, v1) in zip(xs, unseen.values()):
        a.text(x - 0.18, v0 * 100 + 1.2, f"{v0 * 100:.0f}", ha="center", fontsize=8, color=MUTED)
        a.text(x + 0.18, v1 * 100 + 1.2, f"{v1 * 100:.0f}", ha="center", fontsize=8, color=MUTED)
    a.set_xticks(xs, list(unseen))
    a.set(ylabel="rows with an unseen ID (%)", ylim=(0, 105))
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    panel(a, "d", "Cold start")

    a = ax[1, 1]
    for name, col in ENTITIES.items():
        n = tr.group_by(col).len()["len"].to_numpy()
        bins = np.unique(np.floor(np.logspace(0, np.log10(n.max() + 1), 40))) + 0.5
        a.hist(n, bins=bins, histtype="step", lw=1.6, color=ENTITY_COLOR[name], label=name)
    a.set(xscale="log", yscale="log", xlabel="impressions per ID", ylabel="number of IDs")
    a.legend(loc="upper right")
    panel(a, "e", "Impressions per ID in train")

    a = ax[1, 2]
    a.axhline(overall, color=NEUTRAL, ls="--", lw=1, label="overall")
    a.plot(pop["n"], pop["rate"] * 100, color=BLUE, **marker(BLUE, 7))
    a.legend(loc="upper left")
    a.set(xscale="log", xlabel="post impressions in train", ylabel="watch rate (%)")
    panel(a, "f", "Watch rate by post popularity")
    fig.tight_layout(h_pad=2.2, w_pad=2.4)
    save(fig, out, "data_overview.png")
    return {
        "train_rows": tr.height,
        "test_rows": te.height,
        "watch_rate": round(float(tr["watched"].mean()), 5),
        "unseen_share": {
            k: {"day3_vs_days12": round(a, 4), "test_vs_train": round(b, 4)} for k, (a, b) in unseen.items()
        },
    }


def feature_group(name):
    if name.startswith(("dot_", "n_feature", "cos_")):
        return "embedding"
    if name.startswith(("R_", "r_")):
        return "ratio"
    if name.startswith(("age_", "hour")):
        return "age / hour"
    return "raw"


def feature_selection(run_dir, out):
    sel = json.loads((run_dir / "selection.json").read_text())
    imp = pd.Series(sel["imp"]).sort_values(ascending=False)
    top = imp[imp > 0].head(20)[::-1]
    groups = pd.DataFrame(
        {
            "built": pd.Series(list(sel["imp"])).map(feature_group).value_counts(),
            "kept": pd.Series(sel["keep"]).map(feature_group).value_counts(),
        }
    ).fillna(0)
    groups = groups.loc[["raw", "ratio", "embedding", "age / hour"]]
    group_color = {"raw": BLUE, "ratio": ORANGE, "embedding": GREEN, "age / hour": MUTED}

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    a = ax[0]
    ys = np.arange(len(top))
    colors = [group_color[feature_group(n)] for n in top.index]
    a.hlines(ys, top.min() * 1e3 * 0.7, top.values * 1e3, color=GRID, lw=1.2, zorder=1)
    a.scatter(top.values * 1e3, ys, s=46, c=colors, edgecolors="white", linewidths=0.9, zorder=2)
    a.set_yticks(ys, top.index, fontsize=8.5)
    a.set(xscale="log", xlabel="AUC drop when the feature is shuffled (x 1000, log scale)")
    ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if top.min() * 1e3 * 0.7 <= t <= top.max() * 1e3 * 1.3]
    a.xaxis.set_major_locator(FixedLocator(ticks))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xticklabels([f"{t:g}" for t in ticks])
    a.grid(axis="y", visible=False)
    present = [g for g in group_color if g in {feature_group(n) for n in top.index}]
    handles = [plt.Line2D([], [], ls="", **marker(group_color[g], 7)) for g in present]
    a.legend(handles, present, loc="lower right", title="feature group", title_fontsize=8.5)
    panel(a, "a", "Top 20 features, permutation importance (fit day 1, score day 3)")

    a = ax[1]
    xs = np.arange(len(groups))
    a.bar(xs - 0.18, groups["built"], 0.34, color=NEUTRAL, label=f"built ({int(groups['built'].sum())})")
    a.bar(xs + 0.18, groups["kept"], 0.34, color=BLUE, label=f"kept ({int(groups['kept'].sum())})")
    for x, (b, k) in zip(xs, zip(groups["built"], groups["kept"])):
        a.text(x - 0.18, b + 6, f"{int(b)}", ha="center", fontsize=8, color=MUTED)
        a.text(x + 0.18, k + 6, f"{int(k)}", ha="center", fontsize=8, color=INK)
    a.set_xticks(xs, groups.index)
    a.set(ylabel="number of features")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    panel(a, "b", "Feature groups before and after selection")
    fig.tight_layout(w_pad=3)
    save(fig, out, "feature_selection.png")


def load_predictions(run_dir, prefix):
    files = {k: run_dir / f"{prefix}_{k}.npy" for k in MODEL_NAME}
    return {k: np.load(f).astype(np.float64) for k, f in files.items() if f.exists()}


def validation(run_dir, y_val, out):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    weights = metrics["blend_weights"]
    val = load_predictions(run_dir, "val")
    val["blend"] = sum(weights[k] * val[k] for k in weights)
    auc = {k: roc_auc_score(y_val, v) for k, v in val.items()}

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    a = ax[0]
    names = list(val)[::-1]
    ys = np.arange(len(names))
    lo, hi = min(auc.values()), max(auc.values())
    a.hlines(ys, lo - 0.001, [auc[k] for k in names], color=GRID, lw=1.2, zorder=1)
    for y, k in zip(ys, names):
        a.plot(auc[k], y, ls="", zorder=2, **marker(MODEL_COLOR[k], 10))
        w = f"   weight {weights[k]:.2f}" if k in weights else ""
        a.annotate(
            f"{auc[k]:.5f}{w}", (auc[k], y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5
        )
    a.set_yticks(ys, [MODEL_NAME[k] for k in names])
    a.set(xlim=(lo - 0.001, hi + 0.0012), ylim=(-0.6, len(names) - 0.35), xlabel="ROC-AUC")
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.grid(axis="y", visible=False)
    panel(a, "a", "Day-3 validation AUC")

    a = ax[1]
    epoch_auc = metrics["nn_epoch_auc"]
    chosen = metrics["best_iterations"]["nn"]
    ep = np.arange(1, len(epoch_auc) + 1)
    a.axvline(chosen, color=NEUTRAL, ls="--", lw=1, label=f"selected: {chosen} epochs")
    a.plot(ep, epoch_auc, color=GREEN, **marker(GREEN, 8))
    for e, v in zip(ep, epoch_auc):
        dy = -16 if v == min(epoch_auc) else 9
        a.annotate(f"{v:.5f}", (e, v), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    span = max(epoch_auc) - min(epoch_auc)
    a.set(xticks=ep, xlabel="epoch", ylabel="ROC-AUC", xlim=(0.6, len(ep) + 0.4))
    a.set_ylim(min(epoch_auc) - 0.35 * span, max(epoch_auc) + 0.35 * span)
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.legend(loc="lower right")
    panel(a, "b", "Neural net, seed-averaged AUC per epoch")

    a = ax[2]
    a.plot([0, 1], [0, 1], color=NEUTRAL, ls=":", lw=1)
    for k, v in val.items():
        fpr, tpr, _ = roc_curve(y_val, v)
        step = max(1, len(fpr) // 2000)
        a.plot(fpr[::step], tpr[::step], lw=1.5, color=MODEL_COLOR[k], label=f"{MODEL_NAME[k]} ({auc[k]:.4f})")
    a.set(xlabel="false positive rate", ylabel="true positive rate", xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    a.legend(loc="lower right")
    panel(a, "c", "Day-3 ROC curves")
    fig.tight_layout(w_pad=2.6)
    save(fig, out, "validation.png")
    return {k: round(float(v), 5) for k, v in auc.items()}, val


def predictions(run_dir, y_val, val, out):
    weights = {k: w for k, w in json.loads((run_dir / "metrics.json").read_text())["blend_weights"].items() if w > 0}
    test = load_predictions(run_dir, "test")
    test_blend = expit(sum(w * test[k] for k, w in weights.items()))
    val_blend = val["blend"]

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
    a = ax[0]
    bins = np.logspace(-5, 0, 60)
    a.hist(test_blend, bins=bins, density=True, color=ORANGE, alpha=0.28, label="test")
    a.hist(test_blend, bins=bins, density=True, histtype="step", lw=1.2, color=ORANGE)
    a.hist(expit(val_blend), bins=bins, density=True, histtype="step", lw=1.6, color=BLUE, label="day 3")
    a.set(xscale="log", xlabel="predicted watch probability", ylabel="density")
    a.legend(loc="upper right")
    panel(a, "a", "Distribution of predictions")

    a = ax[1]
    b = pd.qcut(val_blend, 20, labels=False, duplicates="drop")
    calib = pd.DataFrame({"pred": expit(val_blend), "true": y_val, "bin": b}).groupby("bin").mean()
    lo = float(min(calib["pred"].min(), calib["true"].min())) * 0.7
    hi = float(max(calib["pred"].max(), calib["true"].max())) * 1.3
    a.plot([lo, hi], [lo, hi], color=NEUTRAL, ls=":", lw=1, label="perfect calibration")
    a.plot(calib["pred"], calib["true"], color=BLUE, label="blend, 20 quantile bins", **marker(BLUE, 6))
    a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    a.set(xlabel="mean predicted probability", ylabel="observed watch rate")
    a.legend(loc="upper left")
    panel(a, "b", "Day-3 calibration")

    a = ax[2]
    keys = [k for k in val if k != "blend"]
    corr = pd.DataFrame({MODEL_NAME[k]: val[k] for k in keys}).corr()
    im = a.imshow(corr.values, cmap=SEQUENTIAL, vmin=np.floor(corr.values.min() * 100) / 100, vmax=1, aspect="auto")
    a.set_xticks(range(len(corr)), corr.columns)
    a.set_yticks(range(len(corr)), corr.columns)
    a.tick_params(length=0)
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            a.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color="white" if v > 0.99 else INK)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    panel(a, "c", "Day-3 logit correlation between learners")
    fig.tight_layout(w_pad=2.6)
    save(fig, out, "predictions.png")


def ranking(data_dir, y_val, val, out):
    tr = pl.read_parquet(data_dir / "train.parquet", columns=["feature1", "feature18", "feature23"])
    in_valid = (tr["feature1"] >= VALID_START).to_numpy()
    past, day3 = tr.filter(~pl.Series(in_valid)), tr.filter(pl.Series(in_valid))
    blend = val["blend"]
    segments = {"all rows": np.ones(len(y_val), bool)}
    for name, col in [("post", "feature18"), ("creator", "feature23")]:
        seen = day3[col].is_in(past[col].unique().implode()).to_numpy()
        segments[f"seen {name}"] = seen
        segments[f"unseen {name}"] = ~seen
    seg_auc = {k: (roc_auc_score(y_val[m], blend[m]), m.mean()) for k, m in segments.items()}

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    a = ax[0]
    order = np.argsort(-blend)
    captured = np.concatenate([[0], np.cumsum(y_val[order]) / y_val.sum()])
    shown = np.linspace(0, 1, len(captured))
    step = max(1, len(captured) // 2000)
    a.plot([0, 1], [0, 1], color=NEUTRAL, ls=":", lw=1, label="random order")
    a.plot(shown[::step], captured[::step], color=INK, lw=1.8, label="blend")
    for top in (0.1, 0.2):
        c = captured[int(top * (len(captured) - 1))]
        a.plot(top, c, ls="", **marker(BLUE, 7))
        a.annotate(
            f"top {top:.0%} \u2192 {c:.0%} of watches",
            (top, c),
            xytext=(10, -4),
            textcoords="offset points",
            fontsize=8.5,
        )
    a.set(
        xlabel="share of impressions, ranked by prediction",
        ylabel="share of watches captured",
        xlim=(0, 1),
        ylim=(0, 1.01),
    )
    a.legend(loc="lower right")
    panel(a, "a", "Cumulative gains on day 3")

    a = ax[1]
    base = y_val.mean()
    a.axhline(base, color=NEUTRAL, ls=":", lw=1, label=f"base rate ({base:.3f})")
    for k, v in val.items():
        precision, recall, _ = precision_recall_curve(y_val, v)
        step = max(1, len(recall) // 2000)
        ap = average_precision_score(y_val, v)
        a.plot(recall[::step], precision[::step], lw=1.5, color=MODEL_COLOR[k], label=f"{MODEL_NAME[k]} (AP {ap:.3f})")
    a.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.01))
    a.legend(loc="upper right")
    panel(a, "b", "Precision-recall on day 3")

    a = ax[2]
    names = list(seg_auc)[::-1]
    ys = np.arange(len(names))
    lo = min(v[0] for v in seg_auc.values())
    hi = max(v[0] for v in seg_auc.values())
    a.hlines(ys, lo - 0.01, [seg_auc[k][0] for k in names], color=GRID, lw=1.2, zorder=1)
    for y, k in zip(ys, names):
        color = INK if k == "all rows" else (ORANGE if k.startswith("unseen") else BLUE)
        a.plot(seg_auc[k][0], y, ls="", zorder=2, **marker(color, 9))
        a.annotate(
            f"{seg_auc[k][0]:.3f}" if k == "all rows" else f"{seg_auc[k][0]:.3f}   ({seg_auc[k][1]:.0%} of rows)",
            (seg_auc[k][0], y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    a.set_yticks(ys, names)
    a.set(xlim=(lo - 0.01, hi + 0.012), ylim=(-0.6, len(names) - 0.35), xlabel="blend ROC-AUC")
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.grid(axis="y", visible=False)
    panel(a, "c", "Day-3 AUC by cold-start segment")
    fig.tight_layout(w_pad=2.6)
    save(fig, out, "ranking.png")
    return {k: {"auc": round(float(a_), 4), "share": round(float(s_), 4)} for k, (a_, s_) in seg_auc.items()}


def request_context(data_dir, out):
    frames = {}
    for split in ["train", "test"]:
        cols = ["request_id", "watched"] if split == "train" else ["request_id"]
        df = pl.read_parquet(data_dir / f"{split}.parquet", columns=cols)
        frames[split] = df.with_columns(pl.len().over("request_id").alias("request_rows"))
    tr = frames["train"]
    univariate_auc = roc_auc_score(tr["watched"].to_numpy(), -tr["request_rows"].to_numpy())
    rate = tr.group_by("request_rows").agg(pl.col("watched").mean().alias("rate"), pl.len().alias("rows"))
    rate = rate.filter(pl.col("rows") >= 1000).sort("request_rows")
    max_size = int(rate["request_rows"].max())

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    a = ax[0]
    a.bar(rate["request_rows"], rate["rate"] * 100, color=BLUE, width=0.72)
    a.axhline(tr["watched"].mean() * 100, color=NEUTRAL, ls="--", lw=1, label="overall watch rate")
    a.text(
        0.97, 0.80, f"AUC of request size alone: {univariate_auc:.3f}", transform=a.transAxes, ha="right", fontsize=9
    )
    a.set(xlabel="impressions in the same request", ylabel="watch rate (%)", xticks=range(1, max_size + 1, 2))
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    panel(a, "a", "Watch rate by request size (train)")

    a = ax[1]
    for split, df in frames.items():
        share = df.group_by("request_rows").len().filter(pl.col("request_rows") <= max_size).sort("request_rows")
        color = SPLIT_COLOR[split]
        a.plot(share["request_rows"], share["len"] / df.height * 100, color=color, label=split, **marker(color, 5))
    a.set(xlabel="impressions in the same request", ylabel="share of rows (%)", xticks=range(1, max_size + 1, 2))
    a.legend(loc="upper right")
    panel(a, "b", "Request sizes have the same distribution in train and test")
    fig.tight_layout(w_pad=3)
    save(fig, out, "request_context.png")
    return round(float(univariate_auc), 4)


def main():
    ap = argparse.ArgumentParser(description="Render the figures in results/figures from a finished run.")
    ap.add_argument("--run-dir", type=Path, default=Path("outputs/row_independent"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta = pl.read_parquet(args.data_dir / "train.parquet", columns=["feature1", "watched"])
    y_val = meta.filter(pl.col("feature1") >= VALID_START)["watched"].to_numpy().astype(np.float64)
    summary = {"data": data_overview(args.data_dir, args.out)}
    feature_selection(args.run_dir, args.out)
    summary["day3_auc"], val = validation(args.run_dir, y_val, args.out)
    predictions(args.run_dir, y_val, val, args.out)
    summary["segments"] = ranking(args.data_dir, y_val, val, args.out)
    summary["request_rows_univariate_auc"] = request_context(args.data_dir, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
