"""Real-vs-fake block classifier (discriminator) test for LOB GAN and k-NN baselines.

Evaluates whether a gradient-boosted tree classifier (`HistGradientBoostingClassifier`) can
distinguish real 64 s order-book blocks from simulated blocks generated from the same start books.
Splits are grouped by trading day (`GroupKFold`, 5 folds) so blocks from the same day never appear
in both training and held-out folds.

Produces:
  - `reports/discriminator_test.json` and `reports/discriminator_test.md`
  - Five diagnostic figures (PNG 300 dpi + PDF) in `figures/i_task2/`:
      1. `roc_curves`             — ROC curves for GAN seeds and k-NN (June & April)
      2. `feature_importance`     — Top-5 permutation feature importances on held-out folds
      3. `giveaway_distributions` — Real vs GAN histograms of the top-5 giveaway features
      4. `score_histogram`        — Out-of-fold P(fake) overlap for real vs fake blocks
      5. `auc_by_step_size`       — ROC-AUC comparison across 0.5 s, 1 s, and 2 s (GAN vs k-NN)

CLI:
  uv run python -m lobgen.lobgan.discriminator_test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

from lobgen.common import config_sample6m as cfg
from lobgen.common.transforms import (
    GANTransform,
    L,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
)
from lobgen.lobgan.baselines import KNNAnalogBaseline
from lobgen.lobgan.dataset import load_day_arrays
from lobgen.lobgan.evaluate import load_ema_checkpoint
from lobgen.lobgan.model import make_gan_step_sampler
from lobgen.lobgan.report_extras import (
    GAN_COLOR,
    KNN_COLOR,
    REAL_COLOR,
    SEED_COLORS,
    _save_fig,
    _style_axis,
    update_figures_index,
)
from lobgen.lobgan.simulate import run_rollouts, sample_rollout_starts

FLOW_FEATURE_NAMES: tuple[str, ...] = (
    "flow_n_upd",
    "flow_n_trd",
    "flow_signed_vol",
    "flow_ofi_1",
    "flow_ofi_10",
)

MAIN_CONFIG_BY_RES: dict[str, str] = {
    "2s": "sample6m_2s_markov_cn0p05_flowfix",
    "1s": "sample6m_1s_markov_cn0p05_flowfix",
    "0p5s": "sample6m_0p5s_markov_cn0p05_flowfix",
}


def _batch_corr_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation between (N, T) arrays; returns 0.0 when either series is constant."""
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    num = np.sum(xm * ym, axis=1)
    den = np.sqrt(np.sum(xm * xm, axis=1) * np.sum(ym * ym, axis=1))
    out = np.zeros(x.shape[0], dtype=np.float64)
    valid = den > 1e-12
    out[valid] = num[valid] / den[valid]
    return np.clip(out, -1.0, 1.0)


def extract_block_features(blocks: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Extract interpretable summary features from raw 64 s blocks of shape (N, W, 45).

    Features cover mid-price dynamics (mean, std, zero share, lag-1 ACF of dm and |dm|),
    spread (mean, std, 1-tick share), per-level volume means/stds and neighbouring-level
    delta-volume correlations for both sides, and flow means/stds.
    """
    b = np.asarray(blocks, dtype=np.float64)
    if b.ndim != 3 or b.shape[2] != 45:
        raise ValueError(f"expected blocks of shape (N, W, 45), got {b.shape}")
    if b.shape[1] < 3:
        raise ValueError(f"block length W must be >= 3 to compute lag-1 correlations, got {b.shape[1]}")

    cols: list[np.ndarray] = []
    names: list[str] = []

    # 1. Mid-price changes
    dm = b[:, :, TARGET_DM]
    abs_dm = np.abs(dm)
    cols.extend(
        [
            dm.mean(axis=1),
            dm.std(axis=1),
            np.mean(dm == 0.0, axis=1),
            _batch_corr_1d(dm[:, :-1], dm[:, 1:]),
            _batch_corr_1d(abs_dm[:, :-1], abs_dm[:, 1:]),
        ]
    )
    names.extend(["dm_mean", "dm_std", "dm_zero_share", "dm_acf1", "abs_dm_acf1"])

    # 2. Spread
    sp = b[:, :, TARGET_SPREAD]
    cols.extend(
        [
            sp.mean(axis=1),
            sp.std(axis=1),
            np.mean(sp <= 1.0 + 1e-9, axis=1),
        ]
    )
    names.extend(["spread_mean", "spread_std", "spread_one_tick_share"])

    # 3. Per-level volumes (mean & std for levels 1..10, both sides)
    ask_v = b[:, :, TARGET_ASK_VOL]  # (N, W, 10)
    bid_v = b[:, :, TARGET_BID_VOL]  # (N, W, 10)
    ask_mean = ask_v.mean(axis=1)
    ask_std = ask_v.std(axis=1)
    bid_mean = bid_v.mean(axis=1)
    bid_std = bid_v.std(axis=1)
    for lvl in range(L):
        cols.append(ask_mean[:, lvl])
        names.append(f"ask_vol_{lvl + 1}_mean")
        cols.append(ask_std[:, lvl])
        names.append(f"ask_vol_{lvl + 1}_std")
    for lvl in range(L):
        cols.append(bid_mean[:, lvl])
        names.append(f"bid_vol_{lvl + 1}_mean")
        cols.append(bid_std[:, lvl])
        names.append(f"bid_vol_{lvl + 1}_std")

    # Neighbouring-level delta-volume correlations per side
    dv_ask = np.diff(ask_v, axis=1)  # (N, W-1, 10)
    dv_bid = np.diff(bid_v, axis=1)
    for lvl in range(L - 1):
        cols.append(_batch_corr_1d(dv_ask[:, :, lvl], dv_ask[:, :, lvl + 1]))
        names.append(f"ask_dv_corr_{lvl + 1}_{lvl + 2}")
    for lvl in range(L - 1):
        cols.append(_batch_corr_1d(dv_bid[:, :, lvl], dv_bid[:, :, lvl + 1]))
        names.append(f"bid_dv_corr_{lvl + 1}_{lvl + 2}")

    # 4. Flow columns (mean & std)
    flows = b[:, :, TARGET_FLOW]  # (N, W, 5)
    f_mean = flows.mean(axis=1)
    f_std = flows.std(axis=1)
    for fi, fname in enumerate(FLOW_FEATURE_NAMES):
        cols.append(f_mean[:, fi])
        names.append(f"{fname}_mean")
        cols.append(f_std[:, fi])
        names.append(f"{fname}_std")

    x = np.column_stack(cols).astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, names


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    if len(fpr) <= max_points:
        return [float(v) for v in fpr], [float(v) for v in tpr]
    idx = np.linspace(0, len(fpr) - 1, max_points).round().astype(int)
    idx = np.unique(idx)
    return [float(fpr[i]) for i in idx], [float(tpr[i]) for i in idx]


def run_block_classifier(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    day_indices: np.ndarray,
    feature_names: list[str],
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Train day-grouped 5-fold HistGradientBoostingClassifier on balanced real vs fake block features."""
    n = len(real_feats)
    if len(fake_feats) != n or len(day_indices) != n:
        raise ValueError("real_feats, fake_feats, and day_indices must have identical length")

    x = np.vstack([real_feats, fake_feats])
    y = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    groups = np.concatenate([day_indices, day_indices])

    n_unique_days = len(np.unique(day_indices))
    k_folds = min(n_splits, n_unique_days)
    if k_folds < 2:
        raise ValueError(f"need at least 2 distinct days for GroupKFold, got {n_unique_days}")

    gkf = GroupKFold(n_splits=k_folds)
    oof_prob = np.empty(len(y), dtype=np.float64)
    fold_accs: list[float] = []
    fold_aucs: list[float] = []
    fold_perm_means: list[np.ndarray] = []

    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(x, y, groups)):
        clf = HistGradientBoostingClassifier(random_state=seed + fold_i)
        clf.fit(x[tr_idx], y[tr_idx])
        prob = clf.predict_proba(x[te_idx])[:, 1]
        oof_prob[te_idx] = prob
        pred = (prob >= 0.5).astype(np.int32)
        fold_accs.append(float(accuracy_score(y[te_idx], pred)))
        fold_aucs.append(float(roc_auc_score(y[te_idx], prob)))

        perm = permutation_importance(
            clf,
            x[te_idx],
            y[te_idx],
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=seed + 100 + fold_i,
        )
        fold_perm_means.append(perm.importances_mean)

    perm_mat = np.asarray(fold_perm_means, dtype=np.float64)  # (k_folds, n_features)
    imp_mean = perm_mat.mean(axis=0)
    imp_std = perm_mat.std(axis=0, ddof=1) if k_folds > 1 else np.zeros_like(imp_mean)
    order = np.argsort(-imp_mean)

    fpr, tpr, _ = roc_curve(y, oof_prob)
    fpr_s, tpr_s = _downsample_roc(fpr, tpr)

    top_features = [
        {
            "feature": feature_names[int(idx)],
            "importance_mean": float(imp_mean[idx]),
            "importance_std": float(imp_std[idx]),
        }
        for idx in order[:15]
    ]

    return {
        "n_blocks_per_class": int(n),
        "n_days": int(n_unique_days),
        "n_folds": int(k_folds),
        "accuracy_mean": float(np.mean(fold_accs)),
        "accuracy_std": float(np.std(fold_accs, ddof=1)) if k_folds > 1 else 0.0,
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_std": float(np.std(fold_aucs, ddof=1)) if k_folds > 1 else 0.0,
        "oof_accuracy": float(accuracy_score(y, (oof_prob >= 0.5).astype(np.int32))),
        "oof_auc": float(roc_auc_score(y, oof_prob)),
        "fold_accuracies": fold_accs,
        "fold_aucs": fold_aucs,
        "roc_curve": {"fpr": fpr_s, "tpr": tpr_s},
        "top_features": top_features,
        # Arrays kept in memory for plotting, stripped before writing JSON
        "_oof_prob": oof_prob,
        "_y": y,
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def discover_main_runs(runs_dir: Path, resolutions: tuple[str, ...]) -> dict[str, list[Path]]:
    """Find Split A main-model run directories (with best.pt and transform.json) for each resolution."""
    found: dict[str, list[Path]] = {}
    for res in resolutions:
        cfg_name = MAIN_CONFIG_BY_RES[res]
        prefix = f"{cfg_name}_splitA_"
        matches = [
            p
            for p in sorted(runs_dir.glob(f"{prefix}*"))
            if p.is_dir() and (p / "best.pt").is_file() and (p / "transform.json").is_file()
        ]
        found[res] = matches
    return found


def plot_group_i_figures(
    results: dict[str, Any],
    plot_cache: dict[str, Any],
    out_dir: Path,
    *,
    primary_res: str = "2s",
) -> list[tuple[Path, str]]:
    """Generate all five Group I diagnostic plots (PNG 300 dpi + PDF) for the classifier test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[Path, str]] = []
    res_data = results["resolutions"].get(primary_res)
    if res_data is None:
        primary_res = next(iter(results["resolutions"]))
        res_data = results["resolutions"][primary_res]

    periods = [p for p in ("test", "stress") if p in res_data["periods"]]
    p_titles = {"test": "June Test", "stress": "April Stress"}

    # 1. ROC curves: GAN seeds + k-NN, June and April panels
    fig, axes = plt.subplots(1, len(periods), figsize=(5.8 * len(periods), 4.8), sharey=True, squeeze=False)
    for col, period in enumerate(periods):
        ax = axes[0, col]
        pdata = res_data["periods"][period]
        ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.500)")

        knn_r = pdata.get("knn")
        if knn_r:
            ax.plot(
                knn_r["roc_curve"]["fpr"],
                knn_r["roc_curve"]["tpr"],
                color=KNN_COLOR,
                linewidth=2.2,
                label=f"k-NN (AUC = {knn_r['auc_mean']:.3f} ± {knn_r['auc_std']:.3f})",
            )

        for si, gan_r in enumerate(pdata["gan_runs"]):
            seed = gan_r["seed"]
            ax.plot(
                gan_r["roc_curve"]["fpr"],
                gan_r["roc_curve"]["tpr"],
                color=SEED_COLORS[si % len(SEED_COLORS)],
                linewidth=1.9,
                label=f"GAN s{seed} (AUC = {gan_r['auc_mean']:.3f} ± {gan_r['auc_std']:.3f})",
            )

        ax.set_xlabel("False positive rate")
        if col == 0:
            ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC Curves ({primary_res}) — {p_titles[period]}")
        ax.legend(frameon=False, fontsize=8.2, loc="lower right")
        _style_axis(ax)
    fig.tight_layout()
    p_roc, _ = _save_fig(fig, out_dir / "i01_roc_curves")
    entries.append((p_roc, f"Group I: ROC curves for {primary_res} GAN seeds and k-NN (June and April)"))

    # 2. Top-5 feature importance bars (held-out permutation ΔAUC averaged across GAN seeds)
    fig, axes = plt.subplots(1, len(periods), figsize=(6.2 * len(periods), 4.2), squeeze=False)
    top5_by_period: dict[str, list[str]] = {}
    for col, period in enumerate(periods):
        ax = axes[0, col]
        gan_runs = res_data["periods"][period]["gan_runs"]
        agg_mean: dict[str, list[float]] = {}
        agg_std: dict[str, list[float]] = {}
        for g in gan_runs:
            for item in g["top_features"]:
                agg_mean.setdefault(item["feature"], []).append(item["importance_mean"])
                agg_std.setdefault(item["feature"], []).append(item["importance_std"])
        ranked = sorted(agg_mean.items(), key=lambda kv: -np.mean(kv[1]))[:5]
        top_names = [k for k, _ in ranked]
        top5_by_period[period] = top_names
        means = np.array([float(np.mean(agg_mean[k])) for k in top_names])
        stds = np.array([float(np.mean(agg_std[k])) for k in top_names])

        y_pos = np.arange(len(top_names))[::-1]
        ax.barh(y_pos, means, xerr=stds, color=GAN_COLOR, alpha=0.88, capsize=3.5, ecolor="#0c3559")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_names, fontsize=9)
        ax.set_xlabel("Held-out permutation importance (Δ ROC-AUC)")
        ax.set_title(f"Top 5 Giveaway Features ({primary_res} GAN) — {p_titles[period]}")
        _style_axis(ax)
    fig.tight_layout()
    p_imp, _ = _save_fig(fig, out_dir / "i02_feature_importance")
    entries.append((p_imp, f"Group I: top-5 held-out permutation feature importances ({primary_res} GAN)"))

    # 3. Giveaway feature distributions: real vs GAN histograms for top 5 features
    primary_cache = plot_cache.get(primary_res, {})
    valid_dist_periods = [p for p in periods if p in primary_cache and top5_by_period.get(p)]
    if valid_dist_periods:
        fig, axes = plt.subplots(
            len(valid_dist_periods),
            5,
            figsize=(16.5, 3.4 * len(valid_dist_periods)),
            squeeze=False,
        )
        for row, period in enumerate(valid_dist_periods):
            pc = primary_cache[period]
            fnames = pc["feature_names"]
            name_to_idx = {fn: i for i, fn in enumerate(fnames)}
            rf = pc["real_feats"]
            gf = pc["gan_feats_seed0"]
            for col, feat in enumerate(top5_by_period[period]):
                ax = axes[row, col]
                idx = name_to_idx[feat]
                rv = rf[:, idx]
                gv = gf[:, idx]
                both = np.concatenate([rv, gv])
                lo, hi = np.quantile(both, [0.01, 0.99])
                if hi <= lo + 1e-12:
                    lo, hi = float(both.min()) - 0.1, float(both.max()) + 0.1
                bins = np.linspace(lo, hi, 35)
                ax.hist(rv, bins=bins, density=True, color=REAL_COLOR, alpha=0.45, label="Real")
                ax.hist(gv, bins=bins, density=True, color=GAN_COLOR, alpha=0.45, label="GAN")
                ax.axvline(float(np.median(rv)), color=REAL_COLOR, linestyle="--", linewidth=1.1)
                ax.axvline(float(np.median(gv)), color=GAN_COLOR, linestyle="--", linewidth=1.1)
                ax.set_title(f"{p_titles[period]}: {feat}", fontsize=9)
                if col == 0:
                    ax.set_ylabel("Density")
                    ax.legend(frameon=False, fontsize=7.5)
                _style_axis(ax)
        fig.suptitle(f"Giveaway Feature Distributions ({primary_res} Main GAN vs Real)", fontsize=12, y=1.01)
        fig.tight_layout()
        p_dist, _ = _save_fig(fig, out_dir / "i03_giveaway_distributions")
        entries.append((p_dist, f"Group I: real vs GAN histograms of the top-5 giveaway features ({primary_res})"))

    # 4. Classifier score histogram: out-of-fold P(fake) for real vs fake blocks (GAN and k-NN)
    if valid_dist_periods:
        fig, axes = plt.subplots(
            len(valid_dist_periods),
            2,
            figsize=(11.2, 3.6 * len(valid_dist_periods)),
            sharex=True,
            squeeze=False,
        )
        bins = np.linspace(0.0, 1.0, 32)
        for row, period in enumerate(valid_dist_periods):
            pc = primary_cache[period]
            pdata = res_data["periods"][period]
            for col, (label, oof_key, color, auc_val) in enumerate(
                [
                    (
                        f"GAN s{pdata['gan_runs'][0]['seed']}",
                        "gan_oof_seed0",
                        GAN_COLOR,
                        pdata["gan_runs"][0]["auc_mean"],
                    ),
                    (
                        "k-NN (k=50)",
                        "knn_oof",
                        KNN_COLOR,
                        pdata["knn"]["auc_mean"] if pdata.get("knn") else float("nan"),
                    ),
                ]
            ):
                ax = axes[row, col]
                if oof_key not in pc:
                    ax.axis("off")
                    continue
                prob, y_true = pc[oof_key]
                ax.hist(prob[y_true == 0], bins=bins, density=True, color=REAL_COLOR, alpha=0.45, label="Real blocks")
                ax.hist(prob[y_true == 1], bins=bins, density=True, color=color, alpha=0.50, label=f"{label} blocks")
                ax.axvline(0.5, color="#666666", linestyle=":", linewidth=1.1)
                ax.set_title(f"{p_titles[period]} — {label} (AUC = {auc_val:.3f})", fontsize=10)
                if col == 0:
                    ax.set_ylabel("Density")
                if row == len(valid_dist_periods) - 1:
                    ax.set_xlabel("Out-of-fold P(fake)")
                ax.legend(frameon=False, fontsize=8)
                _style_axis(ax)
        fig.suptitle(f"Classifier Score Distributions ({primary_res})", fontsize=12, y=1.01)
        fig.tight_layout()
        p_score, _ = _save_fig(fig, out_dir / "i04_score_histogram")
        entries.append((p_score, f"Group I: out-of-fold P(fake) distributions for real vs fake blocks ({primary_res})"))

    # 5. AUC by step size (0.5 s, 1 s, 2 s side by side, GAN vs k-NN)
    res_order = [r for r in ("0p5s", "1s", "2s") if r in results["resolutions"]]
    res_labels = {"0p5s": "0.5 s", "1s": "1 s", "2s": "2 s"}
    all_periods = [p for p in ("test", "stress") if any(p in results["resolutions"][r]["periods"] for r in res_order)]
    fig, axes = plt.subplots(1, len(all_periods), figsize=(5.6 * len(all_periods), 4.4), sharey=True, squeeze=False)
    x = np.arange(len(res_order))
    width = 0.34

    for col, period in enumerate(all_periods):
        ax = axes[0, col]
        gan_means, gan_lo, gan_hi = [], [], []
        knn_means, knn_stds = [], []
        for r in res_order:
            pdata = results["resolutions"][r]["periods"].get(period)
            if not pdata:
                gan_means.append(np.nan)
                gan_lo.append(0.0)
                gan_hi.append(0.0)
                knn_means.append(np.nan)
                knn_stds.append(0.0)
                continue
            g_aucs = [g["auc_mean"] for g in pdata["gan_runs"]]
            gm = float(np.mean(g_aucs))
            gan_means.append(gm)
            if len(g_aucs) > 1:
                gan_lo.append(gm - float(np.min(g_aucs)))
                gan_hi.append(float(np.max(g_aucs)) - gm)
            else:
                gan_lo.append(pdata["gan_runs"][0]["auc_std"])
                gan_hi.append(pdata["gan_runs"][0]["auc_std"])
            if pdata.get("knn"):
                knn_means.append(pdata["knn"]["auc_mean"])
                knn_stds.append(pdata["knn"]["auc_std"])
            else:
                knn_means.append(np.nan)
                knn_stds.append(0.0)

        bars_g = ax.bar(
            x - width / 2,
            gan_means,
            width=width,
            color=GAN_COLOR,
            alpha=0.88,
            yerr=np.vstack([gan_lo, gan_hi]),
            capsize=4,
            error_kw={"elinewidth": 1.2, "ecolor": "#0c3559"},
            label="LOB GAN (seed range / fold std)",
        )
        bars_k = ax.bar(
            x + width / 2,
            knn_means,
            width=width,
            color=KNN_COLOR,
            alpha=0.88,
            yerr=knn_stds,
            capsize=4,
            error_kw={"elinewidth": 1.2, "ecolor": "#8c4200"},
            label="k-NN (k=50, fold std)",
        )
        for bars in (bars_g, bars_k):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.annotate(
                        f"{h:.3f}",
                        (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8.2,
                    )
        ax.axhline(0.50, color=REAL_COLOR, linestyle="--", linewidth=1.0, label="Indistinguishable (0.50)")
        ax.axhline(0.70, color="#c0392b", linestyle=":", linewidth=1.0, label="Easy to spot (0.70)")
        ax.set_xticks(x)
        ax.set_xticklabels([res_labels[r] for r in res_order], fontsize=10)
        ax.set_xlabel("Grid step size")
        if col == 0:
            ax.set_ylabel("ROC-AUC (5-fold day GroupKFold)")
        ax.set_ylim(0.45, 1.09)
        ax.set_title(f"Classifier AUC by Step Size — {p_titles[period]}")
        _style_axis(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    p_step, _ = _save_fig(fig, out_dir / "i05_auc_by_step_size")
    entries.append((p_step, "Group I: real-vs-fake ROC-AUC across 0.5 s, 1 s, and 2 s (GAN vs k-NN)"))
    return entries


def build_discriminator_markdown(results: dict[str, Any]) -> str:
    """Render a Markdown report summarising real-vs-fake classifier accuracy, AUC, and top features."""
    cfg_info = results["config"]
    lines: list[str] = [
        "# Real-vs-Fake Block Classifier Test (64 s Blocks)",
        "",
        f"- **Classifier**: `HistGradientBoostingClassifier` (default settings), "
        f"`GroupKFold` by trading day ({cfg_info['n_splits']} folds), balanced labels "
        f"({cfg_info['n_starts']} real + {cfg_info['n_starts']} fake blocks per evaluation).",
        "- **Interpretation**: accuracy near 50% / ROC-AUC near 0.50 means blocks are indistinguishable; "
        "ROC-AUC above ~0.70 means fakes are easy to spot. The key reference is LOB GAN vs k-NN (`k = 50`).",
        "",
        "## 1. Summary — LOB GAN vs k-NN Across Step Sizes",
        "",
        "| Step Size | Period | Model | Seeds | Accuracy (mean ± fold std) | ROC-AUC (mean ± fold std) | Top Giveaway Feature |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    p_labels = {"test": "June test", "stress": "April stress"}
    for res in ("2s", "1s", "0p5s"):
        if res not in results["resolutions"]:
            continue
        r_data = results["resolutions"][res]
        for period in ("test", "stress"):
            if period not in r_data["periods"]:
                continue
            pdata = r_data["periods"][period]
            gan_runs = pdata["gan_runs"]
            if len(gan_runs) > 1:
                acc_m = float(np.mean([g["accuracy_mean"] for g in gan_runs]))
                acc_s = float(np.std([g["accuracy_mean"] for g in gan_runs], ddof=1))
                auc_m = float(np.mean([g["auc_mean"] for g in gan_runs]))
                auc_s = float(np.std([g["auc_mean"] for g in gan_runs], ddof=1))
                top_f = gan_runs[0]["top_features"][0]["feature"]
                lines.append(
                    f"| {res} | {p_labels[period]} | LOB GAN (mean ± seed std) | {len(gan_runs)} | "
                    f"{100 * acc_m:.2f}% ± {100 * acc_s:.2f}% | {auc_m:.4f} ± {auc_s:.4f} | `{top_f}` |"
                )
            for g in gan_runs:
                top_f = g["top_features"][0]["feature"]
                lines.append(
                    f"| {res} | {p_labels[period]} | LOB GAN s{g['seed']} | 1 | "
                    f"{100 * g['accuracy_mean']:.2f}% ± {100 * g['accuracy_std']:.2f}% | "
                    f"{g['auc_mean']:.4f} ± {g['auc_std']:.4f} | `{top_f}` |"
                )
            knn = pdata.get("knn")
            if knn:
                top_f = knn["top_features"][0]["feature"]
                lines.append(
                    f"| {res} | {p_labels[period]} | k-NN (k=50) | 1 | "
                    f"{100 * knn['accuracy_mean']:.2f}% ± {100 * knn['accuracy_std']:.2f}% | "
                    f"{knn['auc_mean']:.4f} ± {knn['auc_std']:.4f} | `{top_f}` |"
                )
    lines.append("")

    # Top-5 features per resolution & period
    lines.append("## 2. Top 5 Giveaway Features (Held-Out Permutation Δ ROC-AUC)")
    lines.append("")
    for res in ("2s", "1s", "0p5s"):
        if res not in results["resolutions"]:
            continue
        r_data = results["resolutions"][res]
        for period in ("test", "stress"):
            if period not in r_data["periods"]:
                continue
            pdata = r_data["periods"][period]
            gan_runs = pdata["gan_runs"]
            knn = pdata.get("knn")
            lines.append(f"### {res} — {p_labels[period]}")
            lines.append("")
            lines.append("| Rank | LOB GAN Feature | GAN ΔAUC (mean ± fold std) | k-NN Feature | k-NN ΔAUC (mean ± fold std) |")
            lines.append("| ---: | --- | ---: | --- | ---: |")

            # Aggregate GAN permutation importance across seeds for this resolution/period
            agg_m: dict[str, list[float]] = {}
            agg_s: dict[str, list[float]] = {}
            for g in gan_runs:
                for it in g["top_features"]:
                    agg_m.setdefault(it["feature"], []).append(it["importance_mean"])
                    agg_s.setdefault(it["feature"], []).append(it["importance_std"])
            gan_top5 = sorted(agg_m.items(), key=lambda kv: -np.mean(kv[1]))[:5]
            knn_top5 = knn["top_features"][:5] if knn else []

            for rank in range(5):
                if rank < len(gan_top5):
                    gf_name = gan_top5[rank][0]
                    gm = float(np.mean(agg_m[gf_name]))
                    gs = float(np.mean(agg_s[gf_name]))
                    g_cell = f"`{gf_name}` | {gm:.4f} ± {gs:.4f}"
                else:
                    g_cell = "- | -"
                if rank < len(knn_top5):
                    kf = knn_top5[rank]
                    k_cell = f"`{kf['feature']}` | {kf['importance_mean']:.4f} ± {kf['importance_std']:.4f}"
                else:
                    k_cell = "- | -"
                lines.append(f"| {rank + 1} | {g_cell} | {k_cell} |")
            lines.append("")

    return "\n".join(lines)


def evaluate_discriminator_suite(
    run_dirs_by_res: dict[str, list[Path]],
    *,
    split: str = "A",
    n_starts: int = 4_000,
    n_splits: int = 5,
    n_repeats: int = 5,
    knn_k: int = 50,
    knn_bank_size: int = 50_000,
    device: str = "auto",
    start_seed: int = 0,
    rollout_seed: int = 1,
    clf_seed: int = 42,
    fig_dir: Path | None = None,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full real-vs-fake classifier evaluation across resolutions, seeds, periods, and k-NN."""
    t_all = time.perf_counter()
    days = cfg.available_days()
    sp = cfg.split_days(split, days)
    eval_periods = [("test", sp["test"])]
    if sp.get("stress"):
        eval_periods.append(("stress", sp["stress"]))

    results: dict[str, Any] = {
        "config": {
            "split": split,
            "n_starts": n_starts,
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "knn_k": knn_k,
            "knn_bank_size": knn_bank_size,
            "start_seed": start_seed,
            "rollout_seed": rollout_seed,
            "clf_seed": clf_seed,
        },
        "resolutions": {},
    }
    plot_cache: dict[str, dict[str, Any]] = {}

    for res, run_dirs in run_dirs_by_res.items():
        if not run_dirs:
            continue
        w = cfg.block_steps(res)
        print(f"\n[disc] === Resolution {res} (horizon={w} steps = 64 s, {len(run_dirs)} GAN run(s)) ===")

        # Load the first run's transform for shared k-NN and day-array normalisation (all Split A runs at `res` share it)
        first_ema, shared_tf, first_meta, dev = load_ema_checkpoint(run_dirs[0], device=device)
        train_arrs = [load_day_arrays(d, res, shared_tf) for d in sp["train"]]
        print(f"[disc] fitting k-NN (k={knn_k}, bank={knn_bank_size}) on {len(train_arrs)} train days...")
        knn = KNNAnalogBaseline.fit(train_arrs, k=knn_k, max_bank_size=knn_bank_size, seed=clf_seed)

        res_entry: dict[str, Any] = {"horizon_steps": w, "periods": {}}
        plot_cache[res] = {}

        # Pre-load all GAN checkpoints for this resolution
        loaded_runs: list[tuple[Path, Any, GANTransform, dict[str, Any], Any]] = [
            (run_dirs[0], first_ema, shared_tf, first_meta, dev)
        ]
        for rd in run_dirs[1:]:
            ema_i, tf_i, meta_i, dev_i = load_ema_checkpoint(rd, device=device)
            loaded_runs.append((rd, ema_i, tf_i, meta_i, dev_i))

        for period_name, period_days in eval_periods:
            t_p = time.perf_counter()
            print(f"[disc] {res} / {period_name}: loading {len(period_days)} days & sampling {n_starts} starts...")
            period_arrs = [load_day_arrays(d, res, shared_tf) for d in period_days]
            starts = sample_rollout_starts(
                period_arrs,
                n_starts=n_starts,
                horizon_steps=w,
                res=res,
                seed=start_seed,
            )
            real_feats, feature_names = extract_block_features(starts.real_future)

            # k-NN rollouts + classifier
            t_k = time.perf_counter()
            knn_roll = run_rollouts(starts, knn.sample_step, shared_tf, res=res, n_paths=1, seed=rollout_seed)
            knn_feats, _ = extract_block_features(knn_roll.paths[:, 0])
            knn_res = run_block_classifier(
                real_feats,
                knn_feats,
                starts.day_indices,
                feature_names,
                n_splits=n_splits,
                n_repeats=n_repeats,
                seed=clf_seed,
            )
            print(
                f"  k-NN      | acc={100 * knn_res['accuracy_mean']:.2f}% ± {100 * knn_res['accuracy_std']:.2f}% "
                f"| auc={knn_res['auc_mean']:.4f} ± {knn_res['auc_std']:.4f} "
                f"| top={knn_res['top_features'][0]['feature']} ({time.perf_counter() - t_k:.1f}s)"
            )

            gan_results: list[dict[str, Any]] = []
            gan_feats_seed0: np.ndarray | None = None
            gan_oof_seed0: tuple[np.ndarray, np.ndarray] | None = None

            for ri, (rd, ema_i, tf_i, meta_i, dev_i) in enumerate(loaded_runs):
                t_g = time.perf_counter()
                step_fn = make_gan_step_sampler(ema_i, tf_i, dev_i)
                gan_roll = run_rollouts(starts, step_fn, tf_i, res=res, n_paths=1, seed=rollout_seed)
                gan_feats, _ = extract_block_features(gan_roll.paths[:, 0])
                gan_res = run_block_classifier(
                    real_feats,
                    gan_feats,
                    starts.day_indices,
                    feature_names,
                    n_splits=n_splits,
                    n_repeats=n_repeats,
                    seed=clf_seed,
                )
                gan_res["run_name"] = rd.name
                gan_res["config_name"] = meta_i.get("config_name")
                gan_res["seed"] = int(meta_i["seed"])
                gan_results.append(gan_res)
                if ri == 0:
                    gan_feats_seed0 = gan_feats
                    gan_oof_seed0 = (gan_res["_oof_prob"], gan_res["_y"])
                print(
                    f"  GAN s{meta_i['seed']:<4} | acc={100 * gan_res['accuracy_mean']:.2f}% ± {100 * gan_res['accuracy_std']:.2f}% "
                    f"| auc={gan_res['auc_mean']:.4f} ± {gan_res['auc_std']:.4f} "
                    f"| top={gan_res['top_features'][0]['feature']} ({time.perf_counter() - t_g:.1f}s)"
                )

            res_entry["periods"][period_name] = {
                "n_days": len(period_days),
                "days": [d.isoformat() for d in period_days],
                "elapsed_s": round(time.perf_counter() - t_p, 2),
                "knn": _strip_private(knn_res),
                "gan_runs": [_strip_private(g) for g in gan_results],
            }
            plot_cache[res][period_name] = {
                "feature_names": feature_names,
                "real_feats": real_feats,
                "gan_feats_seed0": gan_feats_seed0,
                "gan_oof_seed0": gan_oof_seed0,
                "knn_oof": (knn_res["_oof_prob"], knn_res["_y"]),
            }

        results["resolutions"][res] = res_entry

    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)

    if report_dir is not None:
        rep_dir = Path(report_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        json_path = rep_dir / "discriminator_test.json"
        md_path = rep_dir / "discriminator_test.md"
        json_path.write_text(json.dumps(_strip_private(results), indent=2) + "\n")
        md_path.write_text(build_discriminator_markdown(results))
        print(f"\n[disc] saved -> {json_path}, {md_path}")

    if fig_dir is not None:
        f_dir = Path(fig_dir)
        entries = plot_group_i_figures(results, plot_cache, f_dir, primary_res="2s")
        update_figures_index(f_dir.parent / "INDEX.md", "Group I: Real-vs-Fake Classifier Test (Task 2)", entries)
        print(f"[disc] saved {len(entries)} Group I figures -> {f_dir}")

    return results


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run real-vs-fake 64 s block classifier test for LOB GAN and k-NN.")
    ap.add_argument("--runs-dir", type=Path, default=cfg.OUT_DIR / "lobgan" / "runs")
    ap.add_argument("--res", nargs="+", default=["2s", "1s", "0p5s"], choices=tuple(cfg.RESOLUTIONS))
    ap.add_argument("--split", default="A")
    ap.add_argument("--n-starts", type=int, default=4_000)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--knn-k", type=int, default=50)
    ap.add_argument("--knn-bank-size", type=int, default=50_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--report-dir", type=Path, default=cfg.REPO_ROOT / "reports")
    ap.add_argument("--fig-dir", type=Path, default=cfg.REPO_ROOT / "figures" / "i_task2")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    run_dirs_by_res = discover_main_runs(args.runs_dir, tuple(args.res))
    for res, paths in run_dirs_by_res.items():
        print(f"[disc] discovered {len(paths)} run(s) for {res}: {[p.name for p in paths]}")
    if not any(run_dirs_by_res.values()):
        raise SystemExit(f"no trained main-model checkpoints found under {args.runs_dir}")

    evaluate_discriminator_suite(
        run_dirs_by_res,
        split=args.split,
        n_starts=args.n_starts,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        knn_k=args.knn_k,
        knn_bank_size=args.knn_bank_size,
        device=args.device,
        fig_dir=args.fig_dir,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    main()
