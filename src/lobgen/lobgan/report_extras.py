"""Extra realism checks reporting: figures and Markdown sections from evaluation JSONs.

Reads one or more `*_eval_best.json` files produced by `lobgen.lobgan.evaluate` and renders:
  1. Signature plot (realised variance per second vs sampling interval, plus gen/real ratio)
  2. Average book shape (mean volume across levels 1-10 per side, plus L1 queue KS/W1)
  3. Intraday seasonality (4 UTC buckets x volatility, spread, depth)
  4. VSTOXX cross-market link (Spearman correlations with 64 s RV and spread, test and stress)

Supports single-run reports, multi-seed aggregation per model/resolution, optional real
day-to-day envelopes from local snapshot grids, and idempotent updates of `reports/*_eval_best.md`.

CLI:
  uv run python -m lobgen.lobgan.report_extras --json-dir reports/json --update-reports
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import NS, sample_window_ns
from lobgen.common.context import mid_change, mid_price
from lobgen.common.transforms import L, extract_book_state

REAL_COLOR = "#111111"
GAN_COLOR = "#1f77b4"
KNN_COLOR = "#ff7f0e"
SEED_COLORS = ("#1f77b4", "#4fa3d9", "#0c4a7a", "#7ec4eb")
RANGE_COLOR = "#bdbdbd"
TARGET_BAND_COLOR = "#d4edda"

SIGNATURE_INTERVALS_S: tuple[int, ...] = (2, 4, 10, 30, 60, 120, 300)
SEASONALITY_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("07:30-09:30", 7.5, 9.5),
    ("09:30-11:30", 9.5, 11.5),
    ("11:30-13:30", 11.5, 13.5),
    ("13:30-15:00", 13.5, 15.01),
)
REALISM_SECTION_HEADER = "## 5. Extra Realism Checks"


def _save_fig(fig: plt.Figure, out_stem: Path) -> tuple[Path, Path]:
    """Save figure as 300 dpi PNG and vector PDF, then close it."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.6)


def _run_label(eval_result: dict[str, Any]) -> str:
    meta = eval_result.get("meta", {})
    name = meta.get("config_name") or Path(meta.get("run_dir", "run")).name
    seed = meta.get("seed")
    return f"{name} (s{seed})" if seed is not None else str(name)


def _interval_seconds(label: str) -> float:
    return float(label.rstrip("s"))


def _sorted_sig_keys(sig: dict[str, Any]) -> list[str]:
    return sorted(sig.keys(), key=_interval_seconds)


def compute_real_day_ranges(
    split: str,
    res: str,
    period: str,
) -> dict[str, Any] | None:
    """Compute day-to-day min/max envelopes for signature, depth profile, and seasonality from real grids.

    Returns None cleanly if local snapshot files are unavailable so plotting remains portable.
    """
    try:
        days = cfg.available_days()
        sp = cfg.split_days(split, days)
    except Exception:
        return None
    period_days = sp.get(period, [])
    if not period_days:
        return None

    dt = cfg.step_s(res)
    sig_per_day: dict[str, list[float]] = {f"{hs}s": [] for hs in SIGNATURE_INTERVALS_S}
    ask_per_day: list[np.ndarray] = []
    bid_per_day: list[np.ndarray] = []
    seas_per_day: dict[str, dict[str, list[float]]] = {
        label: {"vol_rms": [], "spread_mean": [], "depth_mean": []}
        for label, _, _ in SEASONALITY_BUCKETS
    }

    loaded = 0
    for day in period_days:
        snap = cfg.snapshot_path("fesx", res, day)
        if not snap.is_file():
            continue
        df = pd.read_parquet(snap)
        t_all = df["t_ns"].to_numpy(dtype=np.int64)
        t_lo, t_hi = sample_window_ns(day)
        mask = (t_all >= t_lo) & (t_all <= t_hi)
        if not mask.any():
            continue

        mid = mid_price(df)[mask]
        dm = mid_change(mid_price(df))[mask]
        state = extract_book_state(df)[mask]
        t_ns = t_all[mask]
        loaded += 1

        # Signature plot per day (non-overlapping increments over sample window)
        cum = np.concatenate(([0.0], np.cumsum(dm)))
        n_steps = len(dm)
        for hs in SIGNATURE_INTERVALS_S:
            k = int(round(hs / dt))
            n_chunks = n_steps // k if k >= 1 else 0
            if k < 1 or n_chunks < 1:
                continue
            inc = cum[k : (n_chunks + 1) * k : k] - cum[0 : n_chunks * k : k]
            sig_per_day[f"{hs}s"].append(float(np.mean(inc * inc) / hs))

        # Depth profile per day
        ask_per_day.append(state[:, 19:29].mean(axis=0))
        bid_per_day.append(state[:, 29:39].mean(axis=0))

        # Intraday seasonality per day
        hrs = ((t_ns // NS) % 86_400) / 3600.0
        sp_vals = state[:, 0]
        dep_vals = state[:, 19:39].sum(axis=1)
        for label, lo_h, hi_h in SEASONALITY_BUCKETS:
            m = (hrs >= lo_h) & (hrs < hi_h)
            if not m.any():
                continue
            seas_per_day[label]["vol_rms"].append(float(np.sqrt(np.mean(dm[m] ** 2))))
            seas_per_day[label]["spread_mean"].append(float(np.mean(sp_vals[m])))
            seas_per_day[label]["depth_mean"].append(float(np.mean(dep_vals[m])))

    if loaded == 0:
        return None

    ask_arr = np.asarray(ask_per_day, dtype=np.float64)
    bid_arr = np.asarray(bid_per_day, dtype=np.float64)
    return {
        "n_days": loaded,
        "signature_plot": {
            k: {
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "p10": float(np.quantile(v, 0.10)),
                "p90": float(np.quantile(v, 0.90)),
            }
            for k, v in sig_per_day.items()
            if v
        },
        "depth_profile": {
            "ask_min": ask_arr.min(axis=0).tolist(),
            "ask_max": ask_arr.max(axis=0).tolist(),
            "bid_min": bid_arr.min(axis=0).tolist(),
            "bid_max": bid_arr.max(axis=0).tolist(),
        },
        "intraday_seasonality": {
            label: {
                metric: {
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
                for metric, vals in m_dict.items()
                if vals
            }
            for label, m_dict in seas_per_day.items()
        },
    }


def build_realism_markdown(eval_result: dict[str, Any]) -> str:
    """Render Markdown tables for signature plot, book shape, intraday seasonality, and VSTOXX link."""
    test = eval_result.get("test") or {}
    stress = eval_result.get("stress") or {}
    t_sf = test.get("stylized_facts") or {}
    s_sf = stress.get("stylized_facts") or {}
    t_vx = test.get("vstoxx_relationship") or {}
    s_vx = stress.get("vstoxx_relationship") or {}

    if not t_sf and not t_vx:
        return ""

    lines: list[str] = [REALISM_SECTION_HEADER, ""]
    src_h = t_sf.get("source_horizon")
    if src_h:
        s_src = s_sf.get("source_horizon")
        extra = f", April stress on `{s_src}` rollouts" if s_src else ""
        lines.append(
            f"_Stylized facts computed on `{src_h}` long rollouts (June test{extra}); "
            "VSTOXX correlations computed on 64 s block rollouts._"
        )
        lines.append("")

    # 5.1 Signature plot
    t_sig = t_sf.get("signature_plot") or {}
    s_sig = s_sf.get("signature_plot") or {}
    if t_sig:
        keys = _sorted_sig_keys(t_sig)
        in_band = sum(0.8 <= t_sig[k]["ratio_gen_over_real"] <= 1.25 for k in keys)
        lines.append("### 5.1 Signature Plot (Realised Variance per Second)")
        lines.append("")
        if s_sig:
            lines.append(
                "| Interval | Test Real RV/s | Test Gen RV/s | Test Ratio (Gen/Real) | "
                "April Real RV/s | April Gen RV/s | April Ratio (Gen/Real) |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for k in keys:
                tr = t_sig[k]
                sr = s_sig.get(k)
                s_cells = (
                    f"{sr['real_rv_per_s']:.5f} | {sr['gen_rv_per_s']:.5f} | {sr['ratio_gen_over_real']:.3f}"
                    if sr
                    else "- | - | -"
                )
                lines.append(
                    f"| {k} | {tr['real_rv_per_s']:.5f} | {tr['gen_rv_per_s']:.5f} | "
                    f"{tr['ratio_gen_over_real']:.3f} | {s_cells} |"
                )
        else:
            lines.append("| Interval | Test Real RV/s | Test Gen RV/s | Ratio (Gen/Real) |")
            lines.append("| --- | ---: | ---: | ---: |")
            for k in keys:
                tr = t_sig[k]
                lines.append(
                    f"| {k} | {tr['real_rv_per_s']:.5f} | {tr['gen_rv_per_s']:.5f} | "
                    f"{tr['ratio_gen_over_real']:.3f} |"
                )
        lines.append("")
        lines.append(f"_Test intervals inside the 0.80–1.25 ratio band: {in_band}/{len(keys)}._")
        lines.append("")

    # 5.2 Average book shape
    t_dp = t_sf.get("depth_profile") or {}
    if t_dp:
        lines.append("### 5.2 Average Book Shape & Level-1 Queue (Test)")
        lines.append("")
        q_real = t_dp.get("level1_queue_real_quantiles") or []
        q_gen = t_dp.get("level1_queue_gen_quantiles") or []
        q_note = ""
        if len(q_real) == 3 and len(q_gen) == 3:
            q_note = (
                f"; L1 queue p10/p50/p90 real = {q_real[0]:.0f}/{q_real[1]:.0f}/{q_real[2]:.0f}, "
                f"gen = {q_gen[0]:.0f}/{q_gen[1]:.0f}/{q_gen[2]:.0f} lots"
            )
        lines.append(
            f"- **Level-1 queue**: KS = `{t_dp['level1_queue_ks']:.4f}`, "
            f"W1 = `{t_dp['level1_queue_w1']:.2f}` lots{q_note}"
        )
        s_dp = s_sf.get("depth_profile") or {}
        if s_dp:
            lines.append(
                f"- **April Level-1 queue**: KS = `{s_dp['level1_queue_ks']:.4f}`, "
                f"W1 = `{s_dp['level1_queue_w1']:.2f}` lots"
            )
        lines.append("")
        lines.append("| Level | Bid Real (lots) | Bid Gen (lots) | Bid Gen/Real | Ask Real (lots) | Ask Gen (lots) | Ask Gen/Real |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for lvl in range(len(t_dp["ask_real"])):
            br = t_dp["bid_real"][lvl]
            bg = t_dp["bid_gen"][lvl]
            ar = t_dp["ask_real"][lvl]
            ag = t_dp["ask_gen"][lvl]
            lines.append(
                f"| L{lvl + 1} | {br:.1f} | {bg:.1f} | {bg / max(br, 1e-12):.3f} | "
                f"{ar:.1f} | {ag:.1f} | {ag / max(ar, 1e-12):.3f} |"
            )
        lines.append("")

    # 5.3 Intraday seasonality
    t_seas = t_sf.get("intraday_seasonality") or {}
    if t_seas:
        lines.append("### 5.3 Intraday Seasonality (Test, UTC Buckets)")
        lines.append("")
        lines.append(
            "| UTC Bucket | Vol RMS Real | Vol RMS Gen | Spread Real | Spread Gen | Depth Real (lots) | Depth Gen (lots) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, _, _ in SEASONALITY_BUCKETS:
            b = t_seas.get(label)
            if not b:
                continue
            lines.append(
                f"| {label} | {b['vol_rms_real']:.4f} | {b['vol_rms_gen']:.4f} | "
                f"{b['spread_mean_real']:.4f} | {b['spread_mean_gen']:.4f} | "
                f"{b['depth_mean_real']:.1f} | {b['depth_mean_gen']:.1f} |"
            )
        lines.append("")

    # 5.4 VSTOXX link
    vx_rows = [(p_name, vx) for p_name, vx in (("Test (June)", t_vx), ("Stress (April)", s_vx)) if "spearman_vx_rv_real" in vx]
    if vx_rows:
        lines.append("### 5.4 VSTOXX Cross-Market Link (64 s Blocks)")
        lines.append("")
        lines.append(
            "| Period | Valid Starts | Spearman(VSTOXX, 64s RV) Real | Spearman(VSTOXX, 64s RV) Gen | "
            "Spearman(VSTOXX, Spread) Real | Spearman(VSTOXX, Spread) Gen |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for p_name, vx in vx_rows:
            lines.append(
                f"| {p_name} | {vx['n_valid']} | {vx['spearman_vx_rv_real']:+.3f} | "
                f"{vx['spearman_vx_rv_gen']:+.3f} | {vx['spearman_vx_spread_real']:+.3f} | "
                f"{vx['spearman_vx_spread_gen']:+.3f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip()


def upsert_realism_section(md_path: Path, eval_result: dict[str, Any]) -> bool:
    """Append or replace Section 5 (`## 5. Extra Realism Checks`) inside an existing Markdown report."""
    section = build_realism_markdown(eval_result)
    if not section:
        return False
    text = md_path.read_text() if md_path.is_file() else ""
    pattern = re.compile(r"\n*## 5\. Extra Realism Checks\b.*\Z", flags=re.DOTALL)
    base = pattern.sub("", text).rstrip()
    updated = f"{base}\n\n{section}\n" if base else f"{section}\n"
    md_path.write_text(updated)
    return True


def _periods_present(evals: list[dict[str, Any]], key: str) -> list[str]:
    periods = ["test"]
    if all(e.get("stress") and e["stress"].get(key) for e in evals):
        periods.append("stress")
    return periods


def plot_signature(
    evals: list[dict[str, Any]],
    out_stem: Path,
    *,
    title_prefix: str = "",
    real_ranges: dict[str, dict[str, Any] | None] | None = None,
) -> tuple[Path, Path]:
    """Plot signature plot (log interval vs RV/s) and gen/real ratio for one or more seeds."""
    periods = _periods_present(evals, "stylized_facts")
    n_cols = len(periods)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(6.2 * n_cols, 5.4),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        sharex="col",
        squeeze=False,
    )

    for col, period in enumerate(periods):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        sigs = [e[period]["stylized_facts"]["signature_plot"] for e in evals]
        keys = _sorted_sig_keys(sigs[0])
        xs = np.array([_interval_seconds(k) for k in keys], dtype=np.float64)

        real_vals = np.array([sigs[0][k]["real_rv_per_s"] for k in keys], dtype=np.float64)
        gen_mat = np.array([[s[k]["gen_rv_per_s"] for k in keys] for s in sigs], dtype=np.float64)
        rat_mat = np.array([[s[k]["ratio_gen_over_real"] for k in keys] for s in sigs], dtype=np.float64)

        rng_info = (real_ranges or {}).get(period)
        if rng_info and rng_info.get("signature_plot"):
            sp_rng = rng_info["signature_plot"]
            if all(k in sp_rng for k in keys):
                r_lo = np.array([sp_rng[k]["min"] for k in keys])
                r_hi = np.array([sp_rng[k]["max"] for k in keys])
                ax_top.fill_between(
                    xs,
                    r_lo,
                    r_hi,
                    color=RANGE_COLOR,
                    alpha=0.35,
                    label=f"Real day range ({rng_info['n_days']}d)",
                )

        ax_top.plot(xs, real_vals, color=REAL_COLOR, marker="o", linewidth=2.0, label="Real")
        if len(evals) > 1:
            ax_top.fill_between(xs, gen_mat.min(axis=0), gen_mat.max(axis=0), color=GAN_COLOR, alpha=0.20)
            for si, ev in enumerate(evals):
                seed = ev["meta"].get("seed", si)
                ax_top.plot(
                    xs,
                    gen_mat[si],
                    color=SEED_COLORS[si % len(SEED_COLORS)],
                    linestyle="--",
                    marker="s",
                    markersize=3.8,
                    linewidth=1.1,
                    alpha=0.8,
                    label=f"GAN s{seed}",
                )
            ax_top.plot(xs, gen_mat.mean(axis=0), color=GAN_COLOR, marker="s", linewidth=2.2, label="GAN mean")
        else:
            ax_top.plot(xs, gen_mat[0], color=GAN_COLOR, marker="s", linewidth=2.0, label="GAN")

        ax_top.set_xscale("log")
        ax_top.set_ylabel("Realised variance / s (ticks²/s)")
        p_label = "June Test" if period == "test" else "April Stress"
        ax_top.set_title(f"{title_prefix}Signature Plot — {p_label}" if title_prefix else f"Signature Plot — {p_label}")
        ax_top.legend(frameon=False, fontsize=8, loc="best")
        _style_axis(ax_top)

        # Ratio panel
        ax_bot.axhspan(0.80, 1.25, color=TARGET_BAND_COLOR, alpha=0.65, label="Target [0.80, 1.25]")
        ax_bot.axhline(1.0, color=REAL_COLOR, linestyle=":", linewidth=1.1)
        if len(evals) > 1:
            ax_bot.fill_between(xs, rat_mat.min(axis=0), rat_mat.max(axis=0), color=GAN_COLOR, alpha=0.20)
            for si in range(len(evals)):
                ax_bot.plot(
                    xs,
                    rat_mat[si],
                    color=SEED_COLORS[si % len(SEED_COLORS)],
                    linestyle="--",
                    marker="s",
                    markersize=3.5,
                    linewidth=1.0,
                    alpha=0.8,
                )
            ax_bot.plot(xs, rat_mat.mean(axis=0), color=GAN_COLOR, marker="s", linewidth=2.0, label="Gen / Real mean")
        else:
            ax_bot.plot(xs, rat_mat[0], color=GAN_COLOR, marker="s", linewidth=1.8, label="Gen / Real")

        ax_bot.set_xscale("log")
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels(keys, fontsize=8)
        ax_bot.set_xlabel("Sampling interval")
        ax_bot.set_ylabel("Gen / Real")
        ymax = max(1.4, float(np.max(rat_mat)) * 1.12)
        ymin = min(0.65, float(np.min(rat_mat)) * 0.90)
        ax_bot.set_ylim(ymin, ymax)
        if col == 0:
            ax_bot.legend(frameon=False, fontsize=7.5, loc="upper left")
        _style_axis(ax_bot)

    fig.tight_layout()
    return _save_fig(fig, out_stem)


def plot_book_shape(
    evals: list[dict[str, Any]],
    out_stem: Path,
    *,
    title_prefix: str = "",
    real_ranges: dict[str, dict[str, Any] | None] | None = None,
) -> tuple[Path, Path]:
    """Plot average volume by level (1-10) for bid and ask sides with level-1 queue KS annotated."""
    periods = _periods_present(evals, "stylized_facts")
    n_rows = len(periods)
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.2, 4.1 * n_rows), sharey="row", squeeze=False)
    levels = np.arange(1, L + 1)

    for row, period in enumerate(periods):
        dps = [e[period]["stylized_facts"]["depth_profile"] for e in evals]
        ks_vals = [dp["level1_queue_ks"] for dp in dps]
        w1_vals = [dp["level1_queue_w1"] for dp in dps]
        ks_str = (
            f"L1 queue KS = {np.mean(ks_vals):.3f} ± {np.std(ks_vals, ddof=1):.3f}"
            if len(ks_vals) > 1
            else f"L1 queue KS = {ks_vals[0]:.3f}"
        )
        w1_str = f"W1 = {np.mean(w1_vals):.1f} lots"
        p_label = "June Test" if period == "test" else "April Stress"
        rng_info = (real_ranges or {}).get(period)

        for col, side in enumerate(("bid", "ask")):
            ax = axes[row, col]
            real_v = np.asarray(dps[0][f"{side}_real"], dtype=np.float64)
            gen_mat = np.asarray([dp[f"{side}_gen"] for dp in dps], dtype=np.float64)

            if rng_info and rng_info.get("depth_profile"):
                dp_rng = rng_info["depth_profile"]
                ax.fill_between(
                    levels,
                    dp_rng[f"{side}_min"],
                    dp_rng[f"{side}_max"],
                    color=RANGE_COLOR,
                    alpha=0.35,
                    label=f"Real day range ({rng_info['n_days']}d)",
                )

            ax.plot(levels, real_v, color=REAL_COLOR, marker="o", linewidth=2.0, label="Real")
            if len(evals) > 1:
                ax.fill_between(levels, gen_mat.min(axis=0), gen_mat.max(axis=0), color=GAN_COLOR, alpha=0.20)
                for si, ev in enumerate(evals):
                    seed = ev["meta"].get("seed", si)
                    ax.plot(
                        levels,
                        gen_mat[si],
                        color=SEED_COLORS[si % len(SEED_COLORS)],
                        linestyle="--",
                        marker="s",
                        markersize=3.6,
                        linewidth=1.1,
                        alpha=0.8,
                        label=f"GAN s{seed}",
                    )
                ax.plot(levels, gen_mat.mean(axis=0), color=GAN_COLOR, marker="s", linewidth=2.2, label="GAN mean")
            else:
                ax.plot(levels, gen_mat[0], color=GAN_COLOR, marker="s", linewidth=2.0, label="GAN")

            ax.set_xticks(levels)
            ax.set_xlabel("Order-book level")
            if col == 0:
                ax.set_ylabel("Mean volume (lots)")
            ax.set_title(f"{p_label} — {side.capitalize()} Side ({ks_str}, {w1_str})", fontsize=10)
            ax.legend(frameon=False, fontsize=8, loc="best")
            _style_axis(ax)

    if title_prefix:
        fig.suptitle(f"{title_prefix}Average Book Shape (Levels 1–10)", fontsize=12, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_stem)


def plot_intraday_seasonality(
    evals: list[dict[str, Any]],
    out_stem: Path,
    *,
    title_prefix: str = "",
    real_ranges: dict[str, dict[str, Any] | None] | None = None,
) -> tuple[Path, Path]:
    """Plot 4 UTC time-of-day buckets x 3 panels (volatility, spread, depth) for real vs generated."""
    periods = _periods_present(evals, "stylized_facts")
    n_rows = len(periods)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 4.0 * n_rows), squeeze=False)

    panels = (
        ("vol_rms", "Volatility RMS (ticks / step)"),
        ("spread_mean", "Mean spread (ticks)"),
        ("depth_mean", "Mean total depth (lots)"),
    )

    for row, period in enumerate(periods):
        seass = [e[period]["stylized_facts"]["intraday_seasonality"] for e in evals]
        buckets = [lbl for lbl, _, _ in SEASONALITY_BUCKETS if lbl in seass[0]]
        x = np.arange(len(buckets))
        width = 0.36
        p_label = "June Test" if period == "test" else "April Stress"
        rng_info = (real_ranges or {}).get(period)

        for col, (metric, ylabel) in enumerate(panels):
            ax = axes[row, col]
            real_vals = np.array([seass[0][b][f"{metric}_real"] for b in buckets], dtype=np.float64)
            gen_mat = np.array([[s[b][f"{metric}_gen"] for b in buckets] for s in seass], dtype=np.float64)
            gen_mean = gen_mat.mean(axis=0)

            ax.bar(x - width / 2, real_vals, width=width, color=REAL_COLOR, alpha=0.85, label="Real")
            if len(evals) > 1:
                yerr = np.vstack([gen_mean - gen_mat.min(axis=0), gen_mat.max(axis=0) - gen_mean])
                ax.bar(
                    x + width / 2,
                    gen_mean,
                    width=width,
                    color=GAN_COLOR,
                    alpha=0.85,
                    yerr=yerr,
                    capsize=3.5,
                    error_kw={"elinewidth": 1.2, "ecolor": "#0c3559"},
                    label=f"GAN (mean, {len(evals)} seeds)",
                )
            else:
                ax.bar(x + width / 2, gen_mean, width=width, color=GAN_COLOR, alpha=0.85, label="GAN")

            if rng_info and rng_info.get("intraday_seasonality"):
                s_rng = rng_info["intraday_seasonality"]
                if all(b in s_rng and metric in s_rng[b] for b in buckets):
                    lo = np.array([s_rng[b][metric]["min"] for b in buckets])
                    hi = np.array([s_rng[b][metric]["max"] for b in buckets])
                    ax.vlines(
                        x - width / 2,
                        lo,
                        hi,
                        color="#666666",
                        linewidth=1.5,
                        linestyle="-",
                        label="Real day min–max" if col == 0 else None,
                    )
                    ax.scatter(x - width / 2, hi, color="#666666", marker="_", s=45, zorder=4)
                    ax.scatter(x - width / 2, lo, color="#666666", marker="_", s=45, zorder=4)

            ax.set_xticks(x)
            ax.set_xticklabels(buckets, rotation=18, ha="right", fontsize=8.5)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{p_label} — {ylabel.split(' (')[0]}", fontsize=10)
            if metric == "spread_mean":
                ymin = min(float(real_vals.min()), float(gen_mat.min()))
                ax.set_ylim(max(0.95, ymin - 0.03), None)
            if col == 0:
                ax.legend(frameon=False, fontsize=8, loc="best")
            _style_axis(ax)

    if title_prefix:
        fig.suptitle(f"{title_prefix}Intraday Seasonality (UTC)", fontsize=12, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_stem)


def plot_vstoxx_link(
    evals: list[dict[str, Any]],
    out_stem: Path,
    *,
    title_prefix: str = "",
) -> tuple[Path, Path]:
    """Plot grouped bars of Spearman(VSTOXX, 64s RV) and Spearman(VSTOXX, spread) for Test and April."""
    periods = _periods_present(evals, "vstoxx_relationship")
    valid_periods = [p for p in periods if "spearman_vx_rv_real" in evals[0][p]["vstoxx_relationship"]]
    if not valid_periods:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No valid VSTOXX observations", ha="center", va="center")
        ax.axis("off")
        return _save_fig(fig, out_stem)

    fig, axes = plt.subplots(1, len(valid_periods), figsize=(5.4 * len(valid_periods), 4.2), sharey=True, squeeze=False)
    labels = ["VSTOXX vs 64s RV", "VSTOXX vs 64s Spread"]
    x = np.arange(len(labels))
    width = 0.34

    for col, period in enumerate(valid_periods):
        ax = axes[0, col]
        vxs = [e[period]["vstoxx_relationship"] for e in evals]
        real_vals = np.array([vxs[0]["spearman_vx_rv_real"], vxs[0]["spearman_vx_spread_real"]], dtype=np.float64)
        gen_mat = np.array(
            [[v["spearman_vx_rv_gen"], v["spearman_vx_spread_gen"]] for v in vxs],
            dtype=np.float64,
        )
        gen_mean = gen_mat.mean(axis=0)

        bars_r = ax.bar(x - width / 2, real_vals, width=width, color=REAL_COLOR, alpha=0.85, label="Real")
        if len(evals) > 1:
            yerr = np.vstack([gen_mean - gen_mat.min(axis=0), gen_mat.max(axis=0) - gen_mean])
            bars_g = ax.bar(
                x + width / 2,
                gen_mean,
                width=width,
                color=GAN_COLOR,
                alpha=0.85,
                yerr=yerr,
                capsize=4.0,
                error_kw={"elinewidth": 1.2, "ecolor": "#0c3559"},
                label=f"GAN (mean, {len(evals)} seeds)",
            )
            for si in range(len(evals)):
                ax.scatter(
                    x + width / 2 + (si - (len(evals) - 1) / 2) * 0.04,
                    gen_mat[si],
                    color="#0c3559",
                    s=20,
                    zorder=5,
                )
        else:
            bars_g = ax.bar(x + width / 2, gen_mean, width=width, color=GAN_COLOR, alpha=0.85, label="GAN")

        for bar in bars_r:
            h = bar.get_height()
            ax.annotate(
                f"{h:+.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4 if h >= 0 else -12),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )
        for idx_b, bar in enumerate(bars_g):
            h = bar.get_height()
            anchor_y = float(gen_mat[:, idx_b].max()) if h >= 0 else float(gen_mat[:, idx_b].min())
            ax.annotate(
                f"{h:+.2f}",
                (bar.get_x() + bar.get_width() / 2, anchor_y),
                xytext=(0, 5 if h >= 0 else -13),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=GAN_COLOR,
            )

        ax.axhline(0.0, color=REAL_COLOR, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        if col == 0:
            ax.set_ylabel("Spearman correlation")
        p_label = "June Test" if period == "test" else "April Stress"
        ax.set_title(f"{p_label} (n={vxs[0]['n_valid']})", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right" if col == 1 else "upper left")
        _style_axis(ax)

    lo = min(-0.1, float(min(ax.get_ylim()[0] for ax in axes[0])))
    hi = max(0.95, float(max(ax.get_ylim()[1] for ax in axes[0])) * 1.20)
    axes[0, 0].set_ylim(lo, hi)
    if title_prefix:
        fig.suptitle(f"{title_prefix}VSTOXX Cross-Market Relationship", fontsize=12, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_stem)


def generate_four_figures(
    evals: list[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str,
    title_prefix: str = "",
    real_ranges: dict[str, dict[str, Any] | None] | None = None,
) -> list[tuple[Path, str]]:
    """Generate all four extra realism check figures and return list of (png_path, description)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    desc_tag = title_prefix.rstrip(" —:-") if title_prefix else prefix
    entries: list[tuple[Path, str]] = []

    p1, _ = plot_signature(evals, out_dir / f"{prefix}_signature_plot", title_prefix=title_prefix, real_ranges=real_ranges)
    entries.append((p1, f"{desc_tag}: signature plot (realised variance/s vs interval and gen/real ratio)"))

    p2, _ = plot_book_shape(evals, out_dir / f"{prefix}_book_shape", title_prefix=title_prefix, real_ranges=real_ranges)
    entries.append((p2, f"{desc_tag}: average book shape (L1-10 bid/ask volume and L1 queue KS)"))

    p3, _ = plot_intraday_seasonality(
        evals, out_dir / f"{prefix}_intraday_seasonality", title_prefix=title_prefix, real_ranges=real_ranges
    )
    entries.append((p3, f"{desc_tag}: intraday seasonality across 4 UTC buckets (volatility, spread, depth)"))

    p4, _ = plot_vstoxx_link(evals, out_dir / f"{prefix}_vstoxx_link", title_prefix=title_prefix)
    entries.append((p4, f"{desc_tag}: VSTOXX Spearman correlations with 64 s RV and spread"))
    return entries


def build_multiseed_realism_summary(
    groups: list[tuple[str, list[dict[str, Any]]]],
    real_ranges_by_key: dict[tuple[str, str, str], dict[str, Any] | None],
) -> str:
    """Build a multi-seed Markdown summary of the four realism checks across main models/resolutions."""
    lines: list[str] = [
        "# Extra Realism Checks — Main Models Summary",
        "",
        "Checks computed from `reports/json/*_eval_best.json` (Split A main model per step size, "
        "grouping all available seeds together). Target rules of thumb: signature ratio in `[0.80, 1.25]`, "
        "generated curves inside the real day-to-day range, and VSTOXX Spearman correlations matching sign and scale.",
        "",
    ]

    # Summary table: Signature ratios
    lines.append("## 1. Signature Plot Ratios (Gen / Real RV per Second)")
    lines.append("")
    header_ints = [f"{hs}s" for hs in SIGNATURE_INTERVALS_S]
    lines.append("| Model (seeds) | Period | " + " | ".join(header_ints) + " | Inside [0.80, 1.25] | Inside Real Day Range |")
    lines.append("| --- | --- | " + " | ".join("---:" for _ in header_ints) + " | ---: | ---: |")
    for label, evals in groups:
        meta = evals[0]["meta"]
        for period in _periods_present(evals, "stylized_facts"):
            sigs = [e[period]["stylized_facts"]["signature_plot"] for e in evals]
            rng = real_ranges_by_key.get((meta["split"], meta["res"], period))
            cells = []
            in_band = 0
            in_day_rng = 0
            n_rng_checked = 0
            for k in header_ints:
                if k not in sigs[0]:
                    cells.append("-")
                    continue
                vals = [s[k]["ratio_gen_over_real"] for s in sigs]
                gen_mean = float(np.mean([s[k]["gen_rv_per_s"] for s in sigs]))
                m = float(np.mean(vals))
                if 0.80 <= m <= 1.25:
                    in_band += 1
                if len(vals) > 1:
                    cells.append(f"{m:.2f} ± {np.std(vals, ddof=1):.2f}")
                else:
                    cells.append(f"{m:.2f}")
                if rng and k in rng["signature_plot"]:
                    n_rng_checked += 1
                    if rng["signature_plot"][k]["min"] <= gen_mean <= rng["signature_plot"][k]["max"]:
                        in_day_rng += 1
            p_lbl = "June test" if period == "test" else "April stress"
            rng_str = f"{in_day_rng}/{n_rng_checked}" if n_rng_checked else "n/a"
            lines.append(
                f"| {label} ({len(evals)}) | {p_lbl} | " + " | ".join(cells) + f" | {in_band}/{len(header_ints)} | {rng_str} |"
            )
    lines.append("")

    # Summary table: Book shape & L1 queue
    lines.append("## 2. Average Book Shape & Level-1 Queue")
    lines.append("")
    lines.append(
        "| Model (seeds) | Period | L1 Queue KS | L1 Queue W1 (lots) | Mean L1-10 Depth Ratio (Gen/Real) | Levels Inside Real Day Range (of 20) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for label, evals in groups:
        meta = evals[0]["meta"]
        for period in _periods_present(evals, "stylized_facts"):
            dps = [e[period]["stylized_facts"]["depth_profile"] for e in evals]
            ks_v = [dp["level1_queue_ks"] for dp in dps]
            w1_v = [dp["level1_queue_w1"] for dp in dps]
            ratios = [
                (sum(dp["ask_gen"]) + sum(dp["bid_gen"])) / max(sum(dp["ask_real"]) + sum(dp["bid_real"]), 1e-12)
                for dp in dps
            ]
            rng = real_ranges_by_key.get((meta["split"], meta["res"], period))
            in_rng_str = "n/a"
            if rng and rng.get("depth_profile"):
                dp_r = rng["depth_profile"]
                ask_m = np.mean([dp["ask_gen"] for dp in dps], axis=0)
                bid_m = np.mean([dp["bid_gen"] for dp in dps], axis=0)
                cnt = int(
                    np.sum((ask_m >= dp_r["ask_min"]) & (ask_m <= dp_r["ask_max"]))
                    + np.sum((bid_m >= dp_r["bid_min"]) & (bid_m <= dp_r["bid_max"]))
                )
                in_rng_str = f"{cnt}/20"
            p_lbl = "June test" if period == "test" else "April stress"
            ks_s = f"{np.mean(ks_v):.3f} ± {np.std(ks_v, ddof=1):.3f}" if len(ks_v) > 1 else f"{ks_v[0]:.3f}"
            w1_s = f"{np.mean(w1_v):.1f} ± {np.std(w1_v, ddof=1):.1f}" if len(w1_v) > 1 else f"{w1_v[0]:.1f}"
            rt_s = f"{np.mean(ratios):.3f} ± {np.std(ratios, ddof=1):.3f}" if len(ratios) > 1 else f"{ratios[0]:.3f}"
            lines.append(f"| {label} ({len(evals)}) | {p_lbl} | {ks_s} | {w1_s} | {rt_s} | {in_rng_str} |")
    lines.append("")

    # Summary table: VSTOXX link
    lines.append("## 3. VSTOXX Cross-Market Link (Spearman Correlation)")
    lines.append("")
    lines.append(
        "| Model (seeds) | Period | VSTOXX vs 64s RV (Real) | VSTOXX vs 64s RV (Gen) | "
        "VSTOXX vs Spread (Real) | VSTOXX vs Spread (Gen) | Same Sign |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for label, evals in groups:
        for period in _periods_present(evals, "vstoxx_relationship"):
            vxs = [e[period]["vstoxx_relationship"] for e in evals]
            if "spearman_vx_rv_real" not in vxs[0]:
                continue
            rv_r = vxs[0]["spearman_vx_rv_real"]
            sp_r = vxs[0]["spearman_vx_spread_real"]
            rv_g = [v["spearman_vx_rv_gen"] for v in vxs]
            sp_g = [v["spearman_vx_spread_gen"] for v in vxs]
            rv_gs = f"{np.mean(rv_g):+.3f} ± {np.std(rv_g, ddof=1):.3f}" if len(rv_g) > 1 else f"{rv_g[0]:+.3f}"
            sp_gs = f"{np.mean(sp_g):+.3f} ± {np.std(sp_g, ddof=1):.3f}" if len(sp_g) > 1 else f"{sp_g[0]:+.3f}"
            same = (np.sign(rv_r) == np.sign(np.mean(rv_g))) and (np.sign(sp_r) == np.sign(np.mean(sp_g)))
            p_lbl = "June test" if period == "test" else "April stress"
            lines.append(
                f"| {label} ({len(evals)}) | {p_lbl} | {rv_r:+.3f} | {rv_gs} | {sp_r:+.3f} | {sp_gs} | "
                f"{'yes' if same else 'no'} |"
            )
    lines.append("")
    return "\n".join(lines)


def update_figures_index(index_path: Path, section_title: str, entries: list[tuple[Path, str]]) -> None:
    """Insert or replace a named section inside `figures/INDEX.md`."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"## {section_title}"
    sec_lines = [header, ""]
    for png_path, desc in entries:
        try:
            rel = png_path.relative_to(index_path.parent)
        except ValueError:
            rel = png_path
        sec_lines.append(f"- `{rel.as_posix()}` — {desc}")
    section_block = "\n".join(sec_lines)

    if index_path.is_file():
        text = index_path.read_text()
        pattern = re.compile(rf"^{re.escape(header)}\n.*?(?=\n^## |\Z)", flags=re.MULTILINE | re.DOTALL)
        if pattern.search(text):
            new_text = pattern.sub(section_block, text).rstrip() + "\n"
        else:
            new_text = text.rstrip() + "\n\n" + section_block + "\n"
    else:
        new_text = "# Figures Index\n\n" + section_block + "\n"
    index_path.write_text(new_text)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate realism-check figures and Markdown sections from eval JSONs.")
    ap.add_argument("--json-dir", type=Path, default=cfg.REPO_ROOT / "reports" / "json")
    ap.add_argument("--json", type=Path, nargs="*", default=None, help="Specific eval JSON files to plot")
    ap.add_argument("--report-dir", type=Path, default=cfg.REPO_ROOT / "reports")
    ap.add_argument("--fig-dir", type=Path, default=cfg.REPO_ROOT / "figures" / "realism")
    ap.add_argument("--update-reports", action="store_true", help="Append/update Section 5 in matching reports/*_eval_best.md")
    ap.add_argument("--all-runs", action="store_true", help="Also generate individual 4-figure sets for every JSON")
    ap.add_argument("--no-real-range", action="store_true", help="Skip computing day-to-day envelopes from snapshot grids")
    args = ap.parse_args()

    json_paths = sorted(args.json) if args.json else sorted(args.json_dir.glob("*_eval_best.json"))
    if not json_paths:
        raise SystemExit(f"no *_eval_best.json files found in {args.json_dir}")

    loaded: list[tuple[Path, dict[str, Any]]] = [(p, json.loads(p.read_text())) for p in json_paths]
    print(f"[report_extras] loaded {len(loaded)} eval JSON(s)")

    # 1. Optionally update existing reports/*_eval_best.md with Section 5
    if args.update_reports:
        n_updated = 0
        for p, data in loaded:
            md_name = p.name.replace(".json", ".md")
            md_path = args.report_dir / md_name
            if md_path.is_file() and upsert_realism_section(md_path, data):
                n_updated += 1
        print(f"[report_extras] updated Section 5 in {n_updated} Markdown report(s)")

    # 2. Identify main-model Split A groups per step size (grouped across seeds)
    main_cfgs = {
        "2s": "sample6m_2s_markov_cn0p05_flowfix",
        "1s": "sample6m_1s_markov_cn0p05_flowfix",
        "0p5s": "sample6m_0p5s_markov_cn0p05_flowfix",
    }
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for res in ("2s", "1s", "0p5s"):
        matches = [
            d
            for _, d in loaded
            if d["meta"].get("split") == "A"
            and d["meta"].get("res") == res
            and d["meta"].get("config_name") == main_cfgs[res]
        ]
        if matches:
            matches.sort(key=lambda d: int(d["meta"].get("seed", 0)))
            groups.append((f"{main_cfgs[res]} ({res})", matches))

    # Fallback when user passes custom JSONs via --json that are not the main configs
    if not groups:
        groups.append(("selected", [d for _, d in loaded]))

    # Precompute real day-to-day ranges once per (split, res, period)
    real_ranges_by_key: dict[tuple[str, str, str], dict[str, Any] | None] = {}
    if not args.no_real_range:
        for _, evals in groups:
            sp_name = evals[0]["meta"]["split"]
            res = evals[0]["meta"]["res"]
            for period in _periods_present(evals, "stylized_facts"):
                key = (sp_name, res, period)
                if key not in real_ranges_by_key:
                    real_ranges_by_key[key] = compute_real_day_ranges(sp_name, res, period)

    index_entries: list[tuple[Path, str]] = []
    for label, evals in groups:
        meta = evals[0]["meta"]
        res = meta["res"]
        sp_name = meta["split"]
        seeds_tag = "_".join(f"s{e['meta'].get('seed', 0)}" for e in evals)
        prefix = f"main_{res}_{seeds_tag}"
        rr = {p: real_ranges_by_key.get((sp_name, res, p)) for p in ("test", "stress")}
        title_p = f"Main GAN ({res}, {len(evals)} seed{'s' if len(evals) > 1 else ''}) — "
        entries = generate_four_figures(evals, args.fig_dir, prefix=prefix, title_prefix=title_p, real_ranges=rr)
        index_entries.extend(entries)
        print(f"[report_extras] wrote 4 figures for {label} ({len(evals)} seed(s)) -> {args.fig_dir}")

    if args.all_runs:
        per_run_dir = args.fig_dir / "per_run"
        for p, data in loaded:
            run_prefix = p.stem.replace("_eval_best", "")
            meta = data["meta"]
            rr = {per: real_ranges_by_key.get((meta["split"], meta["res"], per)) for per in ("test", "stress")}
            generate_four_figures([data], per_run_dir, prefix=run_prefix, title_prefix=f"{_run_label(data)} — ", real_ranges=rr)
        print(f"[report_extras] wrote per-run figures for {len(loaded)} run(s) -> {per_run_dir}")

    # 3. Write multi-seed realism summary Markdown and update figures/INDEX.md
    summary_md = build_multiseed_realism_summary(groups, real_ranges_by_key)
    summary_path = args.report_dir / "realism_checks_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md)
    print(f"[report_extras] wrote {summary_path}")

    index_path = args.fig_dir.parent / "INDEX.md"
    update_figures_index(index_path, "Realism Checks (Signature, Book Shape, Intraday, VSTOXX)", index_entries)
    print(f"[report_extras] updated {index_path}")


if __name__ == "__main__":
    main()
