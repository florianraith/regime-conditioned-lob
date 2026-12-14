"""Tests for extra realism checks reporting (`report_extras.py`) and block classifier test (`discriminator_test.py`)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from lobgen.common.metrics import fit_train_quantile_bins
from lobgen.common.transforms import GANTransform, TARGET_DM, TARGET_FLOW, TARGET_SPREAD, TARGET_STATE, TARGET_VOL
from lobgen.lobgan.baselines import PersistenceBaseline
from lobgen.lobgan.dataset import DayArrays
from lobgen.lobgan.discriminator_test import (
    build_discriminator_markdown,
    extract_block_features,
    plot_group_i_figures,
    run_block_classifier,
)
from lobgen.lobgan.evaluate import build_comparison_markdown, evaluate_period
from lobgen.lobgan.report_extras import (
    build_multiseed_realism_summary,
    build_realism_markdown,
    generate_four_figures,
    upsert_realism_section,
)


def _synth_day(day: date, n: int = 360, seed: int = 0) -> tuple[DayArrays, GANTransform]:
    rng = np.random.default_rng(seed)
    bid1 = 5000 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], size=n))
    spread = rng.choice([1, 1, 1, 2], size=n)
    mid = bid1 + 0.5 * spread
    dm = np.zeros(n, dtype=np.float64)
    dm[1:] = np.diff(mid)

    s = np.concatenate(
        [
            spread[:, None],
            np.ones((n, 18), dtype=np.float64),
            rng.integers(5, 150, size=(n, 20)).astype(np.float64),
        ],
        axis=1,
    )
    f = np.column_stack(
        [
            np.log1p(rng.integers(0, 20, size=n)),
            np.log1p(rng.integers(0, 6, size=n)),
            np.arcsinh(rng.integers(-30, 30, size=n)),
            np.arcsinh(rng.integers(-60, 60, size=n)),
            np.arcsinh(rng.integers(-120, 120, size=n)),
        ]
    )
    raw_step = np.concatenate([dm[:, None], s, f], axis=1)
    raw_ctx = rng.normal(size=(n, 8))
    raw_ctx[:, 0:2] = np.abs(raw_ctx[:, 0:2])
    raw_ctx[:, 4] = 0.0
    raw_ctx[:, 5] = 18.0 + rng.normal(scale=2.0, size=n)
    raw_ctx[:, 7] = 1.0

    tf = GANTransform.fit_arrays(
        raw_step[:, TARGET_DM],
        raw_step[:, TARGET_STATE],
        raw_step[:, TARGET_FLOW],
        raw_ctx,
        res="2s",
        split="A",
    )
    t0 = (day - date(1970, 1, 1)).days * 86_400 * 10**9 + 7 * 3600 * 10**9 + 1800 * 10**9
    arr = DayArrays(
        day=day,
        t_ns=t0 + np.arange(n, dtype=np.int64) * 2 * 10**9,
        mid=mid,
        raw_step=raw_step,
        norm_step=tf.transform_target(raw_step, dequantise=False, dtype=np.float32),
        norm_ctx=tf.transform_context(raw_ctx, dtype=np.float32),
        raw_ctx=raw_ctx,
        pre_dm=np.zeros(300, dtype=np.float64),
    )
    return arr, tf


def _make_fake_eval(seed: int = 42) -> dict:
    train_day, tf = _synth_day(date(2025, 1, 10), n=360, seed=seed)
    test_day, _ = _synth_day(date(2025, 6, 10), n=360, seed=seed + 1)
    bins = fit_train_quantile_bins([train_day.raw_step], block_steps=32)
    train_med = float(np.median(train_day.raw_step[:, TARGET_VOL].sum(axis=1)))
    mdl = PersistenceBaseline(tf)
    period_res, _, _ = evaluate_period(
        "test",
        [test_day],
        mdl.sample_step,
        tf,
        res="2s",
        train_bins=bins,
        train_days=[train_day],
        train_median_depth=train_med,
        n_pairs=40,
        n_starts=12,
        n_paths=2,
        n_forecast_starts=8,
        n_forecast_paths=6,
        n_boot=5,
        long_horizons=(("64s", 64), ("5min", 300)),
        n_long_starts=8,
        n_long_paths=2,
        seed=seed,
    )
    return {
        "meta": {
            "run_dir": f"/tmp/sample6m_2s_markov_cn0p05_flowfix_splitA_s{seed}",
            "config_name": "sample6m_2s_markov_cn0p05_flowfix",
            "checkpoint": "best.pt",
            "step": 20000,
            "split": "A",
            "res": "2s",
            "seed": seed,
            "parameter_counts": {"history_gru": 0, "generator": 100, "critic": 100, "total": 200},
        },
        "val_checkpoint": {
            "score": 0.12,
            "one_step_ks": {"dm": 0.01, "spread": 0.01},
        },
        "val_book_validity": {
            "one_step_projection_rate": 0.01,
            "one_step_invalid_rate": 0.02,
            "rollout_projection_rate": 0.01,
            "rollout_invalid_rate": 0.02,
        },
        "test": period_res,
        "stress": period_res,
        "cost": {"ms_per_64s_block": 0.25, "est_s_per_full_session_batched": 0.10},
    }


def test_realism_markdown_figures_and_upsert(tmp_path: Path):
    ev1 = _make_fake_eval(seed=42)
    ev2 = _make_fake_eval(seed=43)

    md_sec = build_realism_markdown(ev1)
    assert "## 5. Extra Realism Checks" in md_sec
    assert "### 5.1 Signature Plot" in md_sec
    assert "### 5.2 Average Book Shape" in md_sec
    assert "### 5.3 Intraday Seasonality" in md_sec
    assert "### 5.4 VSTOXX Cross-Market Link" in md_sec

    # build_comparison_markdown includes Section 5 automatically
    full_md = build_comparison_markdown(ev1, baselines=None)
    assert "## 5. Extra Realism Checks" in full_md

    # upsert is idempotent (does not duplicate Section 5 when run twice)
    rep = tmp_path / "run_eval_best.md"
    rep.write_text("# Header\n\n## 1. Table\n\nok\n")
    assert upsert_realism_section(rep, ev1)
    first = rep.read_text()
    assert upsert_realism_section(rep, ev1)
    second = rep.read_text()
    assert first == second
    assert second.count("## 5. Extra Realism Checks") == 1

    # Multi-seed figures produce both PNG and PDF
    entries = generate_four_figures([ev1, ev2], tmp_path / "figs", prefix="main_2s", title_prefix="Test — ")
    assert len(entries) == 4
    for png_path, _ in entries:
        assert png_path.is_file()
        assert png_path.with_suffix(".pdf").is_file()

    # Multi-seed summary table renders cleanly
    summary = build_multiseed_realism_summary([("main_2s", [ev1, ev2])], {})
    assert "## 1. Signature Plot Ratios" in summary
    assert "## 2. Average Book Shape" in summary
    assert "## 3. VSTOXX Cross-Market Link" in summary


def test_extract_block_features_shape_and_values():
    rng = np.random.default_rng(7)
    n, w = 24, 32
    blocks = np.zeros((n, w, 45), dtype=np.float64)
    blocks[:, :, TARGET_DM] = rng.choice([-1.0, 0.0, 0.0, 1.0], size=(n, w))
    blocks[:, :, TARGET_SPREAD] = rng.choice([1.0, 1.0, 2.0], size=(n, w))
    blocks[:, :, TARGET_VOL] = rng.integers(10, 200, size=(n, w, 20)).astype(np.float64)
    blocks[:, :, 40:45] = rng.normal(size=(n, w, 5))

    feats, names = extract_block_features(blocks)
    # 5 (dm) + 3 (spread) + 40 (vol mean/std) + 18 (neighbour dv corr) + 10 (flow mean/std) = 76
    assert feats.shape == (n, 76)
    assert len(names) == 76
    assert np.isfinite(feats).all()

    # Zero-variance blocks must not produce NaNs
    const_blocks = np.ones((4, w, 45), dtype=np.float64)
    const_blocks[:, :, TARGET_DM] = 0.0
    c_feats, _ = extract_block_features(const_blocks)
    assert np.isfinite(c_feats).all()
    assert c_feats[0, names.index("dm_zero_share")] == pytest.approx(1.0)
    assert c_feats[0, names.index("spread_one_tick_share")] == pytest.approx(1.0)
    assert c_feats[0, names.index("dm_acf1")] == pytest.approx(0.0)


def test_block_classifier_separable_vs_identical_and_plots(tmp_path: Path):
    rng = np.random.default_rng(123)
    n_days = 5
    per_day = 24
    n = n_days * per_day
    day_idx = np.repeat(np.arange(n_days), per_day)

    def _make_blocks(dm_scale: float, vol_shift: float, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        b = np.zeros((n, 32, 45), dtype=np.float64)
        b[:, :, TARGET_DM] = r.normal(0.0, dm_scale, size=(n, 32))
        b[:, :, TARGET_SPREAD] = 1.0 + (r.random((n, 32)) > 0.85).astype(np.float64)
        b[:, :, TARGET_VOL] = np.maximum(1.0, 100.0 + vol_shift + r.normal(0.0, 10.0, size=(n, 32, 20)))
        b[:, :, 40:45] = r.normal(size=(n, 32, 5))
        return b

    real_b = _make_blocks(dm_scale=0.5, vol_shift=0.0, seed=1)
    same_b = _make_blocks(dm_scale=0.5, vol_shift=0.0, seed=2)
    diff_b = _make_blocks(dm_scale=2.0, vol_shift=80.0, seed=3)

    rf, fnames = extract_block_features(real_b)
    sf, _ = extract_block_features(same_b)
    df, _ = extract_block_features(diff_b)

    res_same = run_block_classifier(rf, sf, day_idx, fnames, n_splits=5, n_repeats=2, seed=0)
    res_diff = run_block_classifier(rf, df, day_idx, fnames, n_splits=5, n_repeats=2, seed=0)

    # Identical distributions should sit near chance (~0.5 AUC); shifted distributions near 1.0
    assert 0.35 <= res_same["auc_mean"] <= 0.65
    assert res_diff["auc_mean"] > 0.95
    assert res_diff["accuracy_mean"] > 0.90
    assert len(res_diff["fold_aucs"]) == 5

    # Verify Markdown report & Group I plotting pipeline end-to-end
    res_same["seed"] = 42
    res_same["run_name"] = "synth_gan_s42"
    payload = {
        "config": {"n_starts": n, "n_splits": 5},
        "resolutions": {
            "2s": {
                "horizon_steps": 32,
                "periods": {
                    "test": {
                        "n_days": n_days,
                        "days": [f"2025-06-0{i + 1}" for i in range(n_days)],
                        "knn": res_diff,
                        "gan_runs": [res_same],
                    }
                },
            }
        },
    }
    md = build_discriminator_markdown(payload)
    assert "## 1. Summary" in md
    assert "## 2. Top 5 Giveaway Features" in md

    plot_cache = {
        "2s": {
            "test": {
                "feature_names": fnames,
                "real_feats": rf,
                "gan_feats_seed0": sf,
                "gan_oof_seed0": (res_same["_oof_prob"], res_same["_y"]),
                "knn_oof": (res_diff["_oof_prob"], res_diff["_y"]),
            }
        }
    }
    entries = plot_group_i_figures(payload, plot_cache, tmp_path / "i_task2", primary_res="2s")
    assert len(entries) == 5
    for png_path, _ in entries:
        assert png_path.is_file()
        assert png_path.with_suffix(".pdf").is_file()
