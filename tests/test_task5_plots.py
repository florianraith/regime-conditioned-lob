"""Unit tests for Task 5 code additions (transforms, simulate, evaluate, configs, plot_results)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from lobgen.common.metrics import fit_train_quantile_bins
from lobgen.common.transforms import (
    GANTransform,
    TARGET_ASK_VOL,
    TARGET_BID_VOL,
    TARGET_COL_NAMES,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_VOL,
    count_projection_adjustments,
    project_target,
)
from lobgen.lobgan.baselines import PersistenceBaseline
from lobgen.lobgan.dataset import DayArrays
from lobgen.lobgan.evaluate import evaluate_period
from lobgen.lobgan.plot_results import (
    _compute_implicit_impact,
    _direction_metrics,
    _fit_power_law_slope,
    _scorecard_band,
    parse_baselines_from_markdown,
)
from lobgen.lobgan.simulate import run_rollouts, sample_rollout_starts


def _synth_day(day: date, n: int = 360, seed: int = 0) -> tuple[DayArrays, GANTransform]:
    rng = np.random.default_rng(seed)
    bid1 = 5000 + np.cumsum(rng.choice([-1, 0, 0, 1], size=n))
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
    raw_ctx[:, 0:2] = np.abs(raw_ctx[:, 0:2]) + 0.5
    raw_ctx[:, 4] = 0.0
    raw_ctx[:, 5] = 18.0 + rng.normal(scale=2.0, size=n)
    raw_ctx[:, 7] = 1.0

    tf = GANTransform.fit_arrays(
        raw_step[:, TARGET_DM],
        raw_step[:, TARGET_STATE := slice(1, 40)],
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


def test_count_projection_adjustments_matches_project_target():
    assert len(TARGET_COL_NAMES) == TARGET_DIM

    # Build 4 raw targets with specific deliberate violations
    raw = np.ones((4, TARGET_DIM), dtype=np.float64) * 2.0
    raw[:, TARGET_DM] = 0.0
    raw[:, TARGET_SPREAD] = 1.0
    raw[:, TARGET_FLOW] = 0.5

    # Row 0: valid (prev_mid=5000.5, dm=0.0, spread=1 -> 2*5000.5 + 1 = 10002 even)
    # Row 1: bad spread (<0.5) and negative ask_vol_2
    raw[1, TARGET_SPREAD] = 0.1
    raw[1, TARGET_ASK_VOL.start + 1] = -3.0
    # Row 2: L1 bid vol < 1 and negative n_trd flow
    raw[2, TARGET_BID_VOL.start] = 0.4
    raw[2, TARGET_FLOW.start + 1] = -0.2
    # Row 3: parity mismatch (prev_mid=5000.5, dm=0.5 -> new_mid=5001.0, spread=1 -> 2*5001+1 odd)
    raw[3, TARGET_DM] = 0.5

    prev_mid = np.full(4, 5000.5, dtype=np.float64)
    _, _, stats = project_target(raw, prev_mid=prev_mid)
    counts = count_projection_adjustments(raw, prev_mid=prev_mid)

    assert counts.shape == (TARGET_DIM,)
    assert counts[TARGET_DM] == 1
    assert counts[TARGET_SPREAD] == 1
    assert counts[TARGET_ASK_VOL.start + 1] == 1
    assert counts[TARGET_BID_VOL.start] == 1
    assert counts[TARGET_FLOW.start + 1] == 1
    # Book columns (0..39) sum to exact ProjectionStats.n_values_adjusted
    assert int(counts[:40].sum()) == stats.n_values_adjusted


def test_run_rollouts_ctx_trace_per_col_and_freeze_rv():
    day, tf = _synth_day(date(2025, 6, 10), n=260, seed=11)
    starts = sample_rollout_starts([day], n_starts=6, horizon_steps=16, res="2s", seed=0)

    def _noisy_step(state_norm, flow_norm, hist_norm, ctx_norm, rng):
        b = len(state_norm)
        out = np.ones((b, TARGET_DIM), dtype=np.float64) * 10.0
        out[:, TARGET_DM] = rng.choice([-1.0, 0.0, 1.0], size=b)
        out[:, TARGET_SPREAD] = 1.0
        out[:, 2:20] = 1.0
        out[:, TARGET_FLOW] = 0.0
        # Inject one systematic violation on ask_vol_10
        out[:, TARGET_ASK_VOL.stop - 1] = -1.0
        return out

    res_live = run_rollouts(
        starts,
        _noisy_step,
        tf,
        res="2s",
        n_paths=2,
        seed=7,
        return_ctx_trace=True,
        track_per_col_projection=True,
        freeze_rv=False,
    )
    assert res_live.raw_ctx_trace is not None
    assert res_live.raw_ctx_trace.shape == (6, 2, 16, 8)
    assert res_live.per_col_adjusted is not None
    assert res_live.per_col_adjusted.shape == (TARGET_DIM,)
    assert res_live.per_col_adjusted[TARGET_ASK_VOL.stop - 1] == 6 * 2 * 16

    res_frozen = run_rollouts(
        starts,
        _noisy_step,
        tf,
        res="2s",
        n_paths=2,
        seed=7,
        return_ctx_trace=True,
        freeze_rv=True,
    )
    assert res_frozen.raw_ctx_trace is not None
    # Frozen RV keeps rv_300 and rv_600 identical to start values at every step
    for h_i in range(16):
        np.testing.assert_allclose(res_frozen.raw_ctx_trace[:, 0, h_i, 0], starts.init_raw_ctx[:, 0])
        np.testing.assert_allclose(res_frozen.raw_ctx_trace[:, 0, h_i, 1], starts.init_raw_ctx[:, 1])
    # Live RV diverges from frozen RV once nonzero dm steps accumulate
    assert not np.allclose(res_live.raw_ctx_trace[:, :, -1, 0], res_frozen.raw_ctx_trace[:, :, -1, 0])


def test_evaluate_period_reports_extended_forecast_horizons():
    train_day, tf = _synth_day(date(2025, 1, 10), n=360, seed=2)
    test_day, _ = _synth_day(date(2025, 6, 10), n=360, seed=3)
    w = 32
    bins = fit_train_quantile_bins([train_day.raw_step], block_steps=w)
    train_med_depth = float(np.median(train_day.raw_step[:, TARGET_VOL].sum(axis=1)))
    mdl = PersistenceBaseline(tf)

    res, _, _ = evaluate_period(
        "test",
        [test_day],
        mdl.sample_step,
        tf,
        res="2s",
        train_bins=bins,
        train_days=[train_day],
        train_median_depth=train_med_depth,
        n_pairs=40,
        n_starts=8,
        n_paths=2,
        n_forecast_starts=8,
        n_forecast_paths=8,
        n_boot=5,
        long_horizons=(("64s", 64),),
        n_long_starts=6,
        n_long_paths=2,
        seed=42,
    )
    assert set(res["forecast"].keys()) == {"2s", "4s", "10s", "20s", "30s", "60s"}


def test_condition_noise_sweep_configs_valid():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    for fname, expected_cn in (
        ("sample6m_2s_markov_cn0p02_flowfix.yaml", 0.02),
        ("sample6m_2s_markov_cn0p1_flowfix.yaml", 0.1),
    ):
        data = yaml.safe_load((cfg_dir / fname).read_text())
        assert data["split"] == "A"
        assert data["res"] == "2s"
        assert data["cond_noise_std"] == pytest.approx(expected_cn)
        assert data["discrete_flow"] is True
        assert data["model"]["use_history"] is False


def test_plot_results_math_and_parser_helpers(tmp_path: Path):
    # Direction metrics: perfect forecast yields Brier = 0 and accuracy = 1
    real_mv = np.array([-2.0, 0.0, 1.5, -0.5, 0.0, 3.0])
    gen_mv = np.repeat(real_mv[:, None], 16, axis=1)
    dm = _direction_metrics(real_mv, gen_mv, np.array([1 / 3, 1 / 3, 1 / 3]))
    assert dm["accuracy"] == pytest.approx(1.0)
    assert dm["brier"] == pytest.approx(0.0)
    assert dm["flat_share"] == pytest.approx(2.0 / 6.0)

    # Power-law slope of exact Brownian motion Var(h) = 2 * h is 1.0
    hs = np.array([2.0, 4.0, 10.0, 60.0, 600.0])
    assert _fit_power_law_slope(hs, 2.0 * hs) == pytest.approx(1.0)

    # Scorecard band sanity
    assert _scorecard_band("price_ks", 0.025) == 2
    assert _scorecard_band("price_ks", 0.15) == 0
    assert _scorecard_band("std_ratio_1h", 1.10) == 2
    assert _scorecard_band("std_ratio_1h", 3.50) == 0

    # Implicit impact responds positively when dm aligns with signed_vol
    rng = np.random.default_rng(0)
    blks = np.zeros((200, 32, TARGET_DIM), dtype=np.float64)
    sv = rng.choice([-15.0, 15.0], size=(200, 32))
    blks[:, :, TARGET_FLOW.start + 2] = np.arcsinh(sv)
    blks[:, :, TARGET_DM] = 0.5 * np.sign(sv)
    imp = _compute_implicit_impact(blks, (0, 2, 5))
    assert "10-24" in imp
    assert imp["10-24"][0][0] == pytest.approx(0.5)

    # Markdown baseline parser extracts table rows cleanly
    md = tmp_path / "sample_eval_best.md"
    md.write_text(
        "## 1. Baselines vs LOB GAN\n\n"
        "| Model | Val Score | Val `dm` KS | Val `spread` KS | Test `dm` KS | Test `spread` KS | Test `dv_a1` KS | `P(dm=0)` Gen (Real) | `dv` Adj Corr | Rollout Proj % | Rollout Invalid % |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| k-NN (k=50) | 0.1201 | 0.0103 | 0.0081 | **0.0108** | 0.0048 | 0.1928 | 0.885 (0.877) | +0.252 (-0.301) | **0.00%** | **0.0%** |\n\n"
        "## 2. Baselines vs LOB GAN\n\n"
        "| Model | Price KS | Price W1 | Price KL | Price JS | Vol KS | Vol W1 | Vol KL | Vol JS | 64s Ret KS | `|r|` ACF MAE | CRPS 2s / 10s / 60s | Cov80 2s / 10s / 60s |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| k-NN (k=50) | **0.0247** | 0.0645 | 0.0115 | 0.0030 | 0.0815 | 12.30 | 0.1738 | 0.0314 | 0.0483 | 0.0229 | 0.096 / 0.342 / **0.691** | 0.915 / **0.890** / 0.910 |\n"
    )
    parsed = parse_baselines_from_markdown(md)
    assert parsed["k-NN (k=50)"]["val_score"] == pytest.approx(0.1201)
    assert parsed["k-NN (k=50)"]["price_ks"] == pytest.approx(0.0247)
    assert parsed["k-NN (k=50)"]["crps_60s"] == pytest.approx(0.691)
    assert parsed["k-NN (k=50)"]["cov80_10s"] == pytest.approx(0.890)
