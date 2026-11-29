from datetime import date

import numpy as np
import pytest

from lobgen.common import config_sample6m as cfg
from lobgen.common.metrics import (
    all_distances,
    compute_block_regimes,
    compute_checkpoint_score,
    conditional_pit_ks,
    crps_empirical,
    evaluate_64s_blocks,
    evaluate_one_step,
    evaluate_probabilistic_forecast,
    fit_train_quantile_bins,
    interval_coverage,
)
from lobgen.common.transforms import GANTransform, TARGET_DIM, TARGET_DM, TARGET_FLOW, TARGET_STATE
from lobgen.lobgan.baselines import (
    GaussianVAR1Baseline,
    KNNAnalogBaseline,
    PersistenceBaseline,
    sample_fixed_pairs,
)
from lobgen.lobgan.dataset import DayArrays, load_day_arrays
from lobgen.lobgan.simulate import run_rollouts, sample_rollout_starts

DAY = date(2025, 1, 15)
_SNAP_AVAILABLE = cfg.snapshot_path("fesx", "2s", DAY).is_file()


def _make_synthetic_day(n: int = 400, seed: int = 0) -> tuple[DayArrays, GANTransform]:
    rng = np.random.default_rng(seed)
    bid1 = 5000 + np.cumsum(rng.choice([-1, 0, 0, 0, 1], size=n))
    spread = rng.choice([1, 1, 1, 2], size=n)
    mid = bid1 + 0.5 * spread
    dm = np.zeros(n, dtype=np.float64)
    dm[1:] = np.diff(mid)

    ask_gaps = np.ones((n, 9), dtype=np.float64)
    bid_gaps = np.ones((n, 9), dtype=np.float64)
    ask_vol = rng.integers(5, 200, size=(n, 10)).astype(np.float64)
    bid_vol = rng.integers(5, 200, size=(n, 10)).astype(np.float64)
    flow = np.column_stack([
        np.log1p(rng.integers(0, 30, size=n)),
        np.log1p(rng.integers(0, 8, size=n)),
        np.arcsinh(rng.integers(-40, 40, size=n)),
        np.arcsinh(rng.integers(-80, 80, size=n)),
        np.arcsinh(rng.integers(-150, 150, size=n)),
    ])
    raw_step = np.concatenate([dm[:, None], spread[:, None], ask_gaps, bid_gaps, ask_vol, bid_vol, flow], axis=1)
    raw_ctx = rng.normal(size=(n, 8))
    raw_ctx[:, 0:2] = np.abs(raw_ctx[:, 0:2])
    raw_ctx[:, 4] = 0.0
    raw_ctx[:, 7] = 1.0

    tf = GANTransform.fit_arrays(
        raw_step[:, TARGET_DM],
        raw_step[:, TARGET_STATE],
        raw_step[:, TARGET_FLOW],
        raw_ctx,
        res="2s",
        split="synth",
    )
    t0_ns = (date(2025, 1, 15) - date(1970, 1, 1)).days * 86_400 * 10**9 + 7 * 3600 * 10**9 + 1800 * 10**9
    t_ns = t0_ns + np.arange(n, dtype=np.int64) * 2 * 10**9
    arr = DayArrays(
        day=DAY,
        t_ns=t_ns,
        mid=mid,
        raw_step=raw_step,
        norm_step=tf.transform_target(raw_step, dequantise=False, dtype=np.float32),
        norm_ctx=tf.transform_context(raw_ctx, dtype=np.float32),
        raw_ctx=raw_ctx,
        pre_dm=np.zeros(300, dtype=np.float64),
    )
    return arr, tf


def test_crps_matches_naive_quadratic_formula():
    rng = np.random.default_rng(7)
    y = rng.normal(size=25)
    x = rng.normal(loc=0.2, scale=1.3, size=(25, 40))

    fast = crps_empirical(y, x)
    # Exact O(M^2) reference
    naive_vals = []
    for i in range(len(y)):
        t1 = np.mean(np.abs(x[i] - y[i]))
        t2 = 0.5 * np.mean(np.abs(x[i, :, None] - x[i, None, :]))
        naive_vals.append(t1 - t2)
    naive = float(np.mean(naive_vals))
    assert fast == pytest.approx(naive, abs=1e-12)


def test_distances_and_pit_and_coverage():
    rng = np.random.default_rng(1)
    a = rng.normal(size=1000)
    b = rng.normal(loc=2.0, size=1000)

    d_same = all_distances(a, a)
    assert d_same["ks"] == 0.0
    assert d_same["w1"] == 0.0
    assert d_same["kl"] == pytest.approx(0.0, abs=1e-12)
    assert d_same["js"] == pytest.approx(0.0, abs=1e-12)

    d_shift = all_distances(a, b)
    assert d_shift["ks"] > 0.5
    assert d_shift["w1"] == pytest.approx(2.0, abs=0.15)
    assert d_shift["kl"] > 0.0 and d_shift["js"] > 0.0

    # Perfect calibration yields ~80% coverage and low PIT KS
    draws = rng.normal(size=(500, 200))
    y = rng.normal(size=500)
    cov = interval_coverage(y, draws, level=0.80)
    assert 0.74 <= cov <= 0.86
    pit = conditional_pit_ks(y, draws, seed=0)
    assert pit["pit_ks_uniform"] < 0.08


def test_compute_block_regimes_exact_formulas():
    # Single block of 4 steps with known values
    blk = np.zeros((1, 4, TARGET_DIM), dtype=np.float64)
    blk[0, :, TARGET_DM] = [0.5, -0.5, 1.0, 0.0]  # sum=1.0, mean=0.25, var=0.3125
    blk[0, :, 20:30] = 3.0  # ask_vol sum = 30
    blk[0, :, 30:40] = 1.0  # bid_vol sum = 10

    reg = compute_block_regimes(blk)
    assert reg["trend"][0] == pytest.approx(1.0)
    assert reg["volatility"][0] == pytest.approx(np.std([0.5, -0.5, 1.0, 0.0], ddof=0))
    assert reg["rv"][0] == pytest.approx(np.sqrt(0.25 + 0.25 + 1.0))
    np.testing.assert_allclose(reg["liquidity"][0], 40.0)
    # Ask minus bid (DiffLOB sign): (30 - 10) / 40 = +0.5
    np.testing.assert_allclose(reg["imbalance"][0], 0.5)


def test_evaluate_probabilistic_forecast_4d_indexing():
    # Zero dm everywhere on generated paths -> CRPS equals mean |real cumulative dm|
    n_ctx, m_paths, tau = 10, 12, 32
    real_blocks = np.zeros((n_ctx, tau, TARGET_DIM), dtype=np.float64)
    real_blocks[:, :, TARGET_DM] = 0.5  # cumulative at step k is 0.5 * k
    real_blocks[:, :, 20:40] = 500.0  # large volumes must NEVER leak into CRPS!

    gen_blocks = np.zeros((n_ctx, m_paths, tau, TARGET_DIM), dtype=np.float64)
    gen_blocks[:, :, :, 20:40] = 999.0  # large volumes must NEVER leak into CRPS!

    fc = evaluate_probabilistic_forecast(real_blocks, gen_blocks, step_s=2.0, horizons_s=(2, 10, 60))
    assert fc["2s"]["crps"] == pytest.approx(0.5, abs=1e-12)
    assert fc["10s"]["crps"] == pytest.approx(2.5, abs=1e-12)
    assert fc["60s"]["crps"] == pytest.approx(15.0, abs=1e-12)


def test_baselines_and_checkpoint_score_synthetic():
    arr, tf = _make_synthetic_day(n=450, seed=11)
    w = 32
    bins = fit_train_quantile_bins([arr.raw_step], block_steps=w)
    pairs = sample_fixed_pairs([arr], n_pairs=120, history_steps=w, seed=0)
    starts = sample_rollout_starts([arr], n_starts=20, horizon_steps=w, res="2s", seed=1)

    models = {
        "persistence": PersistenceBaseline(tf),
        "var1": GaussianVAR1Baseline.fit([arr], tf),
        "knn": KNNAnalogBaseline.fit([arr], k=10, max_bank_size=500, seed=2),
    }
    for name, mdl in models.items():
        rng = np.random.default_rng(5)
        gen = mdl.sample_step(
            pairs["state_norm"], pairs["flow_norm"], pairs["hist_norm"], pairs["ctx_norm"], rng
        )
        assert gen.shape == (120, TARGET_DIM)
        assert np.isfinite(gen).all(), f"{name} produced non-finite values"

        roll = run_rollouts(starts, mdl.sample_step, tf, res="2s", n_paths=3, seed=7)
        assert roll.paths.shape == (20, 3, w, TARGET_DIM)
        assert np.isfinite(roll.paths).all()

        ckpt = compute_checkpoint_score(
            pairs["prev_raw_state"], pairs["real_next_raw"], gen, starts.real_future, roll.paths
        )
        assert np.isfinite(ckpt.total) and ckpt.total >= 0.0

        m1 = evaluate_one_step(pairs["prev_raw_state"], pairs["real_next_raw"], gen, train_bins=bins)
        m64 = evaluate_64s_blocks(starts.real_future, roll.paths, train_bins=bins)
        fc = evaluate_probabilistic_forecast(starts.real_future, roll.paths, step_s=2.0)
        assert "price_realism" in m64["realism_table"]
        assert "marginals" in m1
        assert set(fc) == {"2s", "10s", "60s"}


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
def test_rollout_context_recomputation_matches_real_day():
    """Feeding exact real next steps into `run_rollouts` reproduces rv_300, rv_600 and sin/cos tod exactly."""
    tf = GANTransform.fit_days([DAY], res="2s", split="unit")
    arr = load_day_arrays(DAY, "2s", tf)
    starts = sample_rollout_starts([arr], n_starts=5, horizon_steps=16, res="2s", seed=0, include_exog_future_ctx=True)

    step_counter = {"k": 0}
    observed_ctx_norm = []

    def oracle_step(state_norm, flow_norm, hist_norm, ctx_norm, rng):
        k = step_counter["k"]
        observed_ctx_norm.append(ctx_norm.copy())
        step_counter["k"] += 1
        return starts.real_future[:, k, :].copy()

    res = run_rollouts(starts, oracle_step, tf, res="2s", n_paths=1, seed=0, hold_vstoxx=False)
    assert res.projection_stats.projection_rate == 0.0
    assert res.projection_stats.invalid_book_rate == 0.0
    np.testing.assert_array_equal(res.paths[:, 0], starts.real_future)

    # Check every recomputed step's rv_300, rv_600, sin_tod, cos_tod matches the true context
    for k in range(1, 16):
        got_raw_ctx = tf.inverse_context(observed_ctx_norm[k])
        expected_raw_ctx = starts.exog_raw_ctx[:, k - 1, :]
        np.testing.assert_allclose(got_raw_ctx[:, :4], expected_raw_ctx[:, :4], rtol=1e-4, atol=1e-4)
