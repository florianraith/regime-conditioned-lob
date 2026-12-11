import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest
import torch

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import sample_window_ns
from lobgen.common.transforms import (
    FLOW_DIM,
    STATE_ASK_GAPS,
    STATE_ASK_VOL,
    STATE_BID_GAPS,
    STATE_BID_VOL,
    STATE_DIM,
    STATE_SPREAD,
    STATE_VOL,
    TARGET_ASK_GAPS,
    TARGET_ASK_VOL,
    TARGET_BID_GAPS,
    TARGET_BID_VOL,
    TARGET_DIM,
    TARGET_DM,
    TARGET_FLOW,
    TARGET_SPREAD,
    TARGET_STATE,
    TARGET_VOL,
    GANTransform,
    dequantise_flow,
    dequantise_target,
    discretise_flow,
    extract_book_state,
    extract_step_vectors,
    project_target,
    rebuild_book_prices,
)
from lobgen.lobgan.dataset import GANPairDataset

DAY = date(2025, 1, 15)
STRESS_DAY = date(2025, 4, 7)
_SNAP_AVAILABLE = cfg.snapshot_path("fesx", "2s", DAY).is_file()


def _synthetic_target(n: int = 32, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Valid discrete (prev_mid, target) pairs obeying exact LOB tick parity."""
    rng = np.random.default_rng(seed)
    prev_bid1 = rng.integers(5000, 5200, size=n)
    prev_spread = rng.choice([1, 2], size=n)
    prev_mid = prev_bid1 + 0.5 * prev_spread

    next_bid1 = prev_bid1 + rng.integers(-2, 3, size=n)
    next_spread = rng.choice([1, 2, 3], size=n)
    next_mid = next_bid1 + 0.5 * next_spread
    dm = next_mid - prev_mid

    ask_gaps = rng.integers(1, 3, size=(n, 9)).astype(np.float64)
    bid_gaps = rng.integers(1, 3, size=(n, 9)).astype(np.float64)
    ask_vol = rng.integers(1, 500, size=(n, 10)).astype(np.float64)
    bid_vol = rng.integers(1, 500, size=(n, 10)).astype(np.float64)
    flow = np.column_stack([
        np.log1p(rng.integers(0, 50, size=n)),
        np.log1p(rng.integers(0, 10, size=n)),
        np.arcsinh(rng.integers(-50, 50, size=n)),
        np.arcsinh(rng.integers(-100, 100, size=n)),
        np.arcsinh(rng.integers(-200, 200, size=n)),
    ])
    target = np.concatenate(
        [dm[:, None], next_spread[:, None], ask_gaps, bid_gaps, ask_vol, bid_vol, flow],
        axis=1,
    )
    return prev_mid, target


def test_projection_leaves_valid_targets_unchanged():
    prev_mid, target = _synthetic_target(256, seed=1)
    proj, prices, stats = project_target(target, prev_mid=prev_mid)
    np.testing.assert_array_equal(proj, target)
    assert stats.projection_rate == 0.0
    assert stats.invalid_book_rate == 0.0
    assert stats.n_parity_adjusted == 0
    assert prices is not None
    ask_px, bid_px = prices
    assert (ask_px[:, 0] > bid_px[:, 0]).all()
    assert (np.diff(ask_px, axis=1) > 0).all()
    assert (np.diff(bid_px, axis=1) < 0).all()


def test_dequantise_then_project_recovers_originals_synthetic():
    prev_mid, target = _synthetic_target(2000, seed=2)
    rng = np.random.default_rng(42)
    deq = dequantise_target(target, rng)

    # Check noise bounds match the spec
    dm_diff = deq[:, TARGET_DM] - target[:, TARGET_DM]
    gap_diff = deq[:, 1:20] - target[:, 1:20]
    vol_diff = deq[:, TARGET_VOL] - target[:, TARGET_VOL]
    assert np.all((dm_diff >= -0.25) & (dm_diff <= 0.25))
    assert np.all((gap_diff >= -0.5) & (gap_diff <= 0.5))
    assert np.all((vol_diff >= 0.0) & (vol_diff < 1.0))
    np.testing.assert_array_equal(deq[:, TARGET_FLOW], target[:, TARGET_FLOW])

    proj_no_mid, _, stats0 = project_target(deq)
    np.testing.assert_array_equal(proj_no_mid, target)
    assert stats0.projection_rate == 0.0
    assert stats0.invalid_book_rate == 0.0

    proj_with_mid, prices, stats1 = project_target(deq, prev_mid=prev_mid)
    np.testing.assert_array_equal(proj_with_mid, target)
    assert stats1.projection_rate == 0.0
    assert stats1.invalid_book_rate == 0.0
    assert stats1.n_parity_adjusted == 0
    assert prices is not None


def test_projection_repairs_invalid_books_and_parity():
    prev_mid = np.array([5000.5, 5000.5, 5001.0])
    bad = np.zeros((3, TARGET_DIM), dtype=np.float64)
    # Row 0: negative spread, zero gaps, negative volumes, negative log1p counts
    bad[0, TARGET_DM] = 0.24  # rounds to 0.0
    bad[0, TARGET_SPREAD] = -1.2  # clamps to 1
    bad[0, TARGET_ASK_GAPS] = 0.0  # clamps to 1
    bad[0, TARGET_BID_GAPS] = -3.0  # clamps to 1
    bad[0, TARGET_ASK_VOL] = -5.0  # level 1 -> 1, deeper -> 0
    bad[0, TARGET_BID_VOL] = 0.4  # floor 0 -> level 1 clamped to 1, deeper -> 0
    bad[0, TARGET_FLOW.start : TARGET_FLOW.start + 2] = -0.5
    # Row 1: parity mismatch: prev_mid=5000.5, dm=+0.35 -> rounds to +0.5 (new_mid=5001.0 even) with odd spread=1
    bad[1, TARGET_DM] = 0.35
    bad[1, TARGET_SPREAD] = 1.0
    bad[1, TARGET_ASK_GAPS] = 1.0
    bad[1, TARGET_BID_GAPS] = 1.0
    bad[1, TARGET_VOL] = 10.0
    # Row 2: symmetric parity mismatch upward: prev_mid=5001.0, dm=+0.65 -> rounds to +0.5 with even spread=2
    bad[2, TARGET_DM] = 0.65
    bad[2, TARGET_SPREAD] = 2.0
    bad[2, TARGET_ASK_GAPS] = 1.0
    bad[2, TARGET_BID_GAPS] = 1.0
    bad[2, TARGET_VOL] = 10.0

    proj, prices, stats = project_target(bad, prev_mid=prev_mid)
    assert prices is not None
    ask_px, bid_px = prices
    assert (ask_px[:, 0] > bid_px[:, 0]).all()
    assert (np.diff(ask_px, axis=1) >= 1).all()
    assert (np.diff(bid_px, axis=1) <= -1).all()
    assert (proj[:, TARGET_SPREAD] >= 1).all()
    assert (proj[:, TARGET_ASK_GAPS] >= 1).all()
    assert (proj[:, TARGET_BID_GAPS] >= 1).all()
    assert proj[0, TARGET_ASK_VOL][0] == 1.0
    assert proj[0, TARGET_BID_VOL][0] == 1.0
    assert (proj[0, TARGET_ASK_VOL][1:] == 0.0).all()
    assert (proj[0, TARGET_BID_VOL][1:] == 0.0).all()
    assert (proj[:, TARGET_FLOW.start : TARGET_FLOW.start + 2] >= 0.0).all()

    # Exact consistency between rebuilt prices, spread, and dm after parity repair
    rebuilt_mid = 0.5 * (ask_px[:, 0] + bid_px[:, 0])
    np.testing.assert_allclose(rebuilt_mid - prev_mid, proj[:, TARGET_DM])
    np.testing.assert_array_equal(ask_px[:, 0] - bid_px[:, 0], proj[:, TARGET_SPREAD].astype(np.int64))
    assert stats.n_parity_adjusted == 2
    assert stats.n_invalid_books == 1
    assert stats.projection_rate > 0.0


def test_transform_cap_sqrt_zscore_and_negative_sqrt_inverse():
    rng = np.random.default_rng(7)
    n = 1000
    _, target = _synthetic_target(n, seed=7)
    # Constant gaps get the dequantisation noise std; constant context col gets the std floor
    target[:, 2:20] = 1.0
    ctx = rng.normal(size=(n, 8))
    ctx[:, 4] = 0.0  # constant dst

    tf = GANTransform.fit_arrays(
        target[:, TARGET_DM],
        target[:, TARGET_STATE],
        target[:, TARGET_FLOW],
        ctx,
        res="2s",
        split="test",
    )
    np.testing.assert_allclose(tf.gap_std[1:], np.sqrt(1.0 / 12.0))
    assert tf.ctx_std[4] == 1.0

    # Normalised training features have mean ~0, std ~1 (for non-constant columns)
    z_t = tf.transform_target(target, dequantise=False, dtype=np.float64)
    z_c = tf.transform_context(ctx, dtype=np.float64)
    assert np.isfinite(z_t).all() and np.isfinite(z_c).all()
    np.testing.assert_allclose(z_t[:, TARGET_DM].mean(), 0.0, atol=1e-10)
    np.testing.assert_allclose(z_t[:, TARGET_DM].std(), 1.0, atol=1e-10)
    np.testing.assert_allclose(z_t[:, TARGET_VOL].mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(z_t[:, TARGET_VOL].std(axis=0), 1.0, atol=1e-10)
    np.testing.assert_allclose(z_t[:, TARGET_FLOW].mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(z_t[:, TARGET_FLOW].std(axis=0), 1.0, atol=1e-10)

    # Round-trip exact for volumes <= vol_cap
    rec = tf.inverse_target(z_t)
    uncapped = target[:, TARGET_VOL] <= tf.vol_cap
    np.testing.assert_allclose(rec[:, TARGET_DM], target[:, TARGET_DM], atol=1e-10)
    np.testing.assert_allclose(rec[:, 1:20], target[:, 1:20], atol=1e-10)
    np.testing.assert_allclose(rec[:, TARGET_VOL][uncapped], target[:, TARGET_VOL][uncapped], atol=1e-8)
    np.testing.assert_allclose(rec[:, TARGET_FLOW], target[:, TARGET_FLOW], atol=1e-10)

    # Dequantised round-trip in float64 recovers exact originals for all uncapped volumes
    z_deq = tf.transform_target(target, dequantise=True, rng=np.random.default_rng(99), dtype=np.float64)
    proj, _, _ = project_target(tf.inverse_target(z_deq))
    np.testing.assert_array_equal(proj[:, TARGET_DM], target[:, TARGET_DM])
    np.testing.assert_array_equal(proj[:, 1:20], target[:, 1:20])
    np.testing.assert_array_equal(proj[:, TARGET_VOL][uncapped], target[:, TARGET_VOL][uncapped])

    # Negative predicted sqrt-volume stays negative after inverse (does not fold to positive!)
    z_neg = np.zeros((1, STATE_DIM), dtype=np.float64)
    z_neg[0, STATE_VOL] = -100.0
    inv_neg = tf.inverse_state(z_neg)
    assert np.all(inv_neg[0, STATE_VOL] < 0.0)


def test_transform_json_roundtrip(tmp_path):
    _, target = _synthetic_target(200, seed=3)
    ctx = np.random.default_rng(3).normal(size=(200, 8))
    tf = GANTransform.fit_arrays(
        target[:, TARGET_DM], target[:, TARGET_STATE], target[:, TARGET_FLOW], ctx,
        res="2s", split="A", train_days=("2025-01-02", "2025-01-03"),
    )
    path = tf.save(tmp_path / "tf.json")
    loaded = GANTransform.load(path)
    assert loaded.res == tf.res
    assert loaded.split == tf.split
    assert loaded.train_days == tf.train_days
    assert loaded.n_train_steps == tf.n_train_steps
    assert loaded.dm_mean == tf.dm_mean
    assert loaded.dm_std == tf.dm_std
    np.testing.assert_array_equal(loaded.vol_cap, tf.vol_cap)
    np.testing.assert_array_equal(loaded.vol_mean, tf.vol_mean)
    np.testing.assert_array_equal(loaded.ctx_std, tf.ctx_std)


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
def test_state_translation_invariance_and_price_rebuild_real_day():
    fesx = pd.read_parquet(cfg.snapshot_path("fesx", "2s", DAY))
    mid, dm, state, flow = extract_step_vectors(fesx)
    assert state.shape == (len(fesx), STATE_DIM)
    assert flow.shape == (len(fesx), FLOW_DIM)

    # Book state S has no absolute price: shifting all prices by +1000 ticks leaves S bit-identical.
    shifted = fesx.copy()
    for k in range(1, cfg.LEVELS + 1):
        shifted[f"ask_price_{k}"] += 1000
        shifted[f"bid_price_{k}"] += 1000
    np.testing.assert_array_equal(extract_book_state(shifted), state)

    # Rebuilding 10-level prices from (mid, S) recovers raw columns bit-for-bit.
    ask_px, bid_px = rebuild_book_prices(mid, state)
    for k in range(cfg.LEVELS):
        np.testing.assert_array_equal(ask_px[:, k], fesx[f"ask_price_{k + 1}"].to_numpy())
        np.testing.assert_array_equal(bid_px[:, k], fesx[f"bid_price_{k + 1}"].to_numpy())


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
@pytest.mark.parametrize("day", [DAY, STRESS_DAY])
def test_real_targets_projection_and_dequantise_roundtrip(day):
    fesx = pd.read_parquet(cfg.snapshot_path("fesx", "2s", day))
    mid, dm, state, flow = extract_step_vectors(fesx)
    s0, s1 = sample_window_ns(day)
    t_ns = fesx["t_ns"].to_numpy()
    idx = np.flatnonzero((t_ns > s0) & (t_ns <= s1))

    prev_mid = mid[idx - 1]
    target = np.concatenate([dm[idx, None], state[idx], flow[idx]], axis=1)

    # 1. Projection leaves real targets completely unchanged
    proj, prices, stats = project_target(target, prev_mid=prev_mid)
    np.testing.assert_array_equal(proj, target)
    assert stats.projection_rate == 0.0
    assert stats.invalid_book_rate == 0.0
    assert stats.n_parity_adjusted == 0
    assert prices is not None
    ask_px, bid_px = prices
    np.testing.assert_array_equal(ask_px[:, 0], fesx["ask_price_1"].to_numpy()[idx])
    np.testing.assert_array_equal(bid_px[:, 0], fesx["bid_price_1"].to_numpy()[idx])

    # 2. Dequantise -> project recovers exact originals on all 13,500 real steps
    deq = dequantise_target(target, np.random.default_rng(123))
    proj_deq, prices_deq, stats_deq = project_target(deq, prev_mid=prev_mid)
    np.testing.assert_array_equal(proj_deq, target)
    assert stats_deq.projection_rate == 0.0
    assert stats_deq.invalid_book_rate == 0.0
    assert prices_deq is not None
    np.testing.assert_array_equal(prices_deq[0], ask_px)
    np.testing.assert_array_equal(prices_deq[1], bid_px)


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
def test_fit_split_train_only_and_pair_dataset():
    days = cfg.available_days()
    split_a = cfg.split_a_days(days)

    # Fit on a small train subset for fast unit test, plus check fit_split("B0") handles winter-only dst
    tf_b0 = GANTransform.fit_split("B0", "2s", universe=days)
    assert len(tf_b0.train_days) == 37
    assert tf_b0.n_train_steps == 37 * 13_500
    assert set(tf_b0.train_days).isdisjoint({d.isoformat() for d in cfg.split_b_days(0, days)["test"]})
    assert tf_b0.ctx_std[4] == 1.0  # dst is 0 across Jan-Feb -> std floored to 1.0
    assert np.isfinite(tf_b0.vol_cap).all() and (tf_b0.vol_cap >= 1.0).all()

    # Pair dataset over two train days
    two_days = split_a["train"][:2]
    ds = GANPairDataset(two_days, "2s", tf_b0, dequantise=True, seed=0)
    assert len(ds) == 2 * (13_500 - 32)  # 13,468 pairs per day at 2 s

    item0_a = ds[0]
    item0_b = ds[0]
    assert item0_a["state"].shape == (STATE_DIM,)
    assert item0_a["flow"].shape == (FLOW_DIM,)
    assert item0_a["history"].shape == (32, TARGET_DIM)
    assert item0_a["context"].shape == (8,)
    assert item0_a["target"].shape == (TARGET_DIM,)

    # Conditions are NEVER dequantised (identical across draws); target IS dequantised (varies across draws)
    assert torch.equal(item0_a["state"], item0_b["state"])
    assert torch.equal(item0_a["flow"], item0_b["flow"])
    assert torch.equal(item0_a["history"], item0_b["history"])
    assert torch.equal(item0_a["context"], item0_b["context"])
    assert not torch.equal(item0_a["target"], item0_b["target"])

    # Last step of history matches current [dm_t, state_t, flow_t]
    assert torch.equal(item0_a["history"][-1, TARGET_STATE], item0_a["state"])
    assert torch.equal(item0_a["history"][-1, TARGET_FLOW], item0_a["flow"])

    # Check day boundary: last pair of day 0 and first pair of day 1 come strictly from their own days
    pairs_per_day = 13_500 - 32
    ds_eval = GANPairDataset(two_days, "2s", tf_b0, dequantise=False)
    last_day0 = ds_eval[pairs_per_day - 1]
    first_day1 = ds_eval[pairs_per_day]
    np.testing.assert_array_equal(last_day0["target"].numpy(), ds_eval.day_arrays[0].norm_step[-1])
    np.testing.assert_array_equal(first_day1["history"][0].numpy(), ds_eval.day_arrays[1].norm_step[0])


def _integer_flows(n: int, seed: int) -> np.ndarray:
    """Real-like flows in stored form: 60% steps without trades, n_trd <= n_upd, signed_vol = 0 without trades."""
    rng = np.random.default_rng(seed)
    n_trd = np.where(rng.random(n) < 0.6, 0, rng.integers(1, 20, n))
    n_upd = n_trd + rng.integers(0, 200, n)
    signed = np.where(n_trd == 0, 0, rng.integers(-50, 51, n))
    ofi = rng.integers(-300, 301, (n, 2))
    raw = np.column_stack([n_upd, n_trd, signed, ofi]).astype(np.float64)
    return np.column_stack([np.log1p(raw[:, :2]), np.arcsinh(raw[:, 2:])]).astype(np.float32)


def test_flow_dequantise_discretise_roundtrip():
    flow = _integer_flows(5000, seed=1)
    deq = dequantise_flow(flow, np.random.default_rng(2))
    assert not np.allclose(deq, flow)  # noise is applied
    np.testing.assert_allclose(discretise_flow(deq), flow, atol=1e-5)  # float32 input, exact integers back


def test_discretise_flow_enforces_integer_and_consistency():
    rng = np.random.default_rng(3)
    gen = rng.normal(0.0, 3.0, size=(5000, FLOW_DIM))  # arbitrary continuous generator output
    out = discretise_flow(gen)
    n_upd, n_trd = np.expm1(out[:, 0]), np.expm1(out[:, 1])
    signed = np.sinh(out[:, 2:])
    for x in (n_upd, n_trd, signed):
        np.testing.assert_allclose(x, np.rint(x), atol=1e-9)
    assert (n_upd >= 0).all() and (n_trd >= 0).all() and (n_trd <= n_upd).all()
    assert (signed[n_trd == 0, 0] == 0).all()
    assert (n_trd == 0).mean() > 0.1  # zeros now appear as a point mass


def test_transform_target_dequantises_flow_only_with_flag():
    n = 2000
    _, target = _synthetic_target(n, seed=4)
    target[:, TARGET_FLOW] = _integer_flows(n, seed=5)
    ctx = np.random.default_rng(6).normal(size=(n, 8))
    tf = GANTransform.fit_arrays(
        target[:, TARGET_DM], target[:, TARGET_STATE], target[:, TARGET_FLOW], ctx, res="2s", split="test"
    )
    off = tf.transform_target(target, dequantise=True, rng=np.random.default_rng(7), dtype=np.float64)
    np.testing.assert_allclose(off[:, TARGET_FLOW], tf.transform_flow(target[:, TARGET_FLOW], dtype=np.float64))

    tf_on = dataclasses.replace(tf, discrete_flow=True)
    on = tf_on.transform_target(target, dequantise=True, rng=np.random.default_rng(7), dtype=np.float64)
    assert not np.allclose(on[:, TARGET_FLOW], off[:, TARGET_FLOW])
    rec = discretise_flow(tf_on.inverse_target(on)[:, TARGET_FLOW])
    np.testing.assert_allclose(rec, target[:, TARGET_FLOW], atol=1e-5)

    # Old transform.json files without the field load as the pre-fix version
    d = tf_on.to_dict()
    assert GANTransform.from_dict(d).discrete_flow is True
    d.pop("discrete_flow")
    assert GANTransform.from_dict(d).discrete_flow is False
