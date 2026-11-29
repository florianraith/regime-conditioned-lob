from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from lobgen.common import config_sample6m as cfg
from lobgen.common.clean import sample_window_ns, utc_ns
from lobgen.common.context import (
    CONTEXT_DIM,
    build_day_context,
    lagged_change,
    mid_change,
    realized_vol,
    time_of_day_features,
)

WINTER_DAY = date(2025, 1, 15)
EXPIRY_DAY = date(2025, 1, 22)
SUMMER_DAY = date(2025, 3, 31)


def test_realized_vol_causal_and_exact():
    dm = np.array([0.0, 1.0, -2.0, 0.0, 0.0, 0.0, 3.0])
    rv = realized_vol(dm, window_steps=3)
    expected = np.array([
        0.0,
        1.0,
        np.sqrt(5.0),
        np.sqrt(5.0),
        2.0,
        0.0,
        3.0,
    ])
    np.testing.assert_allclose(rv, expected, atol=1e-12)
    assert np.isfinite(rv).all()


def test_time_of_day_unit_circle():
    d = date(2025, 1, 15)
    t = np.array([utc_ns(d, time(0, 0)), utc_ns(d, time(6, 0)), utc_ns(d, time(12, 0)), utc_ns(d, time(18, 0))])
    s, c = time_of_day_features(t)
    np.testing.assert_allclose(s * s + c * c, 1.0, atol=1e-12)
    np.testing.assert_allclose(s, [0.0, 1.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(c, [1.0, 0.0, -1.0, 0.0], atol=1e-12)


def test_lagged_change_causal():
    x = np.array([10.0, 12.0, 15.0, 14.0, 20.0])
    np.testing.assert_allclose(lagged_change(x, 2), [0.0, 2.0, 5.0, 2.0, 5.0])


def test_mid_change():
    np.testing.assert_allclose(mid_change(np.array([100.5, 100.5, 101.0, 100.0])), [0.0, 0.0, 0.5, -1.0])


_SNAP_AVAILABLE = cfg.snapshot_path("fesx", "2s", WINTER_DAY).is_file()


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
def test_context_zero_lookahead_real_day():
    fesx = pd.read_parquet(cfg.snapshot_path("fesx", "2s", WINTER_DAY))
    vx = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", "2s", WINTER_DAY))
    base = build_day_context(fesx, vx, WINTER_DAY, "2s")
    assert base.shape == (len(fesx), CONTEXT_DIM)
    assert np.isfinite(base).all()

    # Corrupt every future step strictly after pivot t0; context at <= t0 must stay bit-identical.
    t0 = 4000
    fesx_mut = fesx.copy()
    vx_mut = vx.copy()
    fesx_mut.loc[t0 + 1 :, "ask_price_1"] += 500
    fesx_mut.loc[t0 + 1 :, "bid_price_1"] += 500
    vx_mut.loc[t0 + 1 :, "vx_mid"] += 99.0
    vx_mut.loc[t0 + 1 :, "vx_valid"] = 0

    mut = build_day_context(fesx_mut, vx_mut, WINTER_DAY, "2s")
    np.testing.assert_array_equal(mut[: t0 + 1], base[: t0 + 1])
    assert not np.array_equal(mut[t0 + 1 :], base[t0 + 1 :])


@pytest.mark.skipif(not _SNAP_AVAILABLE, reason="snapshots not generated")
def test_context_dst_and_vstoxx_expiry():
    for day, expected_dst in ((WINTER_DAY, 0.0), (SUMMER_DAY, 1.0)):
        fesx = pd.read_parquet(cfg.snapshot_path("fesx", "2s", day))
        vx = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", "2s", day))
        ctx = build_day_context(fesx, vx, day, "2s")
        assert np.all(ctx[:, 4] == expected_dst)

    # On VSTOXX expiry day (winter: 12:00 CET = 11:00 UTC), vx_valid is 1 before and 0 after cutoff.
    fesx = pd.read_parquet(cfg.snapshot_path("fesx", "2s", EXPIRY_DAY))
    vx = pd.read_parquet(cfg.snapshot_path("vstoxx_ctx", "2s", EXPIRY_DAY))
    ctx = build_day_context(fesx, vx, EXPIRY_DAY, "2s")
    s0, s1 = sample_window_ns(EXPIRY_DAY)
    in_s = (fesx["t_ns"] > s0) & (fesx["t_ns"] <= s1)
    assert np.isfinite(ctx[in_s]).all()
    assert (ctx[in_s, 7] == 1.0).any()
    assert (ctx[in_s, 7] == 0.0).any()
