"""Tests for the market-facts functions (src/lobmm/analysis/market_facts.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from lobmm.analysis.market_facts import day_labels, price_moves, spread_and_depth
from lobmm.book.sample import day_start_us
from lobmm.config import DEFAULT_CONFIG, load_config

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds


def photos_from(bids, asks, since=None, start_k=0, size=10.0):
    """Photos at consecutive grid times; 5 levels of `size` on each side."""
    n = len(bids)
    data = {
        "t": DAY0 + (start_k + np.arange(n)) * STEP,
        "bid_px_0": np.asarray(bids, float),
        "ask_px_0": np.asarray(asks, float),
        "since_reset_s": np.asarray(since if since is not None else [1000.0] * n, float),
        "bid_depth_25": [25 * size] * n,
        "ask_depth_25": [25 * size] * n,
        "messages": [1] * n,
    }
    for i in range(5):
        data[f"bid_sz_{i}"] = [size] * n
        data[f"ask_sz_{i}"] = [size] * n
    return pd.DataFrame(data)


def test_spread_and_depth():
    p = photos_from([100.00, 100.00, 100.00, 100.00], [100.01, 100.01, 100.01, 100.02])
    p.loc[3, "bid_sz_4"] = np.nan  # a missing 5th level counts as nothing
    f = spread_and_depth(p, tick=0.01)
    assert f["photos"] == 4
    assert f["spread_1tick_pct"] == 75.0 and f["spread_2plus_pct"] == 25.0
    assert f["spread_mean_ticks"] == pytest.approx(1.25)
    assert f["spread_mean_bp"] == pytest.approx(
        np.mean([0.01 / 100.005] * 3 + [0.02 / 100.01]) * 1e4
    )
    assert f["tick_bp"] == pytest.approx(1.0, rel=1e-3)
    assert f["l1_coins_median"] == 10.0
    assert f["l1_usd_median"] == pytest.approx(1000.05, rel=1e-6)
    assert f["depth5_usd_median"] == pytest.approx(50 * 100.0, rel=1e-3)
    assert f["depth25_usd_median"] == pytest.approx(250 * 100.0, rel=1e-3)


def alternating_walk(seconds, start=100.0, tick=0.01):
    """Mid jumps +1 tick, -1 tick, +1, ... exactly at each whole second (10 photos per second)."""
    mids = []
    level = start
    for s in range(seconds):
        if s > 0:
            level += tick if s % 2 else -tick
        mids += [level] * 10
    mids = np.array(mids)
    return photos_from(mids - tick / 2, mids + tick / 2)


def test_price_moves_on_an_alternating_walk():
    f = price_moves(alternating_walk(40), tick=0.01, horizons_s=(1, 2))
    # every 1 s window holds exactly one jump of 1 tick, up or down
    assert f["move_1s_std_ticks"] == pytest.approx(1.0, abs=0.05)
    assert f["move_1s_zero_pct"] == 0.0
    # every 2 s window holds one up and one down jump: no move at all
    assert f["move_2s_zero_pct"] == 100.0 and f["move_2s_std_ticks"] == 0.0
    # back-to-back 1 s moves always reverse, and the variance ratio shows it
    assert f["move_1s_autocorr"] == pytest.approx(-1.0)
    assert f["variance_ratio_2s"] == pytest.approx(0.0)


def test_a_steady_trend_continues():
    mids = np.repeat(100.0 + 0.01 * np.arange(40), 10)  # +1 tick every second
    p = photos_from(mids - 0.005, mids + 0.005)
    f = price_moves(p, tick=0.01, horizons_s=(1, 5))
    assert f["move_1s_zero_pct"] == 0.0
    assert f["move_5s_std_ticks"] == pytest.approx(0.0, abs=1e-9)  # always exactly +5 ticks
    assert math.isnan(f["move_1s_autocorr"])  # no variation in moves: undefined


def test_windows_with_a_gap_or_a_reset_are_not_counted():
    p = alternating_walk(10)  # 100 photos
    full = price_moves(p, tick=0.01, horizons_s=(1,))["move_1s_windows"]
    assert full == 90
    # remove 5 photos (a gap): every window starting or ending there disappears
    gap = p.drop(index=range(50, 55))
    assert price_moves(gap, tick=0.01, horizons_s=(1,))["move_1s_windows"] == 80
    # a reset at photo 60: windows ending within 1 s after it (since_reset < 1) are dropped
    reset = p.copy()
    reset.loc[60:, "since_reset_s"] = (reset.index[60:] - 60) * 0.1
    assert price_moves(reset, tick=0.01, horizons_s=(1,))["move_1s_windows"] == 80


def test_day_labels():
    cfg = load_config(DEFAULT_CONFIG)
    assert day_labels("2025-11-01", cfg) == {"weekend": True, "flagged": False}
    assert day_labels("2026-01-01", cfg) == {"weekend": False, "flagged": True}
    assert day_labels("2026-07-01", cfg) == {"weekend": False, "flagged": False}
