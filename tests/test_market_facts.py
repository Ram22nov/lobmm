"""Tests for the market-facts functions (src/lobmm/analysis/market_facts.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from lobmm.analysis.market_facts import (
    DelayHistogram,
    best_price_lifetime,
    by_hour,
    day_labels,
    funding_events,
    pool_rates,
    price_moves,
    reset_starts,
    since_reset_profile,
    spread_and_depth,
    trade_stats,
)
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


# ---------------------------------------------------------------- part 2

HOUR = 3_600_000_000


def trades_df(rows):
    """rows: (time offset in us from DAY0, side, price, amount)"""
    return pd.DataFrame(
        {
            "local_timestamp": [DAY0 + r[0] for r in rows],
            "timestamp": [DAY0 + r[0] - 2_000 for r in rows],
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "amount": [r[3] for r in rows],
        }
    )


def two_level_photos(n, start_k=0, bid=100.00, ask=100.01, bid_sz=10.0, ask_sz=5.0):
    p = photos_from([bid] * n, [ask] * n, start_k=start_k)
    p["bid_sz_0"], p["ask_sz_0"] = bid_sz, ask_sz
    return p


def test_trade_stats():
    photos = two_level_photos(3)
    trades = trades_df(
        [
            (-10, "sell", 100.00, 3.0),  # before the first photo: counted, but not matched
            (50_000, "buy", 100.01, 2.0),  # normal buy at the ask, smaller than the ask (5)
            (150_000, "sell", 100.00, 12.0),  # bigger than the best bid (10)
            (250_000, "buy", 100.00, 1.0),  # a buy BELOW the best ask: off-quote
        ]
    )
    f = trade_stats(trades, photos)
    assert f["trades"] == 4 and f["volume_coins"] == 18.0
    assert f["trade_coins_median"] == 2.5
    assert f["buy_count_pct"] == 50.0
    assert f["buy_volume_pct"] == pytest.approx(100 * 3 / 18)
    assert f["bigger_than_best_pct"] == pytest.approx(100 / 3)
    assert f["off_quote_pct"] == pytest.approx(100 / 3)


def test_by_hour_sums_and_pooled_rates():
    hour0 = two_level_photos(100)  # 1-tick spread
    hour1 = two_level_photos(100, start_k=36_000, ask=100.02)  # 2-tick spread, hour 1
    photos = pd.concat([hour0, hour1], ignore_index=True)
    trades = trades_df(
        [(1_000, "buy", 100.01, 1.0), (2_000, "sell", 100.0, 2.0), (HOUR + 5, "buy", 100.02, 4.0)]
    )
    h = by_hour(photos, trades, tick=0.01)
    assert len(h) == 24
    assert h.loc[0, "photos"] == 100 and h.loc[1, "photos"] == 100 and h.loc[2, "photos"] == 0
    assert h.loc[0, "messages"] == 100
    assert h.loc[0, "trades"] == 2 and h.loc[1, "trades"] == 1
    assert h.loc[1, "volume_usd"] == pytest.approx(400.08)
    assert h.loc[0, "moves"] == 90  # 1 s windows inside the first block of 100 photos
    rates = pool_rates(h.loc[[0, 1]])
    assert rates.loc[0, "spread_1tick_pct"] == 100.0 and rates.loc[1, "spread_1tick_pct"] == 0.0
    assert rates.loc[0, "move_1s_rms_bp"] == 0.0  # the mid never moved


def test_since_reset_profile_counts_only_reconnects_below_60_s():
    n = 1500  # 150 s: the day's first block at photo 0, a reconnect at photo 1000
    k = np.arange(n)
    since = np.where(k < 1000, k / 10, (k - 1000) / 10)
    photos = photos_from([100.0] * n, [100.01] * n, since=since)
    photos["bid_sz_0"], photos["ask_sz_0"] = 10.0, 5.0
    photos.loc[1000:1009, "ask_px_0"] = 100.02  # 2-tick spread just after the reconnect
    trades = trades_df(
        [
            (1005 * STEP + 1, "buy", 100.00, 1.0),  # 0.5 s after the reconnect, off-quote
            (700 * STEP + 1, "buy", 100.01, 1.0),  # ordinary time, fine
        ]
    )
    prof = since_reset_profile(photos, trades, tick=0.01)
    assert list(prof.index) == ["0-1 s", "1-5 s", "5-10 s", "10-30 s", "30-60 s", "60 s+"]
    # photos 0-599 (first 60 s after the day's first block) are not counted at all
    assert prof["photos"].tolist() == [10, 40, 50, 200, 200, 400]
    assert prof.loc["0-1 s", "one_tick"] == 0 and prof.loc["1-5 s", "one_tick"] == 40
    assert prof.loc["0-1 s", "moves"] == 10
    assert prof.loc["0-1 s", "trades"] == 1 and prof.loc["0-1 s", "off_quote"] == 1
    assert prof.loc["60 s+", "trades"] == 1 and prof.loc["60 s+", "off_quote"] == 0
    rates = pool_rates(prof)
    assert rates.loc["0-1 s", "off_quote_pct"] == 100.0


def test_reset_starts_and_gaps_across_batches():
    snap = np.array([True, True, False, False, True, True, False])
    ts = np.array([10, 10, 20, 30, 40, 40, 50]) * 1_000_000
    t, gap = reset_starts(snap, ts, prev_snapshot=False, prev_ts=None)
    assert t.tolist() == [10_000_000, 40_000_000]
    assert np.isnan(gap[0]) and gap[1] == 10.0  # 30 s -> 40 s: a 10 s silent gap
    # a batch that continues a snapshot block does not start a new reset
    t2, _ = reset_starts(np.array([True, False]), np.array([41, 42]), True, 40)
    assert len(t2) == 0


def test_delay_histogram():
    h = DelayHistogram()
    h.add(np.array([1_000, 2_000, 3_000, -500]))  # 1, 2, 3 ms and one negative
    s = h.summary("book")
    assert s["book_delay_p50_ms"] == pytest.approx(2.0, abs=0.11)
    assert s["book_delay_max_ms"] == 3.0
    assert s["book_delay_negative_pct"] == 25.0


@pytest.mark.parametrize("unit", [1, 1_000])  # funding_timestamp in us, or in ms
def test_funding_events(unit):
    f1, f2, f3 = DAY0 + 8 * HOUR, DAY0 + 16 * HOUR, DAY0 + 24 * HOUR
    rows = [
        (DAY0 + 1 * HOUR, f1, 0.0001),
        (DAY0 + 7 * HOUR, f1, 0.0002),  # the last rate shown before 08:00: paid at 08:00
        (DAY0 + 9 * HOUR, f2, 0.0003),
        (DAY0 + 15 * HOUR, f2, -0.0001),
        (DAY0 + 17 * HOUR, f3, 0.00005),
    ]
    ticker = pd.DataFrame(
        {
            "local_timestamp": [r[0] for r in rows],
            "funding_timestamp": [r[1] // unit for r in rows],
            "funding_rate": [r[2] for r in rows],
            "index_price": [100.0] * 5,
            "mark_price": [100.01] * 5,
        }
    )
    events, summary = funding_events(ticker, "2026-07-01")
    assert events["rate_bp"].tolist() == pytest.approx([2.0, -1.0, 0.5])
    assert summary["funding_events"] == 3
    assert summary["funding_abs_mean_bp"] == pytest.approx(3.5 / 3)
    assert summary["basis_mean_bp"] == pytest.approx(1.0, rel=1e-6)


def test_best_price_lifetime():
    bids = [1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    p = photos_from(bids, [3.0] * 10)
    f = best_price_lifetime(p)
    assert f["bid_life_median_s"] == pytest.approx(0.3)  # runs of 3, 2, 5 photos
    assert f["bid_life_mean_s"] == pytest.approx(1 / 3)
    assert f["bid_changes_per_min"] == pytest.approx(120.0)  # 2 changes in 1 s
    assert f["ask_life_median_s"] == pytest.approx(1.0)
