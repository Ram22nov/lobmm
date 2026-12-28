"""Tests for the book features (src/lobmm/features/book.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.book.sample import day_start_us
from lobmm.features.book import book_features, imbalance
from lobmm.research.targets import make_targets

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds
SEC = 1_000_000
TICK = 0.01
COLUMNS = [
    "t",
    "spread_ticks",
    "imb_1",
    "imb_5",
    "imb_25",
    "micro_ticks",
    "ret_1s",
    "ret_5s",
    "ret_30s",
    "mid_changes_30s",
    "l1_size_5min",
    "ofi_1s",
    "ofi_5s",
    "ofi_30s",
]


def at(clock: str) -> int:
    """Microseconds of a clock time on DAY0, e.g. at("10:00:30.0")."""
    h, m, s = clock.split(":")
    return DAY0 + (int(h) * 3600 + int(m) * 60) * SEC + round(float(s) * SEC)


def frame(t, bid, ask, bid_sz, ask_sz, since, ofi=None):
    """Photos with every column `lobmm sample` writes; levels 1-4 hold 10 coins one tick apart."""
    n = len(t)
    data = {"t": np.asarray(t, dtype=np.int64)}
    for i in range(5):
        data[f"bid_px_{i}"] = np.asarray(bid, float) - i * TICK
        data[f"ask_px_{i}"] = np.asarray(ask, float) + i * TICK
        data[f"bid_sz_{i}"] = np.asarray(bid_sz, float) if i == 0 else np.full(n, 10.0)
        data[f"ask_sz_{i}"] = np.asarray(ask_sz, float) if i == 0 else np.full(n, 10.0)
    data["bid_depth_25"] = data["bid_sz_0"] + 240.0
    data["ask_depth_25"] = data["ask_sz_0"] + 240.0
    data["since_reset_s"] = np.asarray(since, dtype=np.float32)
    data["ofi"] = np.zeros(n) if ofi is None else np.asarray(ofi, dtype=np.float64)
    return pd.DataFrame(data)


def one_photo(bid=100.00, ask=100.01, bid_sz=10.0, ask_sz=10.0, **columns):
    """A single photo at 10:00:00.0, long after a reset; `columns` overrides any column."""
    p = frame([at("10:00:00.0")], [bid], [ask], [bid_sz], [ask_sz], [1000.0])
    for name, value in columns.items():
        p[name] = value
    return p


def timeline(start, end, resets, gaps=(), changes=None, l1_size=None, ofi=None):
    """Photos every 100 ms in [start, end), built the way `lobmm sample` builds them.

    resets:  times when snapshot blocks start (the first one is the start of the day's book).
    gaps:    (from, to) pairs with no photos in [from, to), like the quiet spell before a
             reconnect.
    changes: None -> the mid goes up half a tick at every photo; otherwise a list of times at
             which the mid goes up one tick (the photo at that time shows the new mid).
    l1_size: function of the time -> best-level size on each side (default 10).
    ofi:     function of the time -> the photo's ofi, the flow of its last 100 ms (default 0).
    """
    g = np.arange(start, end, STEP, dtype=np.int64)
    keep = g >= resets[0]
    for a, b in gaps:
        keep &= ~((g >= a) & (g < b))
    g = g[keep]
    resets = np.asarray(resets, dtype=np.int64)
    last_reset = resets[np.searchsorted(resets, g, side="right") - 1]
    k = (g - DAY0) // STEP
    if changes is None:
        bid = 100.0 + TICK * (k // 2)
        ask = bid + TICK + TICK * (k % 2)  # spread alternates 1 and 2 ticks
    else:
        level = np.searchsorted(np.sort(changes), g, side="right")
        bid = 100.0 + TICK * level
        ask = bid + TICK
    size = np.full(len(g), 10.0) if l1_size is None else np.array([l1_size(x) for x in g], float)
    flow = None if ofi is None else np.array([ofi(x) for x in g], float)
    return frame(g, bid, ask, size, size, (g - last_reset) / 1e6, flow)


def row_at(table, clock):
    rows = table[table["t"] == at(clock)]
    assert len(rows) == 1, f"no photo at {clock}"
    return rows.iloc[0]


def test_imbalance():
    assert imbalance([900], [100])[0] == pytest.approx(0.8)
    assert imbalance([100], [900])[0] == pytest.approx(-0.8)
    assert imbalance([5], [5])[0] == 0.0
    assert np.isnan(imbalance([0], [0])[0])
    assert np.isnan(imbalance([np.nan], [5])[0])


def test_case_e_spread_imbalance_microprice():
    # bid 77.41 x 900, ask 77.42 x 100
    f = book_features(one_photo(77.41, 77.42, 900.0, 100.0), TICK).iloc[0]
    assert (77.42 - 77.41) / TICK != 1.0  # raw float noise
    assert f["spread_ticks"] == 1.0
    assert f["imb_1"] == pytest.approx(0.8)
    microprice = (77.41 * 100 + 77.42 * 900) / 1000  # 77.419
    assert f["micro_ticks"] == pytest.approx((microprice - 77.415) / TICK)  # 0.4
    assert f["micro_ticks"] == pytest.approx(0.5 * f["imb_1"])  # at a 1-tick spread


def test_wide_spread():
    f = book_features(one_photo(100.00, 100.02, 300.0, 100.0), TICK).iloc[0]
    assert f["spread_ticks"] == 2.0
    microprice = (100.00 * 100 + 100.02 * 300) / 400  # 100.015
    assert f["micro_ticks"] == pytest.approx((microprice - 100.01) / TICK)  # 0.5


def test_case_f_imb_5_counts_a_missing_level_as_zero():
    p = one_photo(77.41, 77.42, 900.0, 100.0)
    bid_sizes = [900, 300, 200, 100, np.nan]  # only 4 bid levels
    ask_sizes = [100, 400, 500, 600, 400]
    for i in range(5):
        p[f"bid_sz_{i}"] = float(bid_sizes[i])
        p[f"ask_sz_{i}"] = float(ask_sizes[i])
    p["bid_px_4"] = np.nan
    f = book_features(p, TICK).iloc[0]
    assert f["imb_5"] == pytest.approx((1500 - 2000) / 3500)  # -0.14: more selling deeper
    assert f["imb_1"] == pytest.approx(0.8)  # while the top says buying


def test_imb_25_uses_the_depth_columns():
    p = one_photo(bid_depth_25=3000.0, ask_depth_25=1000.0)
    assert book_features(p, TICK).iloc[0]["imb_25"] == pytest.approx(0.5)


def test_output_shape_and_order():
    p = timeline(at("10:00:00.0"), at("10:02:00.0"), [at("09:00:00.0")])
    f = book_features(p, TICK)
    assert list(f.columns) == COLUMNS
    assert len(f) == len(p)
    assert (f["t"].to_numpy() == p["t"].to_numpy()).all()


def test_past_moves_look_back():
    # the mid goes up half a tick per photo: 5 ticks a second
    p = timeline(at("10:00:00.0"), at("10:02:00.0"), [at("09:00:00.0")])
    row = row_at(book_features(p, TICK), "10:01:00.0")
    assert (row["ret_1s"], row["ret_5s"], row["ret_30s"]) == (5.0, 25.0, 150.0)


def test_case_g_20_s_after_a_reset():
    p = timeline(at("10:00:00.0"), at("10:01:00.0"), [at("10:00:00.0")])
    row = row_at(book_features(p, TICK), "10:00:20.0")
    assert (row["ret_1s"], row["ret_5s"]) == (5.0, 25.0)
    assert np.isnan(row["ret_30s"]) and np.isnan(row["mid_changes_30s"])


def test_reconnect_inside_the_past_window():
    # The mirror image of review case (c): the photo 5 s back exists, but a reconnect is between
    p = timeline(
        at("09:59:00.0"),
        at("10:00:40.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        gaps=[(at("09:59:59.5"), at("10:00:00.0"))],
    )
    assert row_at(p, "09:59:58.0")["bid_px_0"] > 0  # the photo 5 s before 10:00:03 is there
    row = row_at(book_features(p, TICK), "10:00:03.0")
    assert row["ret_1s"] == 5.0  # 10:00:02 -> 10:00:03, both after the reconnect
    assert np.isnan(row["ret_5s"]) and np.isnan(row["ret_30s"])


def test_exactly_30_s_after_a_reset():
    # since = 30.0 exactly: the 30 s window starts at the reset photo itself, so it is allowed
    p = timeline(
        at("09:59:00.0"),
        at("10:01:00.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        gaps=[(at("09:59:58.5"), at("10:00:00.0"))],
        changes=[at("10:00:00.0"), at("10:00:10.0")],
    )
    f = book_features(p, TICK)
    row = row_at(f, "10:00:30.0")
    assert row["ret_30s"] == 1.0  # the change at 10:00:10
    assert row["mid_changes_30s"] == 1  # the jump across the gap is not a change in the window
    assert np.isnan(row_at(f, "10:00:29.9")["mid_changes_30s"])


def test_case_h_mid_changes_window_is_g_minus_30_s_to_g():
    changes = [at(c) for c in ("10:00:00.0", "10:00:00.1", "10:00:05.0", "10:00:30.0")]
    p = timeline(at("09:59:00.0"), at("10:01:00.0"), [at("09:00:00.0")], changes=changes)
    f = book_features(p, TICK)
    assert row_at(f, "10:00:29.9")["mid_changes_30s"] == 3  # 00.0, 00.1, 05.0
    assert row_at(f, "10:00:30.0")["mid_changes_30s"] == 3  # 00.1, 05.0, 30.0 (00.0 just left)
    assert row_at(f, "10:00:30.1")["mid_changes_30s"] == 2  # 05.0, 30.0
    assert row_at(f, "10:00:35.0")["mid_changes_30s"] == 1  # 30.0 (05.0 just left)


def test_l1_size_skips_empty_slots():
    # 10 photos of size 100, a quiet second, a reconnect, 10 photos of size 300
    p = timeline(
        at("10:00:00.0"),
        at("10:00:03.0"),
        [at("10:00:00.0"), at("10:00:02.0")],
        gaps=[(at("10:00:01.0"), at("10:00:02.0"))],
        l1_size=lambda g: 100.0 if g < at("10:00:02.0") else 300.0,
    )
    row = row_at(book_features(p, TICK), "10:00:02.9")
    assert row["l1_size_5min"] == pytest.approx(200.0)  # (10 x 100 + 10 x 300) / 20, not / 30


def test_l1_size_window_is_the_last_5_minutes():
    p = timeline(
        at("09:59:00.0"),
        at("10:05:01.0"),
        [at("09:00:00.0")],
        l1_size=lambda g: 1000.0 if g <= at("10:00:00.0") else 100.0,
    )
    f = book_features(p, TICK)
    assert row_at(f, "10:04:59.9")["l1_size_5min"] == pytest.approx((1000 + 2999 * 100) / 3000)
    assert row_at(f, "10:05:00.0")["l1_size_5min"] == pytest.approx(100.0)  # 10:00:00.0 left


def test_ofi_window_is_g_minus_w_to_g_in_typical_queues():
    flow = {at("10:00:00.0"): 4.0, at("10:00:01.0"): 6.0}
    p = timeline(
        at("09:55:00.0"),
        at("10:00:10.0"),
        [at("09:00:00.0")],
        l1_size=lambda g: 20.0,
        ofi=lambda g: flow.get(g, 0.0),
    )
    f = book_features(p, TICK)
    assert row_at(f, "10:00:00.9")["ofi_1s"] == pytest.approx(4.0 / 20)
    assert row_at(f, "10:00:01.0")["ofi_1s"] == pytest.approx(6.0 / 20)  # 10:00:00.0 just left
    assert row_at(f, "10:00:04.9")["ofi_5s"] == pytest.approx(10.0 / 20)
    assert row_at(f, "10:00:05.0")["ofi_5s"] == pytest.approx(6.0 / 20)
    assert row_at(f, "10:00:05.0")["ofi_30s"] == pytest.approx(10.0 / 20)


def test_ofi_needs_no_reset_in_the_window():
    p = timeline(
        at("09:59:00.0"),
        at("10:00:40.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        gaps=[(at("09:59:59.5"), at("10:00:00.0"))],
        ofi=lambda g: 1.0,
    )
    f = book_features(p, TICK)
    row = row_at(f, "10:00:03.0")
    assert row["ofi_1s"] == pytest.approx(10 * 1.0 / 10)  # 10 photos of 1, size 10
    assert np.isnan(row["ofi_5s"]) and np.isnan(row["ofi_30s"])  # the reconnect is inside
    assert row_at(f, "10:00:30.0")["ofi_30s"] == pytest.approx(300 * 1.0 / 10)  # since = 30.0
    assert np.isnan(row_at(f, "10:00:29.9")["ofi_30s"])


def test_an_earlier_gap_does_not_break_later_ofi():
    # Empty slots add 0. As NaN they would make every later running total NaN.
    p = timeline(
        at("10:00:00.0"),
        at("10:00:10.0"),
        [at("10:00:00.0"), at("10:00:03.0")],
        gaps=[(at("10:00:02.0"), at("10:00:03.0"))],
        ofi=lambda g: 2.0,
    )
    row = row_at(book_features(p, TICK), "10:00:09.0")
    assert row["ofi_5s"] == pytest.approx(50 * 2.0 / 10)


def test_photos_without_ofi_say_what_to_run():
    with pytest.raises(ValueError, match="lobmm sample"):
        book_features(one_photo().drop(columns="ofi"), TICK)


def test_ret_at_g_plus_h_equals_the_target_at_g():
    # The past move ending at g + h is the target starting at g: same number, NaN together.
    p = timeline(
        at("09:59:00.0"),
        at("10:01:30.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        gaps=[(at("09:59:59.5"), at("10:00:00.0"))],
    )
    f = book_features(p, TICK)
    y = make_targets(p, TICK)
    for h in (1, 5, 30):
        later = y[["t", f"y_{h}s"]].assign(t=y["t"] + h * SEC)
        both = f[["t", f"ret_{h}s"]].merge(later, on="t")
        assert (both[f"ret_{h}s"].isna() == both[f"y_{h}s"].isna()).all()
        have = both[f"ret_{h}s"].notna()
        assert have.sum() > 0 and (~have).sum() > 0
        assert (both.loc[have, f"ret_{h}s"] == both.loc[have, f"y_{h}s"]).all()


def random_photos(rng, start, end):
    """A random day stretch: mid walks in half ticks, random sizes, some missing 5th levels."""
    g = np.arange(start, end, STEP, dtype=np.int64)
    level = np.cumsum(rng.integers(-1, 2, len(g)))
    bid = 100.0 + TICK * (level // 2)
    ask = bid + TICK + TICK * (level % 2)
    sizes = rng.uniform(1, 2000, (2, len(g)))
    p = frame(g, bid, ask, sizes[0], sizes[1], np.full(len(g), 1000.0))
    for i in range(1, 5):
        p[f"bid_sz_{i}"] = rng.uniform(1, 500, len(g))
        p[f"ask_sz_{i}"] = rng.uniform(1, 500, len(g))
    missing = rng.random(len(g)) < 0.1
    p.loc[missing, ["bid_px_4", "bid_sz_4"]] = np.nan
    p["bid_depth_25"] = rng.uniform(1000, 9000, len(g))
    p["ask_depth_25"] = rng.uniform(1000, 9000, len(g))
    p["ofi"] = rng.normal(0, 300, len(g))
    return p


def test_features_do_not_use_the_future():
    # The leakage test: replace every photo after 10:03:00 with different random data.
    # Features up to 10:03:00 must not change; later ones must.
    rng = np.random.default_rng(7)
    p = random_photos(rng, at("10:00:00.0"), at("10:06:00.0"))
    future = random_photos(np.random.default_rng(8), at("10:00:00.0"), at("10:06:00.0"))
    after_cut = p["t"] > at("10:03:00.0")
    changed = p.copy()
    columns = [c for c in p.columns if c not in ("t", "since_reset_s")]
    changed.loc[after_cut, columns] = future.loc[after_cut, columns]

    before = book_features(p, TICK)
    after = book_features(changed, TICK)
    pd.testing.assert_frame_equal(before[~after_cut], after[~after_cut])
    assert not before[after_cut].equals(after[after_cut])
