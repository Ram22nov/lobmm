"""Tests for the decay curve and the ticks table (src/lobmm/research/decay.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.book.sample import day_start_us
from lobmm.research.dataset import build_rows
from lobmm.research.decay import (
    bin_index,
    bin_labels,
    day_bin_moves,
    half_life,
    mean_over_days,
    with_targets,
)
from lobmm.research.ic import day_ic

TICK = 0.01


def photos_and_trades(seed=0, n=3000):
    """Photos every 100 ms from 10:00 (one reset at the start) and a few trades."""
    rng = np.random.default_rng(seed)
    start = day_start_us("2026-07-01") + 10 * 3600 * 1_000_000
    g = start + np.arange(n, dtype=np.int64) * 100_000
    level = np.cumsum(rng.integers(-1, 2, n))
    bid = 100.0 + TICK * (level // 2)
    ask = bid + TICK + TICK * (level % 2)
    p = {"t": g}
    for side, best, sign in (("bid", bid, -1), ("ask", ask, 1)):
        for i in range(5):
            p[f"{side}_px_{i}"] = best + sign * i * TICK
            p[f"{side}_sz_{i}"] = rng.uniform(1, 500, n)
        p[f"{side}_depth_25"] = rng.uniform(1000, 5000, n)
    p["since_reset_s"] = ((g - start) / 1e6).astype(np.float32)
    p["ofi"] = rng.normal(0, 50, n)
    trades = pd.DataFrame(
        {
            "local_timestamp": np.sort(rng.integers(g[0], g[-1], 500)),
            "side": rng.choice(["buy", "sell"], 500),
            "amount": rng.uniform(0.1, 5, 500),
        }
    )
    return pd.DataFrame(p), trades


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (-1.0, 0),
        (-0.8, 1),  # (-0.8 + 1) / 0.2 is 0.9999999999999998 in floating point
        (-0.8000001, 0),
        (-0.2, 4),
        (0.0, 5),
        (0.6, 8),
        (0.8, 9),
        (0.99, 9),
        (1.0, 9),  # the top edge joins the top bin
        (np.nan, -1),
    ],
)
def test_bin_index(x, expected):
    assert bin_index(np.array([x]))[0] == expected


def test_bin_labels():
    labels = bin_labels()
    assert len(labels) == 10
    assert (
        labels[0] == "[-1.0, -0.8)" and labels[5] == "[+0.0, +0.2)" and labels[9] == "[+0.8, +1.0]"
    )


def test_with_targets_swaps_in_new_horizons():
    photos, trades = photos_and_trades()
    rows = build_rows(photos, trades, TICK)
    full = with_targets(rows, photos, TICK, (1, 2, 5))
    assert [c for c in full.columns if c.startswith("y_")] == ["y_1s", "y_2s", "y_5s"]
    pd.testing.assert_series_equal(full["y_1s"], rows["y_1s"])  # same function, same answer
    assert list(full.columns[: len(rows.columns) - 3]) == [c for c in rows.columns if c[:2] != "y_"]
    out = day_ic(full, (1, 2, 5))
    assert set(out["horizon_s"]) == {1, 2, 5}


def test_with_targets_refuses_mismatched_rows():
    photos, trades = photos_and_trades()
    rows = build_rows(photos, trades, TICK)
    with pytest.raises(ValueError, match="same rows"):
        with_targets(rows.iloc[1:], photos, TICK, (1,))
    with pytest.raises(ValueError, match="usable"):
        with_targets(rows, photos, TICK, (1,), reset_skip_s=30.0)


def test_day_bin_moves():
    rows = pd.DataFrame(
        {
            "imb_1": [-0.95, -0.9, 0.05, 0.85, 0.9, 0.95, 0.99, np.nan],
            "usable": [True, True, True, True, True, True, False, True],
            "y_1s": [-1.0, 0.0, 0.0, 1.0, 2.0, np.nan, 5.0, 7.0],
        }
    )
    out = day_bin_moves(rows, (1,)).set_index("bin")
    assert out.loc[0, "move"] == pytest.approx(-0.5) and out.loc[0, "rows"] == 2
    assert out.loc[5, "move"] == 0.0 and out.loc[5, "rows"] == 1  # a real 0: the price didn't move
    # NaN y, unusable and NaN feature rows are all out
    assert out.loc[9, "move"] == pytest.approx(1.5) and out.loc[9, "rows"] == 2
    assert np.isnan(out.loc[3, "move"]) and out.loc[3, "rows"] == 0  # no rows: NaN, not 0
    assert out["rows"].sum() == 5


def test_mean_over_days_gives_each_day_one_vote():
    per_day = pd.DataFrame(
        {
            "day": ["a", "b", "c"],
            "bin": 9,
            "horizon_s": 1,
            "move": [1.0, 0.0, np.nan],
            "rows": [100_000, 10, 0],
        }
    )
    out = mean_over_days(per_day).iloc[0]
    assert out["move"] == pytest.approx(0.5) and out["days"] == 2


@pytest.mark.parametrize(
    ("ics", "expected"),
    [
        ([0.30, 0.25, 0.20, 0.14, 0.10, 0.05], 10.0),
        ([0.30, 0.29, 0.28, 0.27, 0.26, 0.25], float("inf")),
        ([-0.20, -0.15, -0.08, -0.05, -0.02, 0.0], 5.0),  # a negative signal fades the same way
        ([0.0, 0.1, 0.1, 0.1, 0.1, 0.1], float("nan")),
        ([0.40, 0.20, 0.10, 0.05, 0.02, 0.01], 5.0),  # exactly half is not below half
    ],
)
def test_half_life(ics, expected):
    curve = pd.Series(ics, index=[1, 2, 5, 10, 30, 60]).iloc[::-1]  # given in any order
    got = half_life(curve)
    if np.isnan(expected):
        assert np.isnan(got)
    else:
        assert got == expected
