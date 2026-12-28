"""Tests for the sanity checks on the Phase D table (src/lobmm/analysis/feature_checks.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.analysis.feature_checks import (
    bounds,
    coverage,
    past_equals_future,
    same_window,
    spread_facts,
)
from lobmm.book.sample import day_start_us
from lobmm.research.dataset import build_rows

DAY0 = day_start_us("2026-07-01")
STEP = 100_000
TICK = 0.01


def small_day(seed=0, minutes=4):
    """Photos every 100 ms from 10:00 with one reset 2 minutes in; a few trades."""
    rng = np.random.default_rng(seed)
    start = DAY0 + 10 * 3600 * 1_000_000
    g = start + np.arange(minutes * 600, dtype=np.int64) * STEP
    resets = np.array([start, start + 120_000_000])
    g = g[~((g >= resets[1] - 1_000_000) & (g < resets[1]))]
    last = resets[np.searchsorted(resets, g, side="right") - 1]
    level = np.cumsum(rng.integers(-1, 2, len(g)))
    bid = 100.0 + TICK * (level // 2)
    ask = bid + TICK + TICK * (level % 2)
    p = {"t": g}
    for side, best, sign in (("bid", bid, -1), ("ask", ask, 1)):
        for i in range(5):
            p[f"{side}_px_{i}"] = best + sign * i * TICK
            p[f"{side}_sz_{i}"] = rng.uniform(1, 500, len(g))
        p[f"{side}_depth_25"] = rng.uniform(1000, 5000, len(g))
    p["since_reset_s"] = ((g - last) / 1e6).astype(np.float32)
    p["ofi"] = rng.normal(0, 50, len(g))
    trades = pd.DataFrame(
        {
            "local_timestamp": np.sort(rng.integers(g[0], g[-1], 3000)),
            "side": rng.choice(["buy", "sell"], 3000),
            "amount": rng.uniform(0.1, 5, 3000),
        }
    )
    return build_rows(pd.DataFrame(p), trades, TICK)


def test_coverage_on_a_built_day():
    rows = small_day()
    c = coverage(rows)
    assert c["rows"] == len(rows)
    assert 0 < c["usable_pct"] < 100
    assert c["all_features_pct"] == 100.0  # 60 s after a reset, every feature exists
    assert c["y_1s_pct"] < 100.0  # the last second of the stretch has no 1 s target


def test_bounds_pass_on_a_built_day_and_catch_a_bad_value():
    rows = small_day()
    assert all(bounds(rows).values())
    bad = rows.copy()
    bad.loc[5, "imb_1"] = 1.2
    bad.loc[7, "tvol_5s"] = -0.1
    checks = bounds(bad)
    assert not checks["imb_1"] and not checks["tvol_5s"] and checks["imb_5"]


def test_spread_check_allows_half_a_tick_but_not_crossed_or_locked():
    rows = small_day()
    assert spread_facts(rows)["subtick_spread_pct"] == 0.0
    half = rows.copy()
    half.loc[3, "spread_ticks"] = 0.5  # an old order resting at a 3-decimal price
    assert bounds(half)["spread_above_0"]
    facts = spread_facts(half)
    assert facts["subtick_rows"] == 1 and facts["min_spread_ticks"] == 0.5
    locked = rows.copy()
    locked.loc[3, "spread_ticks"] = 0.0
    assert not bounds(locked)["spread_above_0"]


def test_past_equals_future_holds_and_catches_a_change():
    rows = small_day()
    out = past_equals_future(rows)
    assert out["pairs_1s"] > 1000
    assert out["mismatch_1s"] == out["mismatch_5s"] == out["mismatch_30s"] == 0
    bad = rows.copy()
    i = bad.index[bad["y_5s"].notna()][100]
    bad.loc[i, "y_5s"] += 1
    assert past_equals_future(bad)["mismatch_5s"] == 1


def test_same_window_signs():
    rows = small_day()
    rows["ofi_1s"] = rows["ret_1s"] + np.random.default_rng(1).normal(0, 1, len(rows))
    out = same_window(rows, windows_s=(1,))
    assert out["corr(ofi_1s, ret_1s)"] > 0.5
    assert "corr(tflow_1s, ret_1s)" in out


@pytest.mark.parametrize("name", ["tflow_1s", "imb_25"])
def test_bounds_cover_the_ratios(name):
    assert name in bounds(small_day())
