"""Tests for the 100 ms grid helpers (src/lobmm/book/grid.py)."""

import numpy as np
import pytest

from lobmm.book.grid import grid_slots, horizon_steps, on_grid, slots_per_day, trailing_sum
from lobmm.book.sample import day_start_us

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds


def at(clock: str) -> int:
    """Microseconds of a clock time on DAY0, e.g. at("10:00:30.0")."""
    h, m, s = clock.split(":")
    return DAY0 + (int(h) * 3600 + int(m) * 60) * 1_000_000 + round(float(s) * 1_000_000)


def test_slots_per_day():
    assert slots_per_day() == 864_000
    assert slots_per_day(50) == 1_728_000


def test_horizon_steps():
    assert horizon_steps(1) == 10
    assert horizon_steps(5) == 50
    assert horizon_steps(30) == 300
    assert 0.3 / 0.1 < 3  # float noise: int(0.3 / 0.1) is 2
    assert horizon_steps(0.3) == 3
    assert 32.3 * 1000 / 100 < 323  # the same trap with milliseconds
    assert horizon_steps(32.3) == 323
    assert horizon_steps(1, interval_ms=50) == 20
    for bad in (0.05, 0, -1):
        with pytest.raises(ValueError):
            horizon_steps(bad)


def test_grid_slots_checks_the_times():
    assert list(grid_slots(np.array([at("00:00:00.0"), at("00:00:00.3")]))) == [0, 3]
    assert list(grid_slots(np.array([at("23:59:59.9")]))) == [863_999]
    with pytest.raises(ValueError, match="grid"):
        grid_slots(np.array([at("10:00:00.0") + 1]))
    with pytest.raises(ValueError, match="increase"):
        grid_slots(np.array([at("10:00:00.1"), at("10:00:00.1")]))
    with pytest.raises(ValueError, match="one day"):
        grid_slots(np.array([at("23:59:59.9"), at("23:59:59.9") + STEP]))


def test_on_grid_leaves_empty_slots_nan():
    g = on_grid(np.array([0, 3]), np.array([1.0, 2.0]), 5)
    assert g[0] == 1.0 and g[3] == 2.0
    assert np.isnan(g[[1, 2, 4]]).all()


def test_trailing_sum_looks_back_only():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    k = np.array([0, 2, 4])
    assert list(trailing_sum(x, k, 1)) == [1.0, 3.0, 5.0]  # the slot itself
    assert list(trailing_sum(x, k, 2)) == [1.0, 5.0, 9.0]  # it and the one before
    assert list(trailing_sum(x, k, 10)) == [1.0, 6.0, 15.0]  # cut at midnight (slot 0)
