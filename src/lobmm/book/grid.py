"""The 100 ms grid shared by the photos, the features and the targets.

Slot 0 is midnight, slot 1 is 00:00:00.1, ..., slot 863,999 is 23:59:59.9 (at 100 ms).
A day's photos sit in some of these slots. Slots without a photo (before the first message,
or in the gap before a reset) stay empty, as NaN. Looking h seconds ahead or back is then
"m slots further", never "m rows further": rows skip the gaps, slots do not.
"""

from __future__ import annotations

import numpy as np

from lobmm.book.sample import DAY_US


def slots_per_day(interval_ms: int = 100) -> int:
    """864,000 at 100 ms."""
    return DAY_US // (interval_ms * 1_000)


def horizon_steps(h: float, interval_ms: int = 100) -> int:
    """Grid steps in h seconds, e.g. 1 s -> 10 at 100 ms.

    Rounded, not truncated: in floating point 0.3 / 0.1 = 2.9999999999999996, and int() of that
    is 2.
    """
    steps = h * 1000 / interval_ms
    m = round(steps)
    if m < 1 or abs(steps - m) > 1e-6:
        raise ValueError(f"horizon {h} s is not a whole number of {interval_ms} ms grid steps")
    return m


def grid_slots(t: np.ndarray, interval_ms: int = 100) -> np.ndarray:
    """Slot of each photo on its day's grid: 0 at midnight, 1 at 00:00:00.1, ...

    Checks that the times sit on the grid, increase, and belong to one day.
    """
    t = np.asarray(t, dtype=np.int64)
    if len(t) == 0:
        return t
    step = interval_ms * 1_000
    day0 = int(t[0]) - int(t[0]) % DAY_US
    offset = t - day0
    if np.any(offset % step != 0):
        raise ValueError(f"photo times are not on the {interval_ms} ms grid")
    k = offset // step
    if np.any(np.diff(k) <= 0):
        raise ValueError("photo times must increase")
    if k[-1] >= DAY_US // step:
        raise ValueError("photos span more than one day")
    return k


def on_grid(k: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """A full-day array: `values` in the photos' slots k, NaN in every other slot."""
    grid = np.full(n, np.nan)
    grid[k] = values
    return grid


def trailing_sum(per_slot: np.ndarray, k: np.ndarray, w: int) -> np.ndarray:
    """For each slot in k, the sum of per_slot over the w slots ending there: k - w + 1 .. k.

    The window ends at k itself, never after it, so it only looks back. per_slot has one value
    for every slot of the day and no NaN. A running total makes any w cost the same.
    Windows that would start before midnight start at slot 0.
    """
    total = np.concatenate(([0.0], np.cumsum(per_slot, dtype=np.float64)))
    start = np.maximum(k - w + 1, 0)
    return total[k + 1] - total[start]
