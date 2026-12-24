"""Targets: how far the mid moves after each photo, in ticks.

Targets look forward from grid time g; features (src/lobmm/features) look back from g.
They live in separate packages so that feature code never reaches for the future.

Rules (agreed 2026-12-23):
- y_h at grid time g = (mid at g + h - mid at g) / tick, rounded to 6 decimals so float noise
  like 1.0000000000005 becomes 1. Mid moves come in half ticks (when only one side moves).
- y_h is NaN when there is no photo at g + h (the day is over, or g + h falls in the gap before
  a reset), or when a reset happened in (g, g + h]. The reset check uses the "seconds since
  reset" stopwatch: with no reset in between, since(g + h) = since(g) + h >= h; a reset at r in
  between sets it back to g + h - r < h.
  The test is >=, not >: since(g + h) = h exactly when the reset was at g itself (the photo at g
  already shows the rebuilt book), and since_reset_s is float32, so a true 60.000001 is stored
  as exactly 60.0. Exact for horizons up to 60 s with microsecond timestamps.
- usable = since_reset_s >= book.reset_skip_s (60 s). It is about the row: right after a
  reconnect the book and the features are not reliable (Phase B). A NaN target only drops that
  one horizon, so a photo at 23:59:45 keeps its 1 s and 5 s targets.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lobmm.book.sample import DAY_US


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


def target_column(h: float) -> str:
    """Name of the target column: y_1s, y_5s, y_30s (y_0.5s for half a second)."""
    return f"y_{h:g}s"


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


def make_targets(
    photos: pd.DataFrame,
    tick: float,
    horizons_s: Sequence[float] = (1, 5, 30),
    interval_ms: int = 100,
    reset_skip_s: float = 60.0,
) -> pd.DataFrame:
    """The mid move over the next h seconds, in ticks, for every photo of one day.

    `photos` is one day of `lobmm sample` output: one row per photo, none before the first
    message or in the gaps before resets. Returns one row per photo, in the same order:
    t, one y_{h}s column per horizon (NaN where the window is not allowed), usable.
    """
    t = photos["t"].to_numpy(dtype=np.int64)
    k = grid_slots(t, interval_ms)
    n = DAY_US // (interval_ms * 1_000)

    # 1. Mid and the reset stopwatch on the full day grid; NaN where there is no photo.
    bid = photos["bid_px_0"].to_numpy(dtype=np.float64)
    ask = photos["ask_px_0"].to_numpy(dtype=np.float64)
    mid = (bid + ask) / 2
    since = photos["since_reset_s"].to_numpy(dtype=np.float64)
    mid_grid = np.full(n, np.nan)
    mid_grid[k] = mid
    since_grid = np.full(n, np.nan)
    since_grid[k] = since

    out: dict[str, np.ndarray] = {"t": t}
    for h in horizons_s:
        # 2. The photo h seconds later sits m slots further on.
        m = horizon_steps(h, interval_ms)
        end = k + m
        inside = end < n  # past midnight there is no photo
        end_mid = np.full(len(k), np.nan)
        end_since = np.full(len(k), np.nan)
        end_mid[inside] = mid_grid[end[inside]]
        end_since[inside] = since_grid[end[inside]]

        has_end = ~np.isnan(end_mid)  # the day is not over and g + h is not in a gap
        no_reset = np.zeros(len(k), dtype=bool)
        no_reset[has_end] = end_since[has_end] >= h  # a reset in (g, g + h] sets it below h
        valid = has_end & no_reset

        y = np.full(len(k), np.nan)
        y[valid] = np.round((end_mid[valid] - mid[valid]) / tick, 6)
        out[target_column(h)] = y

    # 3. Rows right after a reset are not used at all.
    out["usable"] = since >= reset_skip_s
    return pd.DataFrame(out)
