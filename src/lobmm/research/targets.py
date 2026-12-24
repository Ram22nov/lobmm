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

from lobmm.book.grid import grid_slots, horizon_steps, on_grid, slots_per_day


def target_column(h: float) -> str:
    """Name of the target column: y_1s, y_5s, y_30s (y_0.5s for half a second)."""
    return f"y_{h:g}s"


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
    n = slots_per_day(interval_ms)

    # 1. Mid and the reset stopwatch on the full day grid; NaN where there is no photo.
    bid = photos["bid_px_0"].to_numpy(dtype=np.float64)
    ask = photos["ask_px_0"].to_numpy(dtype=np.float64)
    mid = (bid + ask) / 2
    since = photos["since_reset_s"].to_numpy(dtype=np.float64)
    mid_grid = on_grid(k, mid, n)
    since_grid = on_grid(k, since, n)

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
