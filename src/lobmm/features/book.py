"""Book features: what the 100 ms photos say at grid time g, using only g and earlier photos.

Rules (2026-12-24; notebooks/features_design.md):
- From the photo at g alone: spread_ticks, imb_1, imb_5, imb_25, micro_ticks.
  A missing level (a side with fewer than 5 levels has NaN sizes) counts as 0 in imb_5.
- ret_h = (mid at g - mid at g - h) / tick, the mirror image of the targets. Valid when there is
  a photo at g - h and since_reset_s at g >= h: the last reset was at or before g - h, so no
  reset falls inside (g - h, g].
- mid_changes_30s = photos in (g - 30 s, g] whose mid differs from the photo 100 ms before (at
  most one change per photo). Same validity as ret_30s: the first photo in the window is
  compared with the photo at g - 30 s.
- l1_size_5min = mean of (bid_sz_0 + ask_sz_0) / 2 over the photos in (g - 5 min, g]. Empty
  slots are skipped, not counted as 0, which would drag the mean down after every gap. Photos
  from before a reconnect count: this is only a scale for OFI and trade volume, not a model
  input.
- Differences in ticks (spread_ticks, ret_h) are rounded to 6 decimals like the targets; ratios
  (imbalances, micro_ticks) and the mean size are left as they are.
- ofi_w (2026-12-28) = the photos' `ofi` (book/ofi.py: e summed over (g - 100 ms, g]) summed over
  the window (g - w, g], divided by l1_size_5min: net pressure in typical best-level queues.
  It is a sum, so an empty slot adds 0 (no messages, no flow; a NaN would also break the running
  total for the rest of the day). Same validity as ret_w: since_reset_s at g >= w.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lobmm.book.grid import grid_slots, horizon_steps, on_grid, slots_per_day, trailing_sum

ACTIVITY_WINDOW_S = 30
SIZE_WINDOW_S = 300


def imbalance(bid_size, ask_size) -> np.ndarray:
    """(bid - ask) / (bid + ask): +1 only bids, -1 only asks, 0 balanced, NaN if both are 0."""
    bid = np.asarray(bid_size, dtype=np.float64)
    ask = np.asarray(ask_size, dtype=np.float64)
    total = bid + ask
    out = np.full(total.shape, np.nan)
    ok = total > 0  # also False where a size is NaN
    out[ok] = (bid[ok] - ask[ok]) / total[ok]
    return out


def return_column(h: float) -> str:
    """Name of a past-move column: ret_1s, ret_5s, ret_30s."""
    return f"ret_{h:g}s"


def ofi_column(w: float) -> str:
    """Name of an order-flow imbalance column: ofi_1s, ofi_5s, ofi_30s."""
    return f"ofi_{w:g}s"


def _look_back(
    k: np.ndarray, mid_grid: np.ndarray, since: np.ndarray, h: float, interval_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mid at g - h for every photo, and whether the window (g - h, g] is allowed."""
    start = k - horizon_steps(h, interval_ms)
    start_mid = np.full(len(k), np.nan)
    after_midnight = start >= 0
    start_mid[after_midnight] = mid_grid[start[after_midnight]]
    ok = ~np.isnan(start_mid) & (since >= h)  # a photo at g - h, and no reset since then
    return start_mid, ok


def book_features(
    photos: pd.DataFrame,
    tick: float,
    horizons_s: Sequence[float] = (1, 5, 30),
    interval_ms: int = 100,
    levels: int = 5,
) -> pd.DataFrame:
    """Book features for every photo of one day (`lobmm sample` output), in the same order.

    Columns: t, spread_ticks, imb_1, imb_5, imb_25, micro_ticks, ret_{h}s for each horizon,
    mid_changes_30s, l1_size_5min, ofi_{h}s for each horizon (windows of h seconds).
    """
    if "ofi" not in photos.columns:
        raise ValueError("the photos have no ofi column: re-run `uv run lobmm sample` for this day")
    t = photos["t"].to_numpy(dtype=np.int64)
    k = grid_slots(t, interval_ms)
    n = slots_per_day(interval_ms)

    bid = photos["bid_px_0"].to_numpy(dtype=np.float64)
    ask = photos["ask_px_0"].to_numpy(dtype=np.float64)
    bid_sz = photos["bid_sz_0"].to_numpy(dtype=np.float64)
    ask_sz = photos["ask_sz_0"].to_numpy(dtype=np.float64)
    mid = (bid + ask) / 2
    since = photos["since_reset_s"].to_numpy(dtype=np.float64)

    # 1. From the photo at g alone.
    out: dict[str, np.ndarray] = {"t": t}
    out["spread_ticks"] = np.round((ask - bid) / tick, 6)
    out["imb_1"] = imbalance(bid_sz, ask_sz)
    bid_n = np.nansum(photos[[f"bid_sz_{i}" for i in range(levels)]].to_numpy(np.float64), axis=1)
    ask_n = np.nansum(photos[[f"ask_sz_{i}" for i in range(levels)]].to_numpy(np.float64), axis=1)
    out[f"imb_{levels}"] = imbalance(bid_n, ask_n)
    out["imb_25"] = imbalance(photos["bid_depth_25"], photos["ask_depth_25"])
    # microprice = (bid x ask_sz + ask x bid_sz) / (bid_sz + ask_sz). Subtracting the mid leaves
    # (ask - bid) / 2 x imb_1, which never divides by zero.
    out["micro_ticks"] = (ask - bid) / 2 * out["imb_1"] / tick

    # 2. Past moves: look back h seconds, as the targets look forward.
    mid_grid = on_grid(k, mid, n)
    for h in horizons_s:
        start_mid, ok = _look_back(k, mid_grid, since, h, interval_ms)
        ret = np.full(len(k), np.nan)
        ret[ok] = np.round((mid[ok] - start_mid[ok]) / tick, 6)
        out[return_column(h)] = ret

    # 3. Activity: photos in (g - 30 s, g] that show a new mid.
    before = np.concatenate(([np.nan], mid_grid[:-1]))  # the slot 100 ms earlier
    step = np.round((mid_grid - before) / tick, 6)  # NaN if either slot is empty
    changed = ~np.isnan(step) & (step != 0)
    w = horizon_steps(ACTIVITY_WINDOW_S, interval_ms)
    count = trailing_sum(changed.astype(np.float64), k, w)
    _, ok = _look_back(k, mid_grid, since, ACTIVITY_WINDOW_S, interval_ms)
    out[f"mid_changes_{ACTIVITY_WINDOW_S}s"] = np.where(ok, count, np.nan)

    # 4. Typical best-level size over the last 5 minutes, photos only.
    size_grid = on_grid(k, (bid_sz + ask_sz) / 2, n)
    have = ~np.isnan(size_grid)
    w = horizon_steps(SIZE_WINDOW_S, interval_ms)
    total = trailing_sum(np.where(have, size_grid, 0.0), k, w)
    photos_in_window = trailing_sum(have.astype(np.float64), k, w)
    mean = np.full(len(k), np.nan)
    some = photos_in_window > 0
    mean[some] = total[some] / photos_in_window[some]
    out["l1_size_5min"] = mean

    # 5. Order-flow imbalance over (g - w, g], in typical best-level queues.
    ofi_grid = on_grid(k, photos["ofi"].to_numpy(dtype=np.float64), n)
    ofi_grid[np.isnan(ofi_grid)] = 0.0  # an empty slot had no messages: it adds nothing
    for w in horizons_s:
        total = trailing_sum(ofi_grid, k, horizon_steps(w, interval_ms))
        ok = (since >= w) & (mean > 0)  # no reset in (g - w, g]; a size to scale by
        ofi = np.full(len(k), np.nan)
        ofi[ok] = total[ok] / mean[ok]
        out[ofi_column(w)] = ofi

    return pd.DataFrame(out)
