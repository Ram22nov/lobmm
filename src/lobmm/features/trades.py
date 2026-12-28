"""Trade flow: who is the aggressor, and how fast the best queues are being eaten.

Rules (notebooks/features_design.md, Q9):
- Trades are placed by local_timestamp, the time we received them. The exchange's own
  timestamp is 2-133 ms earlier (feed delay), so using it would let a photo know about a trade
  before it arrived.
- A trade at time t goes to the slot of the first grid time >= t, like the OFI messages: the
  photo at g knows the trades in (g - 100 ms, g].
- side is the aggressor: buy = someone took the ask. Trades with any other side are left out.
- B, S = buy and sell volume (coins) over (g - w, g].
- tflow_w = (B - S) / (B + S), from -1 (only sellers took liquidity) to +1 (only buyers).
  With no trades it is 0: nobody pushed either way. That is a measurement, not missing data.
- tvol_w = (B + S) / l1_size_5min: volume in typical best-level queues. It tells "no trades"
  apart from "balanced trading", and a +1 from one tiny trade apart from a real wave of buying.
- Valid when since_reset_s at g >= w, like ret_w and ofi_w: trades recorded around a reconnect
  are not reliable. tvol also needs l1_size_5min.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lobmm.book.grid import grid_slots, horizon_steps, slots_per_day, trailing_sum
from lobmm.book.sample import DAY_US


def flow_column(w: float) -> str:
    return f"tflow_{w:g}s"


def volume_column(w: float) -> str:
    return f"tvol_{w:g}s"


def trade_features(
    trades: pd.DataFrame,
    photos: pd.DataFrame,
    l1_size: np.ndarray,
    horizons_s: Sequence[float] = (1, 5, 30),
    interval_ms: int = 100,
) -> pd.DataFrame:
    """Trade-flow features for every photo of one day, in the photos' order.

    trades: local_timestamp (microseconds), side ("buy" / "sell"), amount (coins).
    photos: the day's photos (t, since_reset_s); l1_size: l1_size_5min for each photo.
    Columns: t, tflow_{w}s and tvol_{w}s for each window.
    """
    t = photos["t"].to_numpy(dtype=np.int64)
    out: dict[str, np.ndarray] = {"t": t}
    k = grid_slots(t, interval_ms)
    n = slots_per_day(interval_ms)
    since = photos["since_reset_s"].to_numpy(dtype=np.float64)
    size = np.asarray(l1_size, dtype=np.float64)

    buy = np.zeros(n)
    sell = np.zeros(n)
    if len(t):
        step = interval_ms * 1_000
        day0 = int(t[0]) - int(t[0]) % DAY_US
        ts = trades["local_timestamp"].to_numpy(dtype=np.int64)
        side = trades["side"].to_numpy()
        amount = trades["amount"].to_numpy(dtype=np.float64)
        slot = -((day0 - ts) // step)  # first grid time >= t (ceiling division)
        inside = (slot >= 0) & (slot < n)
        for flag, per_slot in ((side == "buy", buy), (side == "sell", sell)):
            keep = inside & flag
            per_slot += np.bincount(slot[keep], weights=amount[keep], minlength=n)

    for w in horizons_s:
        m = horizon_steps(w, interval_ms)
        b = trailing_sum(buy, k, m)
        s = trailing_sum(sell, k, m)
        total = b + s
        ok = since >= w  # no reset in (g - w, g]
        flow = np.full(len(k), np.nan)
        traded = ok & (total > 0)
        flow[ok] = 0.0
        flow[traded] = (b[traded] - s[traded]) / total[traded]
        volume = np.full(len(k), np.nan)
        scaled = ok & (size > 0)
        volume[scaled] = total[scaled] / size[scaled]
        out[flow_column(w)] = flow
        out[volume_column(w)] = volume
    return pd.DataFrame(out)
