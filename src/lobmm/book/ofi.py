"""Order-flow imbalance (OFI) per 100 ms slot, counted on the rebuilt book.

After each whole book message, the best bid and best ask are compared with the ones after the
previous message (Cont, Kukanov and Stoikov 2014; ' = before the message):

    e = 1[Pb >= Pb'] qb - 1[Pb <= Pb'] qb' - 1[Pa <= Pa'] qa + 1[Pa >= Pa'] qa'

    bid half:  price same -> qb - qb' (queue grew or shrank)
               price up   -> +qb      (a new, higher queue)
               price down -> -qb'     (the old best queue is gone)
    ask half:  the mirror image with the signs flipped (more sellers = selling pressure)

Positive e means buying pressure, negative selling pressure. Only the best levels count.

Rules (agreed 2026-12-28; notebooks/features_design.md, Q8):
- No e when there is no fair "before": the first message, a message made of snapshot rows
  (the book is reloaded after a reconnect: the jump from the stale book is missed messages
  lumped together, not flow), or a side empty before or now. The levels after such a message
  still become the "before" of the next one.
- A message at time t goes to the slot of the first grid time >= t, i.e. the first photo that
  shows it: slot = ceil((t - midnight) / 100 ms). Rounding down would hand a photo flow that
  arrived after it was taken.
- So the photo at g saves ofi = sum of e over the messages in (g - 100 ms, g].
- Messages after the day's last grid time belong to the next day's grid and are dropped.
- Prices are compared in whole price units (exact); e is in coins.
"""

from __future__ import annotations

import numpy as np

from lobmm.book.replay import ReplayResult
from lobmm.book.sample import DAY_US

# (best bid in price units, its size, best ask in price units, its size)
Top = tuple[int, float, int, float]


def ofi_event(before: Top, now: Top) -> float:
    """e for one message, from the best levels before and after it."""
    pb0, qb0, pa0, qa0 = before
    pb, qb, pa, qa = now
    e = 0.0
    if pb >= pb0:
        e += qb
    if pb <= pb0:
        e -= qb0
    if pa <= pa0:
        e -= qa
    if pa >= pa0:
        e += qa0
    return e


class OfiCounter:
    """Plug into replay_rows(on_message_end=...): adds each message's e into its 100 ms slot."""

    def __init__(self, start_us: int, interval_us: int = 100_000, span_us: int = DAY_US) -> None:
        self.start = start_us
        self.interval = interval_us
        self.per_slot = np.zeros(span_us // interval_us)  # slot k holds (g_k - 100 ms, g_k]
        self.events = 0  # messages that added an e
        self.no_before = 0  # messages with no fair "before" (snapshot rows, first, empty side)
        self.outside = 0  # messages outside the day's grid (dropped)
        self._before: Top | None = None

    def on_message_end(
        self,
        res: ReplayResult,
        t: int,
        last_seq: int,
        next_t: int | None,
        next_starts_block: bool,
    ) -> None:
        book = res.book
        bid, ask = book.best_bid, book.best_ask
        now = None if bid is None or ask is None else (bid, book.bids[bid], ask, book.asks[ask])
        before, self._before = self._before, now
        if before is None or now is None or res.message_is_snapshot:
            self.no_before += 1
            return
        k = -((self.start - t) // self.interval)  # first grid time >= t (ceiling division)
        if not 0 <= k < len(self.per_slot):
            self.outside += 1
            return
        self.per_slot[k] += ofi_event(before, now)
        self.events += 1

    def at_photos(self, t: np.ndarray) -> np.ndarray:
        """The ofi of each photo (grid times t): sum of e over (g - 100 ms, g]."""
        k = (np.asarray(t, dtype=np.int64) - self.start) // self.interval
        return self.per_slot[k]
