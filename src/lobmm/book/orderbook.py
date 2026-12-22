"""A price-level (L2) order book for one contract, rebuilt from Tardis incremental updates.

Design (see notebooks/book_design.md):
- Prices are stored as whole numbers of price units (market.price_unit in the config: the
  exchange tick, or finer, like SOL's 0.001): 73.64 -> 73640. In this file a "tick" means
  one price unit. Integers are exact; floats are not (73.65 - 73.64 = 0.010000000000005).
- Each side is a dict: tick -> size (in coins). A level with size 0 is never stored.
- Next to each dict, a sorted list of that side's ticks (ascending). It changes only when a
  level appears or disappears (a size change leaves it alone), using binary search.
  Best bid = last bid tick, best ask = first ask tick, top(n) = a slice: all instant.
  (First version rescanned the dict when the best level was removed, and top(25) sorted
  ~1,700 levels: 0.7 ms per call, too slow to check 2.5M answer-key rows a day.)
- One rule for every row, snapshot or not: amount == 0 removes the level if it exists
  (and does nothing if it does not); amount > 0 sets the level to exactly that size.
- Clearing the book at snapshot starts, grouping rows into messages and deciding what to do
  about a crossed book happen in the replay code, not here.
"""

from __future__ import annotations

from bisect import bisect_left, insort

BID = "bid"
ASK = "ask"


def price_to_tick(price: float, tick_size: float) -> int:
    """Convert a price to an integer number of ticks: price_to_tick(73.64, 0.01) == 7364.

    1. divide price by tick_size   (73.64 / 0.01 = 7363.999999999999 in floating point)
    2. round to the nearest whole number (int() would truncate to 7363, which is wrong)
    3. return it as an integer      (round() with no digits already returns an int)
    """
    return round(price / tick_size)


class OrderBook:
    """Top-of-book and depth for one contract, at price-level granularity.

    Attributes (read them directly, e.g. `book.best_bid`):
        bids:     dict tick -> size for the bid side
        asks:     dict tick -> size for the ask side
        best_bid: highest bid tick, or None if the bid side is empty
        best_ask: lowest ask tick, or None if the ask side is empty
    """

    def __init__(self) -> None:
        self.bids: dict[int, float] = {}
        self.asks: dict[int, float] = {}
        self.best_bid: int | None = None
        self.best_ask: int | None = None
        self._bid_ticks: list[int] = []  # sorted ascending; best bid is the last one
        self._ask_ticks: list[int] = []  # sorted ascending; best ask is the first one

    def clear(self) -> None:
        """Empty both sides (the replay code calls this when a new snapshot block starts).

        Only wipes the book. Loading the snapshot rows afterwards is done by the replay loop,
        with the normal `apply` rule.
        """
        self.bids.clear()
        self.asks.clear()
        self._bid_ticks.clear()
        self._ask_ticks.clear()
        self.best_bid = None
        self.best_ask = None

    def apply(self, side: str, tick: int, amount: float) -> None:
        """Apply one update row: `amount` is the NEW TOTAL size at `tick` (not a change).

        0. an unknown side is an error
        a. amount > 0: store the size; a better price (or the first level) becomes the best
        b. amount = 0: remove the level if present (nothing to do if absent; never store 0);
           if the removed level was the best, the next one in the sorted list takes over
        """
        if side == BID:
            self._apply_bid(tick, amount)
        elif side == ASK:
            self._apply_ask(tick, amount)
        else:
            raise ValueError(f"unknown side {side!r}; expected 'bid' or 'ask'")

    def _apply_bid(self, tick: int, amount: float) -> None:
        bids = self.bids
        if amount > 0:
            # a1. a new price also goes into the sorted list (a size change does not)
            if tick not in bids:
                insort(self._bid_ticks, tick)
                # a2. a higher bid is better; on an empty side any bid is the best
                if self.best_bid is None or tick > self.best_bid:
                    self.best_bid = tick
            bids[tick] = amount
            return
        # b1. remove the level if it is there; if it is not, there is nothing to do
        if bids.pop(tick, None) is None:
            return
        ticks = self._bid_ticks
        del ticks[bisect_left(ticks, tick)]
        # b2. if the best was removed, the next-highest bid is now the last in the list
        if tick == self.best_bid:
            self.best_bid = ticks[-1] if ticks else None

    def _apply_ask(self, tick: int, amount: float) -> None:
        # Same as the bid side, mirrored: for asks the LOWEST price is the best.
        asks = self.asks
        if amount > 0:
            if tick not in asks:
                insort(self._ask_ticks, tick)
                if self.best_ask is None or tick < self.best_ask:
                    self.best_ask = tick
            asks[tick] = amount
            return
        if asks.pop(tick, None) is None:
            return
        ticks = self._ask_ticks
        del ticks[bisect_left(ticks, tick)]
        if tick == self.best_ask:
            self.best_ask = ticks[0] if ticks else None

    def is_crossed(self) -> bool:
        """True if both sides exist and best_bid >= best_ask (crossed or locked).

        Only answers the question. What to do about a crossed book (log it and continue)
        is decided by the replay code, after a whole message has been applied.
        """
        if self.best_bid is None or self.best_ask is None:
            return False
        return self.best_bid >= self.best_ask

    def top(self, n: int = 25) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """The best n levels on each side, as (tick, size) pairs.

        Returns (bids, asks):
            bids: highest tick first   e.g. [(7364, 1685.38), (7363, 2837.73), ...]
            asks: lowest tick first    e.g. [(7365, 1944.52), (7366, 2080.51), ...]
        Each list has at most n entries (fewer if that side has fewer levels).
        """
        bids, asks = self.bids, self.asks
        top_bids = [(t, bids[t]) for t in reversed(self._bid_ticks[-n:])] if n > 0 else []
        top_asks = [(t, asks[t]) for t in self._ask_ticks[:n]]
        return top_bids, top_asks
