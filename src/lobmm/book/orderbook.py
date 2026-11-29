"""A price-level (L2) order book for one contract, rebuilt from Tardis incremental updates.

Design (see notebooks/book_design.md):
- Prices are stored as integer ticks: 73.64 with tick 0.01 -> 7364. Integers are exact;
  floats are not (73.65 - 73.64 = 0.010000000000005).
- Each side is a dict: tick -> size (in coins). A level with size 0 is never stored.
- The best bid and best ask are tracked as you go, so reading them is instant. A full scan
  of one side happens only when its best level is removed.
- One rule for every row, snapshot or not: amount == 0 removes the level if it exists
  (and does nothing if it does not); amount > 0 sets the level to exactly that size.
- Clearing the book at snapshot starts, grouping rows into messages and checking for a
  crossed book after each whole message happen in the replay code, not here.

YOUR TASK: replace every `raise NotImplementedError` below with working code until
`uv run pytest tests/test_book.py` passes. Read the docstrings and the tests first.
"""

from __future__ import annotations

BID = "bid"
ASK = "ask"


def price_to_tick(price: float, tick_size: float) -> int:
    """Convert a price to an integer number of ticks.

    Example: price_to_tick(73.64, 0.01) == 7364.

    Careful: 73.64 / 0.01 == 7363.999999999999 in floating point, so `int()` would give
    7363. Use rounding instead.
    """
    raise NotImplementedError("TODO: convert price to an integer tick")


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

    def clear(self) -> None:
        """Empty both sides (used when a new snapshot block starts)."""
        raise NotImplementedError("TODO: empty both sides and reset the best prices")

    def apply(self, side: str, tick: int, amount: float) -> None:
        """Apply one update row.

        side:   "bid" or "ask" (anything else raises ValueError)
        tick:   the price level, in integer ticks
        amount: the NEW TOTAL size at that level (not a change)
                0  -> remove the level if present; do nothing if it is not there
                >0 -> set the level to exactly this size (add it or overwrite it)

        Keep best_bid / best_ask correct after every call:
        - a new level better than the current best becomes the best
        - if the best level is removed, find the new best by scanning that side
          (or None if that side is now empty)
        """
        raise NotImplementedError("TODO: set or remove the level, keep the best prices right")

    def is_crossed(self) -> bool:
        """True if both sides exist and best_bid >= best_ask (crossed or locked).

        Only meaningful after a whole message has been applied.
        """
        raise NotImplementedError("TODO: compare the best bid and best ask")

    def top(self, n: int = 25) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """The best n levels on each side, as (tick, size) pairs.

        Returns (bids, asks):
            bids: highest tick first   e.g. [(7364, 1685.38), (7363, 2837.73), ...]
            asks: lowest tick first    e.g. [(7365, 1944.52), (7366, 2080.51), ...]
        Each list has at most n entries (fewer if that side has fewer levels).
        """
        raise NotImplementedError("TODO: return the best n levels per side, in order")
