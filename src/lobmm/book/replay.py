"""Replay one day of Tardis incremental_book_L2 updates through an OrderBook.

Replay (replay_rows), from the design note (notebooks/book_design.md, Q3-Q6):
- A message is a run of rows with the same local_timestamp. When it ends, the whole
  message has been applied, so that is when the book is checked for a crossed state
  (halfway through a message it can look crossed and be fine at the end).
- A snapshot block starts at a snapshot row whose previous row was not a snapshot
  (the first row of the file counts). Only then is the book cleared; the snapshot rows
  themselves are applied with the normal rule, like every other row.
- The previous message is checked BEFORE a reset clears the book, so a crossing in
  the last message before a reconnect is not wiped away unseen.
- A crossed book is counted and logged, never "fixed"; the replay always continues.

Loading: rows come out in seq order as plain Python values
    (local_timestamp, is_snapshot, side, tick, amount)
where `tick` is the price as a whole number of price units (market.price_unit in the
config: the exchange tick, or finer for contracts with a few off-tick levels, like SOL).
Rows are read from Parquet in batches, so a full day (~28M rows for SOLUSDT) is never held
in memory as Python objects all at once. Each batch is checked before any row is used:
seq has no gaps and never goes backwards, side is "bid" or "ask", amounts are >= 0, and
every price is a whole number of price units (catches a wrong unit in the config).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lobmm.book.orderbook import ASK, BID, OrderBook

# (local_timestamp in microseconds, is_snapshot, side, tick, amount)
Row = tuple[int, bool, str, int, float]

# on_message_end(result, t, last_seq, next_t, next_starts_block): see replay_rows
MessageHook = Callable[["ReplayResult", int, int, "int | None", bool], None]

LOAD_COLUMNS = ["seq", "local_timestamp", "is_snapshot", "side", "price", "amount"]

# A price is "on the grid" if price / price_unit is within this of a whole number.
# Float error is ~1e-12 here; a wrong unit gives errors up to 0.5.
_GRID_TOLERANCE = 1e-6


def book_updates_path(parquet_dir: str | Path, symbol: str, day: str) -> Path:
    """data/parquet/incremental_book_L2/<SYMBOL>/<YYYY-MM-DD>.parquet"""
    return Path(parquet_dir) / "incremental_book_L2" / symbol / f"{day}.parquet"


def rows_from_arrays(
    seq: np.ndarray,
    local_timestamp: np.ndarray,
    is_snapshot: np.ndarray,
    side: np.ndarray,
    price: np.ndarray,
    amount: np.ndarray,
    price_unit: float,
    first_seq: int = 0,
) -> Iterator[Row]:
    """Check one batch of columns and turn it into rows of plain Python values.

    `first_seq` is the seq the batch must start at (0 for the first batch, then the
    total number of rows read so far). Raises ValueError if any check fails.
    """
    n = len(seq)
    if n == 0:
        return iter(())

    expected = np.arange(first_seq, first_seq + n)
    if not np.array_equal(seq, expected):
        i = int(np.argmax(seq != expected))
        raise ValueError(f"rows are not in seq order: expected seq {expected[i]}, found {seq[i]}")

    is_bid = side == BID
    unknown = ~(is_bid | (side == ASK))
    if unknown.any():
        i = int(np.argmax(unknown))
        raise ValueError(f"unknown side {side[i]!r} at seq {seq[i]}")

    bad_amount = ~(amount >= 0)  # also catches NaN
    if bad_amount.any():
        i = int(np.argmax(bad_amount))
        raise ValueError(f"bad amount {amount[i]} at seq {seq[i]}")

    ticks_float = price / price_unit
    ticks = np.rint(ticks_float)  # same rounding as price_to_tick
    off_grid = np.abs(ticks_float - ticks) > _GRID_TOLERANCE
    if off_grid.any():
        i = int(np.argmax(off_grid))
        raise ValueError(
            f"price {price[i]} at seq {seq[i]} is not a multiple of the price unit {price_unit}: "
            "check market.tick_size / market.price_unit in configs/base.yaml"
        )

    sides = [BID if b else ASK for b in is_bid.tolist()]  # two shared str objects
    return zip(
        local_timestamp.tolist(),
        is_snapshot.tolist(),
        sides,
        ticks.astype(np.int64).tolist(),
        amount.tolist(),
        strict=True,
    )


def iter_book_rows(
    path: str | Path, price_unit: float, batch_rows: int = 1_000_000
) -> Iterator[Row]:
    """Yield every row of one incremental_book_L2 Parquet file, in seq order.

    Usage:
        for local_ts, is_snapshot, side, tick, amount in iter_book_rows(path, 0.01):
            ...
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm convert` for this day")

    import pyarrow.parquet as pq

    next_seq = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=LOAD_COLUMNS):
        cols = {}
        for name in LOAD_COLUMNS:
            col = batch.column(name)
            if col.null_count:
                raise ValueError(f"{path}: column {name!r} has {col.null_count} missing values")
            cols[name] = col.to_numpy(zero_copy_only=False)
        yield from rows_from_arrays(**cols, price_unit=price_unit, first_seq=next_seq)
        next_seq += batch.num_rows


@dataclass
class ReplayResult:
    """What happened while replaying one day."""

    book: OrderBook  # the book after the last row
    rows: int = 0
    messages: int = 0
    reset_times: list[int] = field(default_factory=list)  # local_timestamp of each block start
    crossed_messages: int = 0
    # first few crossed messages: (local_timestamp, seq of the message's last row, bid, ask)
    crossed_examples: list[tuple[int, int, int, int]] = field(default_factory=list)
    # message ends caused by the snapshot flag flipping inside one local_timestamp
    # (expected 0; if not, snapshots share timestamps with normal rows)
    flag_flips_within_timestamp: int = 0
    seconds: float = 0.0
    # True while on_message_end runs for a message made of snapshot rows (the book being
    # reloaded, at the start of the file or after a reconnect), False for a normal message.
    message_is_snapshot: bool = False

    @property
    def resets(self) -> int:
        return len(self.reset_times)


def replay_rows(
    rows: Iterable[Row],
    book: OrderBook | None = None,
    max_examples: int = 1000,
    on_message_end: MessageHook | None = None,
) -> ReplayResult:
    """Apply every row to the book in order; check for a crossed book after each message.

    on_message_end(result, t, last_seq, next_t, next_starts_block), if given, is called once
    per message, after the crossed check and before any reset clears the book:
        t                  local_timestamp of the finished message
        last_seq           seq of its last row
        next_t             local_timestamp of the next message (None after the last one)
        next_starts_block  True if the next message starts a snapshot block (a reset)
    and result.message_is_snapshot tells whether the finished message was snapshot rows.
    The answer-key check, the 100 ms sampler and the OFI counter plug in here.
    """
    res = ReplayResult(book=book if book is not None else OrderBook())
    book = res.book
    apply, is_crossed = book.apply, book.is_crossed

    def judge_finished_message(
        ts: int, last_seq: int, next_t: int | None, next_starts_block: bool, snapshot: bool
    ) -> None:
        res.messages += 1
        if is_crossed():
            res.crossed_messages += 1
            if len(res.crossed_examples) < max_examples:
                res.crossed_examples.append((ts, last_seq, book.best_bid, book.best_ask))
        if on_message_end is not None:
            res.message_is_snapshot = snapshot  # a flag flip ends a message: one flag per message
            on_message_end(res, ts, last_seq, next_t, next_starts_block)

    start = time.perf_counter()
    n = 0  # rows applied so far = seq of the next row
    prev_ts: int | None = None
    prev_snapshot = False

    for ts, is_snapshot, side, tick, amount in rows:
        starts_block = is_snapshot and not prev_snapshot

        # A. A new timestamp (or the snapshot flag flipping) means the previous message
        #    is complete: judge it now, while the book still holds its result.
        if n and (ts != prev_ts or is_snapshot != prev_snapshot):
            if ts == prev_ts:
                res.flag_flips_within_timestamp += 1
            judge_finished_message(prev_ts, n - 1, ts, starts_block, prev_snapshot)

        # B. First row of a snapshot block (or of the file): start from an empty book.
        if starts_block:
            book.clear()
            res.reset_times.append(ts)

        # C. One rule for every row, snapshot or not.
        apply(side, tick, amount)

        prev_ts, prev_snapshot = ts, is_snapshot
        n += 1

    # D. The last message never sees a "next row": judge it here.
    if n:
        judge_finished_message(prev_ts, n - 1, None, False, prev_snapshot)

    res.rows = n
    res.seconds = time.perf_counter() - start
    return res


def replay_day(parquet_dir: str | Path, symbol: str, day: str, price_unit: float) -> ReplayResult:
    """Replay one converted day: data/parquet/incremental_book_L2/<symbol>/<day>.parquet."""
    path = book_updates_path(parquet_dir, symbol, day)
    return replay_rows(iter_book_rows(path, price_unit))
