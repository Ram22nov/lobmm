"""Check the rebuilt book against Tardis book_snapshot_25 (the answer key).

Rule (design note Q7, refined on 2026-12-21):
    After every message ending at local time t, our top 25 levels (prices AND sizes,
    both sides) must equal the latest answer-key row with local time <= t.

- Several answer rows can share one local time t (several exchange messages reached the
  recorder at once). The last of them is the book after the whole group, which is when
  we check; the earlier ones are intermediate states: skipped, and counted.
- A message with no answer row at its time changed nothing in the top 25 (it only touched
  deeper levels), so it is a "quiet" message: our top 25 must still equal the latest row.
- An answer row whose time no message ended at is "unmatched" (expected: none).
- A mismatch is counted and described. The book is NEVER corrected from the answer key:
  that would hide every later error and make the check meaningless.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lobmm.book.replay import ReplayResult, book_updates_path, iter_book_rows, replay_rows

# One answer-key row: (local_timestamp, seq, arrays, i). The levels are row i of
# arrays = (bid_ticks, bid_sizes, ask_ticks, ask_sizes), each of shape (rows, levels).
# Rows stay in numpy until they are needed, so 2.5M rows a day cost little.
AnswerRow = tuple[int, int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]
Levels = list[tuple[int, float]]


def answer_key_path(parquet_dir: str | Path, symbol: str, day: str) -> Path:
    """data/parquet/book_snapshot_25/<SYMBOL>/<YYYY-MM-DD>.parquet"""
    return Path(parquet_dir) / "book_snapshot_25" / symbol / f"{day}.parquet"


def answers_from_arrays(
    seq: np.ndarray,
    local_timestamp: np.ndarray,
    bid_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_px: np.ndarray,
    ask_sz: np.ndarray,
    price_unit: float,
) -> Iterator[AnswerRow]:
    """Turn one batch of answer-key columns into rows; prices become integer ticks.

    bid_px etc. have shape (rows, levels). A missing level (NaN price) becomes tick -1,
    so it can never match and shows up as a mismatch instead of being hidden.
    """

    def ticks(px: np.ndarray) -> np.ndarray:
        return np.rint(np.nan_to_num(px / price_unit, nan=-1.0)).astype(np.int64)

    arrays = (ticks(bid_px), bid_sz, ticks(ask_px), ask_sz)
    for i, (t, s) in enumerate(zip(local_timestamp.tolist(), seq.tolist(), strict=True)):
        yield t, s, arrays, i


def iter_answer_rows(
    path: str | Path, price_unit: float, levels: int = 25, batch_rows: int = 100_000
) -> Iterator[AnswerRow]:
    """Yield every row of one book_snapshot_25 Parquet file, in seq order (checked)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm convert` for this day")

    import pyarrow.parquet as pq

    names = {
        kind: [f"{kind}_{i}" for i in range(levels)]
        for kind in ("bid_px", "bid_sz", "ask_px", "ask_sz")
    }
    columns = ["seq", "local_timestamp"] + [c for cols in names.values() for c in cols]

    next_seq, last_t = 0, None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=columns):
        col = {name: batch.column(name).to_numpy(zero_copy_only=False) for name in columns}
        seq, ts = col["seq"], col["local_timestamp"]
        n = len(seq)
        if not np.array_equal(seq, np.arange(next_seq, next_seq + n)):
            raise ValueError(f"{path}: answer-key rows are not in seq order near seq {next_seq}")
        if (n and last_t is not None and ts[0] < last_t) or (np.diff(ts) < 0).any():
            raise ValueError(f"{path}: answer-key local_timestamp goes backwards")
        grid = {kind: np.column_stack([col[c] for c in cols]) for kind, cols in names.items()}
        yield from answers_from_arrays(
            seq, ts, grid["bid_px"], grid["bid_sz"], grid["ask_px"], grid["ask_sz"], price_unit
        )
        next_seq += n
        if n:
            last_t = int(ts[-1])


@dataclass
class Mismatch:
    kind: str  # "at t" (an answer row has this time) or "quiet" (no row: top 25 unchanged)
    local_timestamp: int
    answer_seq: int  # seq of the answer-key row we compared with
    side: str
    level: int  # 0 = best
    ours: tuple[int, float] | None  # (tick, size); None if our side has fewer levels
    theirs: tuple[int, float]


@dataclass
class ValidationResult:
    levels: int
    answer_rows: int = 0
    compared_at_t: int = 0  # messages with an answer row at their own time
    matched_at_t: int = 0
    compared_quiet: int = 0  # messages with no answer row at their time
    matched_quiet: int = 0
    messages_before_first_answer: int = 0  # nothing to compare with yet
    skipped_same_time: int = 0  # answer rows followed by another row with the same time
    unmatched_answers: int = 0  # answer rows whose time no message ended at
    mismatches_near_reset: int = 0  # mismatches within reset_skip_s after a reset
    examples: list[Mismatch] = field(default_factory=list)

    @property
    def compared(self) -> int:
        return self.compared_at_t + self.compared_quiet

    @property
    def mismatches(self) -> int:
        return self.compared - self.matched_at_t - self.matched_quiet


class AnswerKeyChecker:
    """Called at the end of every message by replay_rows (on_message_end)."""

    def __init__(
        self,
        answers: Iterable[AnswerRow],
        levels: int = 25,
        reset_skip_us: int = 30_000_000,
        max_examples: int = 20,
    ) -> None:
        self.result = ValidationResult(levels=levels)
        self._answers = iter(answers)
        self._pending: AnswerRow | None = next(self._answers, None)
        self._latest: AnswerRow | None = None
        self._latest_levels: tuple[Levels, Levels] | None = None
        self._reset_skip_us = reset_skip_us
        self._max_examples = max_examples

    def on_message_end(
        self,
        res: ReplayResult,
        t: int,
        last_seq: int,
        next_t: int | None = None,
        next_starts_block: bool = False,
    ) -> None:
        v = self.result

        # 1. Move through the answer rows up to time t; the last one becomes "latest".
        got_row_at_t = False
        pending = self._pending
        while pending is not None and pending[0] <= t:
            v.answer_rows += 1
            if pending[0] < t:
                v.unmatched_answers += 1  # its time passed without a message ending then
            else:
                if got_row_at_t:
                    v.skipped_same_time += 1  # the previous row at t was an intermediate state
                got_row_at_t = True
            self._latest, self._latest_levels = pending, None
            pending = next(self._answers, None)
        self._pending = pending

        if self._latest is None:
            v.messages_before_first_answer += 1
            return

        # 2. Compare our top levels with the latest answer row.
        if self._latest_levels is None:
            _, _, (bt, bs, at, asz), i = self._latest
            self._latest_levels = (
                list(zip(bt[i].tolist(), bs[i].tolist(), strict=True)),
                list(zip(at[i].tolist(), asz[i].tolist(), strict=True)),
            )
        want_bids, want_asks = self._latest_levels
        our_bids, our_asks = res.book.top(v.levels)
        ok = our_bids == want_bids and our_asks == want_asks

        if got_row_at_t:
            v.compared_at_t += 1
            v.matched_at_t += ok
        else:
            v.compared_quiet += 1
            v.matched_quiet += ok
        if ok:
            return

        # 3. Record the mismatch (never fix the book from the answer key).
        if res.reset_times and t - res.reset_times[-1] < self._reset_skip_us:
            v.mismatches_near_reset += 1
        if len(v.examples) < self._max_examples:
            kind = "at t" if got_row_at_t else "quiet"
            for side, ours, theirs in (("bid", our_bids, want_bids), ("ask", our_asks, want_asks)):
                for level, want in enumerate(theirs):
                    have = ours[level] if level < len(ours) else None
                    if have != want:
                        v.examples.append(
                            Mismatch(kind, t, self._latest[1], side, level, have, want)
                        )
                        return

    def finish(self) -> ValidationResult:
        """Answer rows after the last message never matched one: count them."""
        while self._pending is not None:
            self.result.answer_rows += 1
            self.result.unmatched_answers += 1
            self._pending = next(self._answers, None)
        return self.result


def validate_day(
    parquet_dir: str | Path,
    symbol: str,
    day: str,
    price_unit: float,
    levels: int = 25,
    reset_skip_s: float = 30,
) -> tuple[ReplayResult, ValidationResult]:
    """Replay one day and check it against that day's answer key."""
    checker = AnswerKeyChecker(
        iter_answer_rows(answer_key_path(parquet_dir, symbol, day), price_unit, levels),
        levels=levels,
        reset_skip_us=int(reset_skip_s * 1_000_000),
    )
    rows = iter_book_rows(book_updates_path(parquet_dir, symbol, day), price_unit)
    replay = replay_rows(rows, on_message_end=checker.on_message_end)
    return replay, checker.finish()
