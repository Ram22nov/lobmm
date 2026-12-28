"""Photograph the rebuilt book on a fixed clock (every 100 ms) for one day.

The book changes at irregular moments (~30 times a second for SOL). Questions like "how far
does the mid move in 1 s?" and every feature and target later need the book at fixed times,
so the replay hook takes a photo at each grid time g = 00:00:00.0, 00:00:00.1, ...

Rules (agreed 2026-12-22):
- The photo at g shows the book after the last message with time <= g. Never a later one:
  at time g the next message has not arrived yet, so using it would leak the future.
- The book after a message at time t is the book for every grid time t <= g < t_next.
  Most messages cover no grid time (they arrive faster than 10 a second); a message
  followed by a quiet spell covers several.
- No photo before the first message of the day (there is no book yet).
- No photo in the gap before a reset (the recorder was disconnected and the book is stale).
  We only know it was a gap because the next message starts a snapshot block; that is used
  to drop photos, never as information inside them.
- After the last message, its book holds until 23:59:59.9.

Each photo (one row) holds: grid time, the top `levels` prices and sizes per side, the total
size in the top `depth_levels` per side, how many messages ended since the previous photo,
milliseconds since the book last changed, seconds since the last reset, and the order-flow
imbalance of the messages in (g - 100 ms, g] (`ofi`, counted by book/ofi.py in the same replay).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lobmm.book.replay import (
    ReplayResult,
    Row,
    book_updates_path,
    iter_book_rows,
    replay_rows,
)

DAY_US = 86_400_000_000


def day_start_us(day: str) -> int:
    """Midnight UTC of `day` in microseconds since 1970."""
    midnight = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC)
    return int(midnight.timestamp()) * 1_000_000


def samples_path(interim_dir: str | Path, symbol: str, day: str) -> Path:
    """data/interim/samples/<SYMBOL>/<YYYY-MM-DD>.parquet"""
    return Path(interim_dir) / "samples" / symbol / f"{day}.parquet"


@dataclass
class SampleStats:
    grid_times: int  # grid times in the day
    photos: int  # rows written
    before_first: int  # grid times before the first message
    in_gaps: int  # grid times dropped in the gaps before resets
    no_ofi: int = 0  # messages with no fair "before" for OFI (= resets if every block is 1 message)


class BookSampler:
    """Plug into replay_rows(on_message_end=...), then call finish()."""

    def __init__(
        self,
        start_us: int,
        interval_us: int = 100_000,
        span_us: int = DAY_US,
        levels: int = 5,
        depth_levels: int = 25,
    ) -> None:
        self.start = start_us
        self.interval = interval_us
        self.n_grid = span_us // interval_us
        self.levels = levels
        self.depth_levels = depth_levels
        self._pending_messages = 0  # messages ended since the last photo
        self._first_grid_covered: int | None = None
        self._gap_grid = 0
        # One record per message that covers grid times: first grid index, how many, values.
        # Each record covers at least one grid time, so there are at most n_grid of them:
        # a fixed numpy buffer (~190 MB a day) instead of millions of Python objects.
        self._columns = 5 + 4 * levels + 2
        self._buf = np.empty((self.n_grid, self._columns), dtype=np.float64)
        self._n_records = 0

    def _grid_index_at_or_after(self, t: int) -> int:
        """Index of the first grid time >= t (can be < 0 or > n_grid)."""
        return -((self.start - t) // self.interval)

    def on_message_end(
        self,
        res: ReplayResult,
        t: int,
        last_seq: int,
        next_t: int | None,
        next_starts_block: bool,
    ) -> None:
        self._pending_messages += 1
        k0 = max(self._grid_index_at_or_after(t), 0)
        k1 = self.n_grid if next_t is None else self._grid_index_at_or_after(next_t)
        k1 = min(k1, self.n_grid)
        if k1 <= k0:
            return  # this book was replaced before the next grid time
        if self._first_grid_covered is None:
            self._first_grid_covered = k0
        if next_starts_block:
            self._gap_grid += k1 - k0  # recorder was disconnected: no photos
            return

        bids, asks = res.book.top(self.depth_levels)
        pad = [(-1, np.nan)] * self.levels
        b = (bids[: self.levels] + pad)[: self.levels]
        a = (asks[: self.levels] + pad)[: self.levels]
        self._buf[self._n_records] = (
            k0,
            k1 - k0,
            t,
            res.reset_times[-1] if res.reset_times else t,
            self._pending_messages,
            *[p for p, _ in b],
            *[s for _, s in b],
            *[p for p, _ in a],
            *[s for _, s in a],
            sum(s for _, s in bids),
            sum(s for _, s in asks),
        )
        self._n_records += 1
        self._pending_messages = 0

    def finish(self, price_unit: float) -> tuple[dict[str, np.ndarray], SampleStats]:
        """Expand the records into one row per photo. Prices become currency (units * unit)."""
        L = self.levels
        names = (
            ["k0", "count", "last_msg_t", "last_reset_t", "messages"]
            + [f"bid_px_{i}" for i in range(L)]
            + [f"bid_sz_{i}" for i in range(L)]
            + [f"ask_px_{i}" for i in range(L)]
            + [f"ask_sz_{i}" for i in range(L)]
            + [f"bid_depth_{self.depth_levels}", f"ask_depth_{self.depth_levels}"]
        )
        rec = self._buf[: self._n_records]
        col = {name: rec[:, j] for j, name in enumerate(names)}
        count = col["count"].astype(np.int64)
        starts = col["k0"].astype(np.int64)

        # grid index of every photo: each record covers starts[r] .. starts[r] + count[r] - 1
        offsets = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        k = np.repeat(starts, count) + offsets
        g = self.start + k * self.interval
        first_of_record = offsets == 0

        out: dict[str, np.ndarray] = {"t": g.astype(np.int64)}
        for side in ("bid", "ask"):
            for i in range(L):
                units = np.repeat(col[f"{side}_px_{i}"], count)
                px = np.where(units < 0, np.nan, np.round(units * price_unit, 10))
                out[f"{side}_px_{i}"] = px
                out[f"{side}_sz_{i}"] = np.repeat(col[f"{side}_sz_{i}"], count)
        for side in ("bid", "ask"):
            name = f"{side}_depth_{self.depth_levels}"
            out[name] = np.repeat(col[name], count)
        out["messages"] = np.where(first_of_record, np.repeat(col["messages"], count), 0).astype(
            np.int32
        )
        out["book_age_ms"] = ((g - np.repeat(col["last_msg_t"], count)) / 1_000).astype(np.float32)
        out["since_reset_s"] = ((g - np.repeat(col["last_reset_t"], count)) / 1e6).astype(
            np.float32
        )

        before = self._first_grid_covered if self._first_grid_covered is not None else self.n_grid
        stats = SampleStats(self.n_grid, int(count.sum()), int(before), self._gap_grid)
        return out, stats


def photograph_rows(
    rows: Iterable[Row],
    start_us: int,
    price_unit: float,
    interval_ms: int = 100,
    levels: int = 5,
    depth_levels: int = 25,
    span_us: int = DAY_US,
) -> tuple[ReplayResult, dict[str, np.ndarray], SampleStats]:
    """Replay the rows once with two hooks: the photos and the OFI counter. Nothing is saved."""
    from lobmm.book.ofi import OfiCounter

    interval_us = interval_ms * 1_000
    sampler = BookSampler(start_us, interval_us, span_us, levels, depth_levels)
    flow = OfiCounter(start_us, interval_us, span_us)

    def on_message_end(res, t, last_seq, next_t, next_starts_block) -> None:
        sampler.on_message_end(res, t, last_seq, next_t, next_starts_block)
        flow.on_message_end(res, t, last_seq, next_t, next_starts_block)

    replay = replay_rows(rows, on_message_end=on_message_end)
    columns, stats = sampler.finish(price_unit)
    columns["ofi"] = flow.at_photos(columns["t"])
    stats.no_ofi = flow.no_before
    return replay, columns, stats


def sample_day(
    parquet_dir: str | Path,
    interim_dir: str | Path,
    symbol: str,
    day: str,
    price_unit: float,
    interval_ms: int = 100,
    levels: int = 5,
    depth_levels: int = 25,
) -> tuple[ReplayResult, SampleStats, Path]:
    """Replay one day, photograph the book every interval_ms and save the photos to Parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = iter_book_rows(book_updates_path(parquet_dir, symbol, day), price_unit)
    replay, columns, stats = photograph_rows(
        rows, day_start_us(day), price_unit, interval_ms, levels, depth_levels
    )

    out = samples_path(interim_dir, symbol, day)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pq.write_table(pa.table(columns), tmp, compression="zstd")
    tmp.replace(out)
    return replay, stats, out
