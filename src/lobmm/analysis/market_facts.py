"""Market facts per contract and day (Phase B).

Every function takes plain pandas DataFrames (100 ms book photos from `lobmm sample`,
trades, ticker) and returns plain numbers, so the logic is tested without data files.
The notebook notebooks/01_market_facts.ipynb loads one day at a time and calls these.

Part 1: spread, depth, price moves.
Part 2: trades, activity by hour, resets and gaps, funding, best-price lifetime, feed delay.

Functions that will be pooled over days (by hour, after resets) return sums, not averages;
pool_rates() turns the summed columns into percentages and typical moves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lobmm.book.replay import book_updates_path
from lobmm.book.sample import DAY_US, day_start_us, samples_path

PHOTO_COLUMNS = (
    ["t", "bid_px_0", "ask_px_0"]
    + [f"bid_sz_{i}" for i in range(5)]
    + [f"ask_sz_{i}" for i in range(5)]
    + ["bid_depth_25", "ask_depth_25", "messages", "since_reset_s"]
)


def load_photos(
    interim_dir: str | Path, symbol: str, day: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """One day of 100 ms book photos (only the columns asked for)."""
    path = samples_path(interim_dir, symbol, day)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm sample` for this day")
    return pd.read_parquet(path, columns=columns or PHOTO_COLUMNS)


def _median_both_sides(bid: np.ndarray, ask: np.ndarray) -> float:
    return float(np.nanmedian(np.concatenate([bid, ask])))


def spread_and_depth(photos: pd.DataFrame, tick: float, levels: int = 5) -> dict[str, float]:
    """How wide the spread is, and how much size waits near the best prices.

    Sizes are in coins; "$" values are size x price. Medians use both sides together.
    """
    bid = photos["bid_px_0"].to_numpy()
    ask = photos["ask_px_0"].to_numpy()
    mid = (bid + ask) / 2
    spread = ask - bid
    spread_ticks = np.rint(spread / tick)

    bid_l1 = photos["bid_sz_0"].to_numpy()
    ask_l1 = photos["ask_sz_0"].to_numpy()
    bid_d5 = photos[[f"bid_sz_{i}" for i in range(levels)]].sum(axis=1, min_count=1).to_numpy()
    ask_d5 = photos[[f"ask_sz_{i}" for i in range(levels)]].sum(axis=1, min_count=1).to_numpy()
    bid_d25 = photos["bid_depth_25"].to_numpy()
    ask_d25 = photos["ask_depth_25"].to_numpy()

    return {
        "photos": len(photos),
        "avg_price": float(np.mean(mid)),
        "tick_bp": float(np.mean(tick / mid * 1e4)),
        "spread_1tick_pct": float(100 * np.mean(spread_ticks == 1)),
        "spread_2plus_pct": float(100 * np.mean(spread_ticks >= 2)),
        "spread_mean_ticks": float(np.mean(spread_ticks)),
        "spread_mean_bp": float(np.mean(spread / mid * 1e4)),
        "l1_coins_median": _median_both_sides(bid_l1, ask_l1),
        "l1_usd_median": _median_both_sides(bid_l1 * bid, ask_l1 * ask),
        f"depth{levels}_usd_median": _median_both_sides(bid_d5 * bid, ask_d5 * ask),
        "depth25_usd_median": _median_both_sides(bid_d25 * bid, ask_d25 * ask),
    }


def _on_grid(photos: pd.DataFrame, interval_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Mid price and seconds-since-reset on the full day grid (NaN / -1 where no photo)."""
    t = photos["t"].to_numpy()
    step = interval_ms * 1_000
    day0 = int(t[0]) - int(t[0]) % DAY_US
    k = (t - day0) // step
    n = DAY_US // step
    mid = np.full(n, np.nan)
    mid[k] = (photos["bid_px_0"].to_numpy() + photos["ask_px_0"].to_numpy()) / 2
    since = np.full(n, -1.0)
    since[k] = photos["since_reset_s"].to_numpy()
    return mid, since


def price_moves(
    photos: pd.DataFrame,
    tick: float,
    interval_ms: int = 100,
    horizons_s: tuple[int, ...] = (1, 5, 30),
) -> dict[str, float]:
    """How far the mid moves over each horizon, and whether moves continue or reverse.

    A window from grid time g to g + h is used only if both photos exist and no reset
    happened inside it (seconds since reset at the end >= h), so gaps never count as moves.
    Windows overlap (one starts at every grid time).
    """
    mid, since = _on_grid(photos, interval_ms)
    out: dict[str, float] = {}
    std_ticks = {}
    for h in horizons_s:
        m = int(round(h * 1000 / interval_ms))
        start, end = mid[:-m], mid[m:]
        ok = ~np.isnan(start) & ~np.isnan(end) & (since[m:] >= h)
        move = end[ok] - start[ok]
        ticks = np.round(move / tick, 6)  # drop float noise like 0.9999999999998
        std_ticks[h] = float(np.std(ticks))
        out[f"move_{h}s_std_ticks"] = std_ticks[h]
        out[f"move_{h}s_std_bp"] = float(np.std(move / start[ok] * 1e4))
        out[f"move_{h}s_zero_pct"] = float(100 * np.mean(np.abs(ticks) < 1e-6))
        out[f"move_{h}s_windows"] = int(ok.sum())

    # Continuation or reversal: correlation of back-to-back, non-overlapping 1 s moves.
    m1 = int(round(1000 / interval_ms))
    mid1, since1 = mid[::m1], since[::m1]
    d1 = np.round(np.diff(mid1) / tick, 6)
    ok1 = ~np.isnan(d1) & (since1[1:] >= 1)
    pair = ok1[:-1] & ok1[1:]
    x, y = d1[:-1][pair], d1[1:][pair]
    if len(x) > 2 and x.std() > 0 and y.std() > 0:
        out["move_1s_autocorr"] = float(np.corrcoef(x, y)[0, 1])
    else:
        out["move_1s_autocorr"] = float("nan")

    # Variance ratio: 1 = random walk, < 1 = moves partly reverse, > 1 = moves continue.
    if 1 in std_ticks and std_ticks[1] > 0:
        for h in horizons_s:
            if h > 1:
                out[f"variance_ratio_{h}s"] = std_ticks[h] ** 2 / (h * std_ticks[1] ** 2)
    return out


def day_labels(day: str, cfg: dict) -> dict[str, object]:
    """Weekend / flagged marks for a day, from the config."""
    return {
        "weekend": day in {str(d) for d in cfg["days"].get("weekend", [])},
        "flagged": day in {str(d) for d in cfg["days"].get("flagged", [])},
    }


# ---------------------------------------------------------------- part 2: loading

TRADE_COLUMNS = ["local_timestamp", "timestamp", "side", "price", "amount"]
TICKER_COLUMNS = [
    "local_timestamp",
    "funding_timestamp",
    "funding_rate",
    "index_price",
    "mark_price",
]
_HOUR_US = 3_600_000_000
_EPS = 1e-9


def _raw_path(parquet_dir: str | Path, data_type: str, symbol: str, day: str) -> Path:
    path = Path(parquet_dir) / data_type / symbol / f"{day}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm convert` for this day")
    return path


def load_trades(parquet_dir: str | Path, symbol: str, day: str) -> pd.DataFrame:
    """One day of trades, in time order. `side` is the aggressor: buy = someone took the ask."""
    path = _raw_path(parquet_dir, "trades", symbol, day)
    return pd.read_parquet(path, columns=TRADE_COLUMNS).sort_values("local_timestamp")


def load_ticker(parquet_dir: str | Path, symbol: str, day: str) -> pd.DataFrame:
    """One day of derivative_ticker rows: funding rate, index and mark price."""
    return pd.read_parquet(
        _raw_path(parquet_dir, "derivative_ticker", symbol, day), columns=TICKER_COLUMNS
    )


# ---------------------------------------------------------------- part 2: trades


def trades_with_photo(trades: pd.DataFrame, photos: pd.DataFrame) -> pd.DataFrame:
    """Each trade with the latest photo at or before it (up to 100 ms older than the trade).

    Trades before the first photo, or in a gap with no photo, keep NaN photo columns.
    """
    cols = ["t", "bid_px_0", "ask_px_0", "bid_sz_0", "ask_sz_0", "since_reset_s"]
    return pd.merge_asof(
        trades.sort_values("local_timestamp"),
        photos[cols].sort_values("t"),
        left_on="local_timestamp",
        right_on="t",
        direction="backward",
    )


def _off_quote(m: pd.DataFrame) -> np.ndarray:
    """A buy below the best ask, or a sell above the best bid, in the photo before it."""
    buy = (m["side"] == "buy").to_numpy()
    sell = (m["side"] == "sell").to_numpy()
    price = m["price"].to_numpy()
    return (buy & (price < m["ask_px_0"].to_numpy() - _EPS)) | (
        sell & (price > m["bid_px_0"].to_numpy() + _EPS)
    )


def trade_stats(trades: pd.DataFrame, photos: pd.DataFrame) -> dict[str, float]:
    """How much trading, how big the trades are, and who is the aggressor."""
    amount = trades["amount"].to_numpy()
    price = trades["price"].to_numpy()
    side = trades["side"].to_numpy()
    known = (side == "buy") | (side == "sell")
    buy = side == "buy"

    m = trades_with_photo(trades, photos)
    m = m[m["t"].notna()]
    opposite_best = np.where(m["side"] == "buy", m["ask_sz_0"], m["bid_sz_0"])
    return {
        "trades": len(trades),
        "trades_per_s": len(trades) / 86_400,
        "volume_coins": float(amount.sum()),
        "volume_usd": float((amount * price).sum()),
        "trade_coins_median": float(np.median(amount)) if len(amount) else float("nan"),
        "trade_coins_p99": float(np.quantile(amount, 0.99)) if len(amount) else float("nan"),
        "buy_count_pct": float(100 * buy[known].mean()) if known.any() else float("nan"),
        "buy_volume_pct": float(100 * amount[buy].sum() / amount[known].sum())
        if known.any()
        else float("nan"),
        "bigger_than_best_pct": float(100 * np.mean(m["amount"].to_numpy() > opposite_best)),
        "off_quote_pct": float(100 * np.mean(_off_quote(m))),
    }


# ---------------------------------------------------------------- part 2: pooled sums


def _one_second_moves(photos: pd.DataFrame, tick: float, interval_ms: int):
    """1 s mid moves for every grid start k (NaN where not usable), in bp, plus mid."""
    mid, since = _on_grid(photos, interval_ms)
    m = int(round(1000 / interval_ms))
    start, end = mid[:-m], mid[m:]
    ok = ~np.isnan(start) & ~np.isnan(end) & (since[m:] >= 1)
    bp = np.full(len(mid), np.nan)
    bp[:-m][ok] = (end[ok] - start[ok]) / start[ok] * 1e4
    return bp, since


def by_hour(
    photos: pd.DataFrame, trades: pd.DataFrame, tick: float, interval_ms: int = 100
) -> pd.DataFrame:
    """Sums per UTC hour (0-23) for one day; pool_rates() turns them into rates."""
    t = photos["t"].to_numpy()
    day0 = int(t[0]) - int(t[0]) % DAY_US
    hour = (t - day0) // _HOUR_US
    spread_ticks = np.rint((photos["ask_px_0"] - photos["bid_px_0"]).to_numpy() / tick)
    out = pd.DataFrame(index=pd.RangeIndex(24, name="hour"))
    out["photos"] = np.bincount(hour, minlength=24)[:24]
    out["one_tick"] = np.bincount(hour, weights=spread_ticks == 1, minlength=24)[:24]
    out["messages"] = np.bincount(hour, weights=photos["messages"].to_numpy(), minlength=24)[:24]

    bp, _ = _one_second_moves(photos, tick, interval_ms)
    k_hour = np.arange(len(bp)) * interval_ms * 1_000 // _HOUR_US
    ok = ~np.isnan(bp)
    out["moves"] = np.bincount(k_hour[ok], minlength=24)[:24]
    out["move_sq_bp"] = np.bincount(k_hour[ok], weights=bp[ok] ** 2, minlength=24)[:24]

    th = (trades["local_timestamp"].to_numpy() - day0) // _HOUR_US
    keep = (th >= 0) & (th < 24)
    notional = (trades["price"] * trades["amount"]).to_numpy()
    out["trades"] = np.bincount(th[keep], minlength=24)[:24]
    out["volume_usd"] = np.bincount(th[keep], weights=notional[keep], minlength=24)[:24]
    return out


SINCE_RESET_BUCKETS = (0, 1, 5, 10, 30, 60)


def since_reset_profile(
    photos: pd.DataFrame,
    trades: pd.DataFrame,
    tick: float,
    interval_ms: int = 100,
    buckets: tuple[float, ...] = SINCE_RESET_BUCKETS,
) -> pd.DataFrame:
    """Sums by "seconds since the last reconnect" bucket for one day.

    Buckets below the last edge only count time after a reconnect (any reset after the
    day's first snapshot block); the last bucket ("60 s+") is ordinary time after any reset.
    """
    edges = list(buckets) + [np.inf]
    labels = [f"{a:g}-{b:g} s" for a, b in zip(edges[:-2], edges[1:-1], strict=True)]
    labels.append(f"{edges[-2]:g} s+")

    def bucket_of(since: np.ndarray, last_reset: np.ndarray, first_reset: float) -> np.ndarray:
        b = np.searchsorted(edges, since, side="right") - 1
        after_reconnect = last_reset > first_reset + 1e6  # a later reset than the first one
        b[(since < edges[-2]) & ~after_reconnect] = -1  # start of the day: not a reconnect
        b[since < 0] = -1
        return b

    t = photos["t"].to_numpy()
    since = photos["since_reset_s"].to_numpy().astype(float)
    last_reset = t - since * 1e6
    first_reset = float(last_reset.min())
    b = bucket_of(since, last_reset, first_reset)
    spread_ticks = np.rint((photos["ask_px_0"] - photos["bid_px_0"]).to_numpy() / tick)

    n = len(labels)
    out = pd.DataFrame(index=pd.Index(labels, name="since reset"))
    ok = b >= 0
    out["photos"] = np.bincount(b[ok], minlength=n)
    out["one_tick"] = np.bincount(b[ok], weights=spread_ticks[ok] == 1, minlength=n)

    bp, since_grid = _one_second_moves(photos, tick, interval_ms)
    k = np.arange(len(bp))
    day0 = int(t[0]) - int(t[0]) % DAY_US
    grid_t = day0 + k * interval_ms * 1_000
    usable = ~np.isnan(bp)
    gb = bucket_of(since_grid[usable], grid_t[usable] - since_grid[usable] * 1e6, first_reset)
    good = gb >= 0
    out["moves"] = np.bincount(gb[good], minlength=n)
    out["move_sq_bp"] = np.bincount(gb[good], weights=bp[usable][good] ** 2, minlength=n)

    m = trades_with_photo(trades, photos)
    m = m[m["t"].notna()]
    tb = bucket_of(
        m["since_reset_s"].to_numpy().astype(float),
        m["t"].to_numpy() - m["since_reset_s"].to_numpy() * 1e6,
        first_reset,
    )
    good = tb >= 0
    out["trades"] = np.bincount(tb[good], minlength=n)
    out["off_quote"] = np.bincount(tb[good], weights=_off_quote(m)[good], minlength=n)
    return out


def pool_rates(sums: pd.DataFrame) -> pd.DataFrame:
    """Turn summed columns (from by_hour or since_reset_profile) into rates."""
    out = pd.DataFrame(index=sums.index)
    if "photos" in sums:
        out["photos"] = sums["photos"]
        out["spread_1tick_pct"] = 100 * sums["one_tick"] / sums["photos"]
    if "moves" in sums:
        out["move_1s_rms_bp"] = np.sqrt(sums["move_sq_bp"] / sums["moves"])
    for col in ("messages", "trades", "volume_usd"):
        if col in sums:
            out[col] = sums[col]
    if "off_quote" in sums:
        out["off_quote_pct"] = 100 * sums["off_quote"] / sums["trades"]
    return out


# ---------------------------------------------------------------- part 2: resets, delay


def reset_starts(
    is_snapshot: np.ndarray, local_ts: np.ndarray, prev_snapshot: bool, prev_ts: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Reset times in one batch of book rows, and the silent gap before each (seconds).

    prev_snapshot / prev_ts describe the row just before this batch (False / None at the
    start of the file). The file's own first block has no gap before it (NaN).
    """
    prev_snap = np.concatenate([[prev_snapshot], is_snapshot[:-1]])
    starts = is_snapshot & ~prev_snap
    prev_t = np.concatenate([[-1 if prev_ts is None else prev_ts], local_ts[:-1]]).astype(float)
    gap = (local_ts[starts] - prev_t[starts]) / 1e6
    gap[prev_t[starts] < 0] = np.nan
    return local_ts[starts], gap


class DelayHistogram:
    """Recorder time minus exchange time, collected batch by batch (0.1 ms bins up to 10 s)."""

    def __init__(self, max_ms: float = 10_000, step_ms: float = 0.1) -> None:
        self.step = step_ms
        self.n = int(round(max_ms / step_ms))
        self.counts = np.zeros(self.n + 1, dtype=np.int64)  # last bin: above max_ms
        self.negative = 0
        self.max_ms = float("-inf")

    def add(self, delay_us: np.ndarray) -> None:
        if len(delay_us) == 0:
            return
        ms = delay_us / 1_000
        self.negative += int((ms < 0).sum())
        self.max_ms = max(self.max_ms, float(ms.max()))
        idx = np.minimum((ms[ms >= 0] / self.step).astype(np.int64), self.n)
        self.counts += np.bincount(idx, minlength=self.n + 1)

    def quantile(self, q: float) -> float:
        total = self.counts.sum()
        if total == 0:
            return float("nan")
        i = int(np.searchsorted(np.cumsum(self.counts), q * total))
        return self.max_ms if i >= self.n else (i + 1) * self.step

    def summary(self, prefix: str) -> dict[str, float]:
        total = self.counts.sum() + self.negative
        return {
            f"{prefix}_delay_p50_ms": self.quantile(0.5),
            f"{prefix}_delay_p99_ms": self.quantile(0.99),
            f"{prefix}_delay_max_ms": self.max_ms,
            f"{prefix}_delay_negative_pct": 100 * self.negative / total if total else np.nan,
        }


def book_time_stats(
    parquet_dir: str | Path, symbol: str, day: str, batch_rows: int = 2_000_000
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Reset times with the gap before each, and the feed delay of book updates.

    Streams incremental_book_L2 three columns at a time, so even 60M rows fit in memory.
    """
    import pyarrow.parquet as pq

    path = book_updates_path(parquet_dir, symbol, day)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm convert` for this day")
    hist = DelayHistogram()
    times, gaps = [], []
    prev_snap, prev_ts = False, None
    columns = ["local_timestamp", "timestamp", "is_snapshot"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=columns):
        local_ts = batch.column("local_timestamp").to_numpy()
        snap = batch.column("is_snapshot").to_numpy(zero_copy_only=False)
        hist.add(local_ts - batch.column("timestamp").to_numpy())
        t, g = reset_starts(snap, local_ts, prev_snap, prev_ts)
        times.append(t)
        gaps.append(g)
        prev_snap, prev_ts = bool(snap[-1]), int(local_ts[-1])
    resets = pd.DataFrame({"reset_t": np.concatenate(times), "gap_s": np.concatenate(gaps)})
    return resets, hist.summary("book")


def trade_delay(trades: pd.DataFrame) -> dict[str, float]:
    hist = DelayHistogram()
    hist.add((trades["local_timestamp"] - trades["timestamp"]).to_numpy())
    return hist.summary("trade")


# ---------------------------------------------------------------- part 2: funding


def _to_us(x: np.ndarray) -> np.ndarray:
    """Timestamps in microseconds, whatever unit they came in (s, ms, us or ns)."""
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x) if len(x) else 0
    if med > 1e17:
        return x / 1_000
    if med > 1e14:
        return x
    if med > 1e11:
        return x * 1_000
    return x * 1_000_000


def funding_events(ticker: pd.DataFrame, day: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """The funding rate paid at each funding time during `day` (bp), and mark-index basis.

    The rate paid at time F is the last funding_rate shown for F before F arrives.
    """
    tk = ticker.dropna(subset=["funding_timestamp", "funding_rate"]).sort_values("local_timestamp")
    f_us = _to_us(tk["funding_timestamp"].to_numpy())
    local = tk["local_timestamp"].to_numpy()
    day0 = day_start_us(day)
    rows = []
    for f in np.unique(f_us):
        if not (day0 < f <= day0 + DAY_US):
            continue
        sel = (f_us == f) & (local <= f)
        if sel.any():
            rate = tk["funding_rate"].to_numpy()[sel][-1]
            rows.append({"funding_time_us": int(f), "rate_bp": float(rate * 1e4)})
    events = pd.DataFrame(rows, columns=["funding_time_us", "rate_bp"])

    both = ticker.dropna(subset=["mark_price", "index_price"])
    basis = ((both["mark_price"] - both["index_price"]) / both["index_price"] * 1e4).to_numpy()
    summary = {
        "funding_events": len(events),
        "funding_abs_mean_bp": float(events["rate_bp"].abs().mean()) if len(events) else np.nan,
        "basis_mean_bp": float(np.mean(basis)) if len(basis) else np.nan,
        "basis_abs_p99_bp": float(np.quantile(np.abs(basis), 0.99)) if len(basis) else np.nan,
    }
    return events, summary


# ---------------------------------------------------------------- part 2: best-price lifetime


def best_price_lifetime(photos: pd.DataFrame, interval_ms: int = 100) -> dict[str, float]:
    """How long the best bid / ask stays at the same price, measured on the 100 ms photos.

    Changes that come and go within 100 ms are not seen, so lifetimes are at least 0.1 s.
    Runs are cut at gaps between photos.
    """
    k = ((photos["t"].to_numpy() - int(photos["t"].iloc[0])) // (interval_ms * 1_000)).astype(
        np.int64
    )
    out: dict[str, float] = {}
    for side in ("bid", "ask"):
        px = photos[f"{side}_px_0"].to_numpy()
        new_run = np.r_[True, (px[1:] != px[:-1]) | (k[1:] != k[:-1] + 1)]
        starts = np.flatnonzero(new_run)
        life_s = np.diff(np.r_[starts, len(px)]) * interval_ms / 1_000
        out[f"{side}_life_median_s"] = float(np.median(life_s))
        out[f"{side}_life_mean_s"] = float(np.mean(life_s))
        changes = int(((px[1:] != px[:-1]) & (k[1:] == k[:-1] + 1)).sum())
        out[f"{side}_changes_per_min"] = changes / (len(px) * interval_ms / 60_000)
    return out
