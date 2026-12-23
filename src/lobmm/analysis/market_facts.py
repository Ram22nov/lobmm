"""Market facts per contract and day (Phase B).

Every function takes plain pandas DataFrames (100 ms book photos from `lobmm sample`,
trades, ticker) and returns plain numbers, so the logic is tested without data files.
The notebook notebooks/01_market_facts.ipynb loads one day at a time and calls these.

Part 1: spread, depth, price moves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lobmm.book.sample import DAY_US, samples_path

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
