"""One table per contract and day for Phase D: features, usable and targets for every photo.

Features come from src/lobmm/features (known at grid time g), targets from
src/lobmm/research/targets.py (what happens after g). This module is where the two meet:
feature code never imports target code (notebooks/features_design.md, Q2).

`lobmm features` saves it as data/interim/features/<SYMBOL>/<day>.parquet, one row per photo:
    t | book features (spread ... ofi_30s) | trade features (tflow, tvol) | usable | y_1s ... y_30s
Phase D uses a row for horizon h when usable is True and y_h is not NaN.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from lobmm.book.sample import samples_path
from lobmm.features.book import book_features
from lobmm.features.trades import trade_features
from lobmm.research.targets import make_targets

TRADE_COLUMNS = ["local_timestamp", "side", "amount"]


def features_path(interim_dir: str | Path, symbol: str, day: str) -> Path:
    """data/interim/features/<SYMBOL>/<YYYY-MM-DD>.parquet"""
    return Path(interim_dir) / "features" / symbol / f"{day}.parquet"


def build_rows(
    photos: pd.DataFrame,
    trades: pd.DataFrame,
    tick: float,
    horizons_s: Sequence[float] = (1, 5, 30),
    interval_ms: int = 100,
    reset_skip_s: float = 60.0,
) -> pd.DataFrame:
    """Features, usable and targets for every photo of one day, in the photos' order."""
    book = book_features(photos, tick, horizons_s, interval_ms)
    flow = trade_features(trades, photos, book["l1_size_5min"].to_numpy(), horizons_s, interval_ms)
    targets = make_targets(photos, tick, horizons_s, interval_ms, reset_skip_s)
    for part in (flow, targets):
        if not np.array_equal(part["t"].to_numpy(), book["t"].to_numpy()):
            raise AssertionError("features and targets must cover the same photos in order")
    y_columns = [c for c in targets.columns if c not in ("t", "usable")]
    return pd.concat(
        [book, flow.drop(columns="t"), targets[["usable", *y_columns]]], axis=1
    ).reset_index(drop=True)


def _read_parquet(path: Path, what_to_run: str, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run lobmm {what_to_run}` for this day")
    return pd.read_parquet(path, columns=columns)


def features_day(
    parquet_dir: str | Path,
    interim_dir: str | Path,
    symbol: str,
    day: str,
    tick: float,
    horizons_s: Sequence[float] = (1, 5, 30),
    interval_ms: int = 100,
    reset_skip_s: float = 60.0,
) -> tuple[pd.DataFrame, Path]:
    """Build one day's table from the saved photos and the trades, and save it to Parquet."""
    photos = _read_parquet(samples_path(interim_dir, symbol, day), "sample")
    trades = _read_parquet(
        Path(parquet_dir) / "trades" / symbol / f"{day}.parquet", "convert", TRADE_COLUMNS
    )
    rows = build_rows(photos, trades, tick, horizons_s, interval_ms, reset_skip_s)

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = features_path(interim_dir, symbol, day)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(rows, preserve_index=False), tmp, compression="zstd")
    tmp.replace(out)
    return rows, out
