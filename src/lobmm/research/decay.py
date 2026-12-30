"""The decay curve and the ticks table (Phase D, piece D2).

Rules (notebooks/signals_design.md, Q7):
- Targets at sampling.decay_horizons_s (1, 2, 5, 10, 30, 60 s) come from the photos through the
  same make_targets as Phase C; the saved table only holds 1, 5 and 30 s. A row counts for
  horizon h when usable is True and y_h is not NaN, as in D1.
- The IC per feature, horizon and day is D1's day_ic, summarized across days the same way.
- Half-life: the first horizon at which the mean IC falls below half its value at the shortest
  horizon; inf ("> 60 s") if it never does. Only meaningful for features that pass the D1 rule
  at the shortest horizon.
- Ticks table: imb_1 cut into 10 equal bins over [-1, 1]. A value on an edge goes to the bin
  above it, and exactly +1 joins the top bin. The ratio is rounded to 9 decimals before the
  floor, since in floating point (-0.8 + 1) / 0.2 is 0.9999999999999998. Per day: the mean y_h
  of the kept rows in each bin, NaN (never 0) for a bin with no rows. Across days: the mean of
  the day means, one vote per day, so busy days do not outvote quiet ones.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lobmm.research.targets import make_targets, target_column


def with_targets(
    rows: pd.DataFrame,
    photos: pd.DataFrame,
    tick: float,
    horizons_s: Sequence[float],
    interval_ms: int = 100,
    reset_skip_s: float = 60.0,
) -> pd.DataFrame:
    """The day's table with its targets replaced by y at the given horizons, from the photos."""
    y = make_targets(photos, tick, horizons_s, interval_ms, reset_skip_s)
    if not np.array_equal(y["t"].to_numpy(), rows["t"].to_numpy()):
        raise ValueError("the photos and the table must have the same rows in the same order")
    if not np.array_equal(y["usable"].to_numpy(), rows["usable"].to_numpy()):
        raise ValueError("usable differs: was the table built with another reset_skip_s?")
    kept = rows[[c for c in rows.columns if not c.startswith("y_")]].reset_index(drop=True)
    return pd.concat([kept, y.drop(columns=["t", "usable"]).reset_index(drop=True)], axis=1)


def bin_index(x, bins: int = 10, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    """Equal bins over [low, high], numbered 0 .. bins - 1; edges go up, high joins the top bin.

    NaN gets -1.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        scaled = np.floor(np.round((x - low) / (high - low) * bins, 9))
    return np.where(np.isnan(x), -1, np.clip(scaled, 0, bins - 1)).astype(np.int64)


def bin_labels(bins: int = 10, low: float = -1.0, high: float = 1.0) -> list[str]:
    edges = np.linspace(low, high, bins + 1)
    return [
        f"[{a:+.1f}, {b:+.1f}{']' if i == bins - 1 else ')'}"
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True))
    ]


def day_bin_moves(
    rows: pd.DataFrame,
    horizons_s: Sequence[float],
    feature: str = "imb_1",
    bins: int = 10,
) -> pd.DataFrame:
    """One day: the mean y_h of the kept rows in each bin of a feature.

    Columns: bin, horizon_s, move, rows.
    """
    b = bin_index(rows[feature].to_numpy(), bins)
    usable = rows["usable"].to_numpy(dtype=bool)
    out = []
    for h in horizons_s:
        y = rows[target_column(h)].to_numpy(dtype=np.float64)
        keep = usable & ~np.isnan(y) & (b >= 0)
        counts = np.bincount(b[keep], minlength=bins)
        sums = np.bincount(b[keep], weights=y[keep], minlength=bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            move = np.where(counts > 0, sums / counts, np.nan)
        out += [
            {"bin": i, "horizon_s": h, "move": float(move[i]), "rows": int(counts[i])}
            for i in range(bins)
        ]
    return pd.DataFrame(out)


def mean_over_days(
    per_day: pd.DataFrame, value: str = "move", by: Sequence[str] = ("bin", "horizon_s")
) -> pd.DataFrame:
    """The mean over days of a per-day value, one vote per day; NaN days are left out."""
    g = per_day.dropna(subset=[value]).groupby(list(by))[value]
    return pd.DataFrame({value: g.mean(), "days": g.count()}).reset_index()


def half_life(curve: pd.Series) -> float:
    """First horizon where the mean IC is below half its value at the shortest horizon.

    curve: mean IC indexed by horizon (seconds). inf if it never falls that far within the
    horizons given; NaN if the IC at the shortest horizon is 0 or NaN.
    """
    curve = curve.sort_index()
    base = curve.iloc[0]
    if not np.isfinite(base) or base == 0:
        return float("nan")
    below = curve.index[(curve / base) < 0.5]
    return float(below[0]) if len(below) else float("inf")
