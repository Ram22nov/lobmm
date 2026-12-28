"""Sanity checks on the Phase D table (notebooks/02_features_check.ipynb).

Not research: these check that the features came out as designed, on the real research days.
- coverage: how many rows are usable, and whether usable rows have every feature and target.
- bounds: values that must stay inside fixed limits (imbalances in [-1, 1], a spread above 0,
  ...).
- spread_facts: how often the spread is below one tick. SOL has a few resting orders at
  3-decimal prices (LOG, 2026-12-21: likely old orders, off the 0.01 tick); when one is the
  best price the spread can be half a tick. Allowed, but counted.
- past_equals_future: ret_h at g + h must equal y_h at g, NaN together (both are the mid move
  over the same window).
- same_window: OFI and trade flow against the mid move over the SAME window (not a forecast).
  Buying pressure moves the price up while it happens, so both correlations must be positive;
  a negative one would mean a sign error.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

TARGET_PREFIX = "y_"


def feature_names(rows: pd.DataFrame) -> list[str]:
    return [c for c in rows.columns if c not in ("t", "usable") and not c.startswith(TARGET_PREFIX)]


def target_names(rows: pd.DataFrame) -> list[str]:
    return [c for c in rows.columns if c.startswith(TARGET_PREFIX)]


def coverage(rows: pd.DataFrame) -> dict[str, float]:
    """Rows, % usable, and % of usable rows with every feature and with each target."""
    usable = rows["usable"].to_numpy(dtype=bool)
    out: dict[str, float] = {"rows": float(len(rows)), "usable_pct": 100 * usable.mean()}
    u = rows[usable]
    out["all_features_pct"] = 100 * u[feature_names(rows)].notna().all(axis=1).mean()
    for y in target_names(rows):
        out[f"{y}_pct"] = 100 * u[y].notna().mean()
    return out


# column prefix -> (lowest allowed, highest allowed); checked on non-NaN values only
LIMITS = {
    "imb_": (-1.0, 1.0),
    "tflow_": (-1.0, 1.0),
    "tvol_": (0.0, np.inf),
    "l1_size_5min": (0.0, np.inf),
    "mid_changes_": (0.0, 300.0),
}


def bounds(rows: pd.DataFrame) -> dict[str, bool]:
    """True for each limited column whose values all stay inside their limits."""
    out = {}
    for name in feature_names(rows):
        for prefix, (low, high) in LIMITS.items():
            if name.startswith(prefix):
                v = rows[name].dropna().to_numpy()
                out[name] = bool(np.all((v >= low) & (v <= high)))
    if "spread_ticks" in rows:
        spread = rows["spread_ticks"].dropna()
        out["spread_above_0"] = bool((spread > 0).all())  # never crossed or locked
    if "micro_ticks" in rows and "spread_ticks" in rows:
        ok = rows["micro_ticks"].notna()
        half = rows.loc[ok, "spread_ticks"] / 2 + 1e-9
        out["micro_within_half_spread"] = bool((rows.loc[ok, "micro_ticks"].abs() <= half).all())
    return out


def spread_facts(rows: pd.DataFrame) -> dict[str, float]:
    """% of rows with a spread below one tick (off-tick resting prices), and the smallest spread."""
    spread = rows["spread_ticks"].dropna()
    return {
        "subtick_spread_pct": 100 * float((spread < 1).mean()),
        "subtick_rows": float((spread < 1).sum()),
        "min_spread_ticks": float(spread.min()),
    }


def past_equals_future(
    rows: pd.DataFrame, horizons_s: Sequence[float] = (1, 5, 30)
) -> dict[str, float]:
    """For each h: pairs (g, g + h) with both photos, and how many have ret_h != y_h (NaN too)."""
    out: dict[str, float] = {}
    for h in horizons_s:
        y, ret = f"y_{h:g}s", f"ret_{h:g}s"
        later = rows[["t", ret]].assign(t=rows["t"] - round(h * 1_000_000))
        both = rows[["t", y]].merge(later, on="t")
        nan_differs = both[y].isna() != both[ret].isna()
        have = both[y].notna() & both[ret].notna()
        out[f"pairs_{h:g}s"] = float(len(both))
        out[f"mismatch_{h:g}s"] = float(
            nan_differs.sum() + (both.loc[have, y] != both.loc[have, ret]).sum()
        )
    return out


def same_window(rows: pd.DataFrame, windows_s: Sequence[float] = (1, 5, 30)) -> dict[str, float]:
    """Correlation over usable rows of OFI and trade flow with the same window's mid move."""
    u = rows[rows["usable"].to_numpy(dtype=bool)]
    out = {}
    for w in windows_s:
        move = u[f"ret_{w:g}s"]
        for name in (f"ofi_{w:g}s", f"tflow_{w:g}s"):
            if name in u:
                out[f"corr({name}, ret_{w:g}s)"] = float(u[name].corr(move))
    return out
