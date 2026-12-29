"""Information coefficients: how well each feature at g ranks the next move (Phase D, piece D1).

Rules (notebooks/signals_design.md):
- IC = Spearman rank correlation between a feature at g and y_h, over the rows where usable is
  True and y_h is not NaN. Ranks, not raw values: fat tails (OFI, tvol) would dominate a plain
  correlation, and y_1s is exactly 0 in 27-90% of 1 s windows (ties get the average rank).
- One IC per contract and day. Rows are 100 ms apart and windows overlap (y_30s at two
  neighbouring rows shares 29.9 of its 30 seconds), so a day is one observation: the mean, the
  spread and t = mean / (std / sqrt(days)) are taken across days, never across rows.
- Set before looking at any result: a feature predicts a horizon when |t| >= 3 and its IC has
  the mean's sign on at least 10 of the 12 research days.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from lobmm.research.targets import target_column

MIN_T = 3.0
MIN_SAME_SIGN_SHARE = 10 / 12


def feature_names(rows: pd.DataFrame) -> list[str]:
    """The feature columns of a Phase D table: everything except t, usable and the targets."""
    return [c for c in rows.columns if c not in ("t", "usable") and not c.startswith("y_")]


def day_ic(
    rows: pd.DataFrame,
    horizons_s: Sequence[float] = (1, 5, 30),
    features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """One day's IC for every feature and horizon. Columns: feature, horizon_s, ic, rows."""
    names = list(features) if features is not None else feature_names(rows)
    out = []
    for h in horizons_s:
        y = target_column(h)
        keep = rows["usable"].to_numpy(dtype=bool) & rows[y].notna().to_numpy()
        table = rows.loc[keep, [*names, y]]
        ranks = table.rank()  # average rank for ties; NaN stays NaN
        for name in names:
            have = table[name].notna().to_numpy()
            n = int(have.sum())
            with np.errstate(invalid="ignore", divide="ignore"):  # a constant column gives NaN
                if n < 3:
                    ic = np.nan
                elif have.all():
                    ic = ranks[name].corr(ranks[y])
                else:  # rank the target again on the rows this feature has
                    ic = table.loc[have, [name, y]].corr(method="spearman").iloc[0, 1]
            out.append({"feature": name, "horizon_s": h, "ic": float(ic), "rows": n})
    return pd.DataFrame(out)


def summarize(per_day: pd.DataFrame, by: Sequence[str] = ("feature", "horizon_s")) -> pd.DataFrame:
    """Across days: mean IC, its spread, the t-stat, how many days agree in sign, and the verdict.

    per_day: one row per day with an `ic` column and the `by` columns (as day_ic gives, plus a
    day column). A NaN IC (a feature that did not move that day) does not count as a day.
    """
    keys = list(by)
    ok = per_day.dropna(subset=["ic"])
    g = ok.groupby(keys)["ic"]
    out = pd.DataFrame({"mean_ic": g.mean(), "std_ic": g.std(ddof=1), "days": g.count()})
    out["t"] = out["mean_ic"] / (out["std_ic"] / np.sqrt(out["days"]))
    mean_sign = np.sign(ok.groupby(keys)["ic"].transform("mean"))
    agree = (np.sign(ok["ic"]) == mean_sign) & (mean_sign != 0)
    out["same_sign_days"] = agree.groupby([ok[k] for k in keys]).sum().astype(int)
    need = out["days"].map(lambda d: math.ceil(MIN_SAME_SIGN_SHARE * d - 1e-9))
    out["predicts"] = (out["t"].abs() >= MIN_T) & (out["same_sign_days"] >= need)
    return out.reset_index()
