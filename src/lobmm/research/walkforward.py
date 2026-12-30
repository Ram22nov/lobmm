"""Walk-forward: ridge vs LightGBM on days the models have not seen (Phase D, piece D3).

Rules (notebooks/signals_design.md, Q6 and Q8), set before any model was fitted:
- Target y_5s; the features of the Phase D table except l1_size_5min (a scale helper whose
  level moves with the price). One model per contract.
- Fold k (k = 3..11): train on research days 1..k in date order, test on day k + 1. Day k is
  the validation day: models fitted on days 1..k-1 are scored there to pick ridge's penalty
  and LightGBM's number of trees; then both are refit on days 1..k with that setting.
- Fitting rows: every 10th photo (whole seconds), usable, with y_5s. Test rows: every usable
  photo of the test day with y_5s.
- Everything a model learns comes from the rows it is fitted on: the 0.1% and 99.9% clip
  bounds of the features and of the target, the means and the stds. Test targets are never
  clipped.
- Ridge: clipped and standardized features; penalty per row from PENALTIES (alpha = penalty x
  rows, so the grid means the same for 2 or 11 training days), the one with the lowest
  squared error on the validation day. LightGBM: fixed settings, raw features, early stopping
  on the validation day. Baseline: the feature with the largest |mean IC| over the training
  days, put in ticks by a one-feature least-squares fit after the same clip and scale.
- Per test day: IC (Spearman), R2 against predicting no move, hit rate on rows where the mid
  moved. Decision, on SOL: ridge unless LightGBM's IC beats ridge's on at least 7 of the 9
  test days; the chosen model must also beat the baseline on 7 of 9, else S3 uses the feature.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from lobmm.research.ic import feature_names

TARGET = "y_5s"
LEFT_OUT = ("l1_size_5min",)
EVERY = 10  # fitting rows: every 10th photo
CLIP = (0.001, 0.999)
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)  # per training row
FIRST_FOLD = 3  # the first fold trains on 3 days
MIN_WINS = 7  # of the 9 test days
EARLY_STOP = 50
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 1000,
    "random_state": 0,
    "verbose": -1,
}
NULL = {"ic": 0.0, "r2": 0.0, "hit": 0.5}  # what each score would be with no skill


def model_features(rows: pd.DataFrame) -> list[str]:
    """The features the models use: those of the Phase D table, minus LEFT_OUT."""
    return [f for f in feature_names(rows) if f not in LEFT_OUT]


def scoring_rows(rows: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Every usable photo that has the target: the rows a test day is scored on."""
    keep = rows["usable"].to_numpy(dtype=bool) & rows[target].notna().to_numpy()
    return rows.loc[keep].reset_index(drop=True)


def fitting_rows(
    rows: pd.DataFrame, target: str = TARGET, every: int = EVERY, interval_ms: int = 100
) -> pd.DataFrame:
    """Every `every`-th photo of the grid among the test rows: whole seconds by default."""
    kept = scoring_rows(rows, target)
    step_us = every * interval_ms * 1000
    return kept.loc[kept["t"].to_numpy() % step_us == 0].reset_index(drop=True)


def folds(days: Sequence[str], first: int = FIRST_FOLD) -> list[tuple[list[str], str]]:
    """(training days, test day) pairs: train on days 1..k, test on day k + 1."""
    days = list(days)
    if days != sorted(days):
        raise ValueError("days must be in date order")
    return [(days[:k], days[k]) for k in range(first, len(days))]


@dataclass(frozen=True)
class Prep:
    """What ridge and the baseline learn from their fitting rows before the fit itself."""

    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    y_lo: float
    y_hi: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, q: tuple[float, float] = CLIP) -> Prep:
        X = np.asarray(X, dtype=np.float64)
        lo, hi = np.quantile(X, q, axis=0)
        clipped = np.clip(X, lo, hi)
        std = clipped.std(axis=0)
        y_lo, y_hi = np.quantile(np.asarray(y, dtype=np.float64), q)
        return cls(
            lo=lo,
            hi=hi,
            mean=clipped.mean(axis=0),
            std=np.where(std > 0, std, 1.0),  # a constant column becomes 0, not NaN
            y_lo=float(y_lo),
            y_hi=float(y_hi),
        )

    def x(self, X: np.ndarray) -> np.ndarray:
        return (np.clip(np.asarray(X, dtype=np.float64), self.lo, self.hi) - self.mean) / self.std

    def y(self, y: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(y, dtype=np.float64), self.y_lo, self.y_hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "y_lo": self.y_lo,
            "y_hi": self.y_hi,
        }


class Booster(Protocol):
    def tune(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> int: ...

    def fit(self, X: np.ndarray, y: np.ndarray, n_trees: int) -> Any: ...


class LightGBM:
    """Gradient-boosted trees with Q8's fixed settings; the number of trees by early stopping."""

    def __init__(self, params: Mapping[str, Any] | None = None, early_stop: int = EARLY_STOP):
        self.params = dict(LGBM_PARAMS if params is None else params)
        self.early_stop = early_stop

    def tune(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> int:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(**self.params)
        stop = [lgb.early_stopping(self.early_stop, verbose=False)]
        if "eval_X" in inspect.signature(model.fit).parameters:  # LightGBM 4.7 renamed eval_set
            model.fit(X, y, eval_X=X_val, eval_y=y_val, callbacks=stop)
        else:
            model.fit(X, y, eval_set=[(X_val, y_val)], callbacks=stop)
        best = int(model.best_iteration_ or 0)
        return best if best > 0 else int(self.params["n_estimators"])

    def fit(self, X: np.ndarray, y: np.ndarray, n_trees: int) -> Any:
        import lightgbm as lgb

        return lgb.LGBMRegressor(**{**self.params, "n_estimators": int(n_trees)}).fit(X, y)


def fit_ridge(X: np.ndarray, y: np.ndarray, penalty: float) -> Ridge:
    """Ridge with a penalty per row: alpha = penalty x the number of rows."""
    return Ridge(alpha=penalty * len(y)).fit(X, y)


def choose_penalty(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    penalties: Sequence[float] = PENALTIES,
) -> tuple[float, dict[float, float]]:
    """The penalty whose ridge has the lowest mean squared error on the validation rows."""
    errors = {
        float(c): float(np.mean((y_val - fit_ridge(X, y, c).predict(X_val)) ** 2))
        for c in penalties
    }
    return min(errors, key=errors.__getitem__), errors


def best_feature(day_ics: pd.DataFrame, days: Sequence[str], features: Sequence[str]) -> str:
    """The feature with the largest |mean IC| over the given days (columns day, feature, ic)."""
    ics = day_ics[day_ics["day"].isin(list(days)) & day_ics["feature"].isin(list(features))]
    if ics.empty:
        raise ValueError("no ICs for these days and features")
    return str(ics.groupby("feature")["ic"].mean().abs().idxmax())


def stack(
    fit_rows: Mapping[str, pd.DataFrame],
    days: Sequence[str],
    features: Sequence[str],
    target: str = TARGET,
) -> tuple[np.ndarray, np.ndarray]:
    table = pd.concat([fit_rows[d] for d in days], ignore_index=True)
    return table[list(features)].to_numpy(np.float64), table[target].to_numpy(np.float64)


@dataclass
class Models:
    """The three predictors of one fold (or the frozen ones), fitted on the training days."""

    features: list[str]
    penalty: float
    n_trees: int
    prep: Prep
    ridge: Ridge
    trees: Any
    base_feature: str
    base_prep: Prep
    base: LinearRegression
    rows: int

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        j = self.features.index(self.base_feature)
        return {
            "ridge": self.ridge.predict(self.prep.x(X)),
            "lgbm": np.asarray(self.trees.predict(X), dtype=np.float64),
            "baseline": self.base.predict(self.base_prep.x(X[:, [j]])),
        }


def train(
    fit_rows: Mapping[str, pd.DataFrame],
    train_days: Sequence[str],
    features: Sequence[str],
    day_ics: pd.DataFrame,
    booster: Booster,
    target: str = TARGET,
) -> Models:
    """Tune on days 1..k-1 against day k, then refit everything on days 1..k."""
    features, train_days = list(features), list(train_days)
    if len(train_days) < 2:
        raise ValueError("need at least two training days: the last one is the validation day")
    X, y = stack(fit_rows, train_days[:-1], features, target)
    X_val, y_val = stack(fit_rows, train_days[-1:], features, target)
    prep = Prep.fit(X, y)
    penalty, _ = choose_penalty(prep.x(X), prep.y(y), prep.x(X_val), prep.y(y_val))
    n_trees = booster.tune(X, prep.y(y), X_val, prep.y(y_val))

    X, y = stack(fit_rows, train_days, features, target)
    prep = Prep.fit(X, y)
    base_feature = best_feature(day_ics, train_days, features)
    j = features.index(base_feature)
    base_prep = Prep.fit(X[:, [j]], y)
    return Models(
        features=features,
        penalty=penalty,
        n_trees=int(n_trees),
        prep=prep,
        ridge=fit_ridge(prep.x(X), prep.y(y), penalty),
        trees=booster.fit(X, prep.y(y), n_trees),
        base_feature=base_feature,
        base_prep=base_prep,
        base=LinearRegression().fit(base_prep.x(X[:, [j]]), base_prep.y(y)),
        rows=len(y),
    )


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """IC (Spearman), R2 against predicting no move, hit rate on the rows where y moved."""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = pd.Series(pred).rank().corr(pd.Series(y).rank())
    total = float(np.sum(y**2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / total if total > 0 else math.nan
    moved = y != 0
    hit = float(np.mean(np.sign(pred[moved]) == np.sign(y[moved]))) if moved.any() else math.nan
    return {"ic": float(ic), "r2": r2, "hit": hit}


def run_fold(
    fit_rows: Mapping[str, pd.DataFrame],
    test: pd.DataFrame,
    train_days: Sequence[str],
    test_day: str,
    features: Sequence[str],
    day_ics: pd.DataFrame,
    booster: Booster,
    target: str = TARGET,
) -> tuple[pd.DataFrame, pd.DataFrame, Models]:
    """One fold: the scores per model, the test day's predictions, and the fitted models."""
    if test_day in train_days:
        raise ValueError("the test day cannot be a training day")
    models = train(fit_rows, train_days, features, day_ics, booster, target)
    y = test[target].to_numpy(np.float64)
    preds = models.predict(test[models.features].to_numpy(np.float64))
    table = pd.DataFrame(
        [{"test_day": test_day, "model": m, **scores(y, p)} for m, p in preds.items()]
    )
    out = pd.DataFrame({"t": test["t"].to_numpy(), target: y.astype(np.float32)})
    for name, p in preds.items():
        out[name] = p.astype(np.float32)
    return table, out, models


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """Per model: the mean of each score over the test days, and its t against no skill."""
    out = []
    for model, g in table.groupby("model", sort=False):
        row: dict[str, Any] = {"model": model, "test days": len(g)}
        for name, null in NULL.items():
            v = g[name].dropna()
            mean, std = float(v.mean()), float(v.std(ddof=1))
            row[name] = mean
            row[f"{name} t"] = (
                (mean - null) / (std / math.sqrt(len(v))) if len(v) > 1 and std > 0 else math.nan
            )
        out.append(row)
    return pd.DataFrame(out)


def wins(table: pd.DataFrame, a: str, b: str, score: str = "ic") -> int:
    """On how many test days model a's score is above model b's."""
    w = table.pivot(index="test_day", columns="model", values=score)
    return int((w[a] > w[b]).sum())


def decide(table: pd.DataFrame, min_wins: int = MIN_WINS) -> dict[str, Any]:
    """Q8's rule: ridge unless LightGBM wins clearly; the winner must beat the baseline too."""
    lgbm = wins(table, "lgbm", "ridge")
    chosen = "lgbm" if lgbm >= min_wins else "ridge"
    base = wins(table, chosen, "baseline")
    return {
        "test_days": int(table["test_day"].nunique()),
        "lgbm_beats_ridge": lgbm,
        "chosen": chosen,
        "chosen_beats_baseline": base,
        "s3": chosen if base >= min_wins else "baseline",
    }


def describe(models: Models) -> dict[str, Any]:
    """The fitted models as plain numbers (LightGBM's trees are saved to their own file)."""
    return {
        "features": models.features,
        "fit_rows": models.rows,
        "ridge": {
            "penalty_per_row": models.penalty,
            "coef": [float(c) for c in models.ridge.coef_],
            "intercept": float(models.ridge.intercept_),
            "prep": models.prep.to_dict(),
        },
        "lgbm": {"n_trees": models.n_trees},
        "baseline": {
            "feature": models.base_feature,
            "coef": float(models.base.coef_[0]),
            "intercept": float(models.base.intercept_),
            "prep": models.base_prep.to_dict(),
        },
    }
