"""Tests for the walk-forward of Phase D, piece D3 (src/lobmm/research/walkforward.py)."""

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from lobmm.book.sample import day_start_us
from lobmm.research.ic import day_ic
from lobmm.research.walkforward import (
    LGBM_PARAMS,
    LightGBM,
    Prep,
    best_feature,
    choose_penalty,
    compare,
    decide,
    describe,
    fit_ridge,
    fitting_rows,
    folds,
    model_features,
    run_fold,
    scores,
    scoring_rows,
    train,
)

DAYS = [f"2026-{m:02d}-01" for m in range(1, 13)]
FEATS = ["imb_1", "ofi_1s", "noise"]


def make_rows(day: str, seed: int, n: int = 3000, beta: float = 2.0) -> pd.DataFrame:
    """A small Phase D table: y_5s leans on imb_1 and ofi_1s; noise is noise."""
    rng = np.random.default_rng(seed)
    imb = rng.uniform(-1, 1, n)
    ofi = rng.normal(0, 1, n)
    y = beta * imb + 0.5 * ofi + rng.normal(0, 1, n)
    y[100:110] = np.nan
    usable = np.ones(n, dtype=bool)
    usable[:50] = False
    return pd.DataFrame(
        {
            "t": day_start_us(day) + 100_000 * np.arange(n, dtype=np.int64),
            "imb_1": imb,
            "ofi_1s": ofi,
            "noise": rng.normal(0, 1, n),
            "l1_size_5min": rng.uniform(100, 200, n),
            "usable": usable,
            "y_1s": y / 2,
            "y_5s": y,
            "y_30s": 2 * y,
        }
    )


class FakeBooster:
    """Stands in for LightGBM: a straight line, plus a record of what it was given."""

    def __init__(self):
        self.calls = []

    def tune(self, X, y, X_val, y_val):
        self.calls.append(("tune", X.copy(), y.copy(), X_val.copy(), y_val.copy()))
        return 7

    def fit(self, X, y, n_trees):
        self.calls.append(("fit", X.copy(), y.copy(), n_trees))
        return LinearRegression().fit(X, y)


@pytest.fixture(scope="module")
def days_data():
    tables = {d: make_rows(d, i) for i, d in enumerate(DAYS)}
    fit = {d: fitting_rows(r) for d, r in tables.items()}
    ics = pd.concat([day_ic(r, (5,), FEATS).assign(day=d) for d, r in tables.items()])
    return tables, fit, ics


def test_model_features_leave_out_the_scale_helper():
    assert model_features(make_rows(DAYS[0], 0)) == FEATS


def test_test_rows_and_fitting_rows():
    rows = make_rows(DAYS[0], 0)
    test = scoring_rows(rows)
    assert len(test) == 3000 - 50 - 10  # unusable rows and missing targets are out
    fit = fitting_rows(rows)
    assert (fit["t"] % 1_000_000 == 0).all()  # whole seconds: every 10th photo
    assert len(fit) == 300 - 5 - 1  # photos 0, 10, 20, 30, 40 unusable; photo 100 has no y
    assert fit["usable"].all() and fit["y_5s"].notna().all()


def test_folds():
    f = folds(DAYS)
    assert len(f) == 9
    assert f[0] == (DAYS[:3], DAYS[3]) and f[-1] == (DAYS[:11], DAYS[11])
    assert all(max(train_days) < test_day for train_days, test_day in f)
    with pytest.raises(ValueError, match="date order"):
        folds(DAYS[::-1])


def test_prep_learns_everything_from_its_own_rows():
    x0 = np.arange(1000.0) ** 2  # skewed: clipping the top moves the mean and the std
    X = np.column_stack([x0, np.ones(1000)])
    y = np.arange(1000.0) - 500
    p = Prep.fit(X, y)
    assert p.lo[0] == pytest.approx(np.quantile(x0, 0.001))
    assert p.hi[0] == pytest.approx(np.quantile(x0, 0.999))
    far = p.x(np.array([[5e6, 1.0], [-5e6, 1.0]]))
    assert far[0, 0] == pytest.approx((p.hi[0] - p.mean[0]) / p.std[0])  # clipped, then scaled
    assert far[1, 0] == pytest.approx((p.lo[0] - p.mean[0]) / p.std[0])
    assert (p.x(X)[:, 1] == 0).all()  # a constant column becomes 0, not NaN
    assert p.y(np.array([-1e6, 0.0, 1e6])).tolist() == [p.y_lo, 0.0, p.y_hi]
    assert p.x(X)[:, 0].mean() == pytest.approx(0, abs=1e-9)  # the training rows: mean 0
    assert p.x(X)[:, 0].std() == pytest.approx(1.0)  # and std 1, after clipping


def test_ridge_penalty_is_per_row():
    X = np.random.default_rng(0).normal(size=(500, 2))
    assert fit_ridge(X, X[:, 0], 0.5).alpha == 250.0


def test_choose_penalty_follows_the_validation_error():
    rng = np.random.default_rng(1)
    X, X_val = rng.normal(size=(2000, 3)), rng.normal(size=(2000, 3))
    w = np.array([1.0, -2.0, 0.5])
    best, errors = choose_penalty(X, X @ w, X_val, X_val @ w)
    assert best == 0.001 and len(errors) == 5  # a clean signal wants almost no penalty
    X, X_val = rng.normal(size=(60, 30)), rng.normal(size=(2000, 30))
    best, _ = choose_penalty(X, rng.normal(size=60), X_val, rng.normal(size=2000))
    assert best == 10.0  # pure noise: shrink as hard as the grid allows


def test_best_feature_only_looks_at_the_days_given():
    ics = pd.DataFrame(
        [
            {"day": d, "feature": f, "ic": v}
            for d, vals in {
                "d1": {"a": 0.2, "b": 0.1, "c": -0.1, "x": 0.9},
                "d2": {"a": 0.2, "b": 0.1, "c": -0.1, "x": 0.9},
                "d3": {"a": 0.2, "b": 0.1, "c": -0.1, "x": 0.9},
                "d4": {"a": 0.0, "b": 0.9, "c": -0.1, "x": 0.9},
            }.items()
            for f, v in vals.items()
        ]
    )
    assert best_feature(ics, ["d1", "d2", "d3"], ["a", "b", "c"]) == "a"  # x is not a feature
    assert best_feature(ics, ["d1", "d2", "d3", "d4"], ["a", "b", "c"]) == "b"
    ics.loc[ics["feature"] == "c", "ic"] = -0.5
    assert best_feature(ics, ["d1", "d2", "d3"], ["a", "b", "c"]) == "c"  # size, not sign
    with pytest.raises(ValueError):
        best_feature(ics, ["d9"], ["a"])


def test_scores_known_values():
    y = np.array([1.0, -1.0, 0.0, 2.0])
    s = scores(y, np.array([0.5, -0.5, 0.1, 1.0]))
    assert s["ic"] == pytest.approx(1.0)
    assert s["r2"] == pytest.approx(1 - 1.51 / 6)  # against predicting no move: sum y^2 = 6
    assert s["hit"] == 1.0  # on the 3 rows where y moved
    s = scores(y, np.zeros(4))
    assert s["r2"] == 0.0 and s["hit"] == 0.0 and math.isnan(s["ic"])
    s = scores(y, -y)
    assert s["r2"] == pytest.approx(-3.0) and s["hit"] == 0.0 and s["ic"] == pytest.approx(-1.0)


def test_run_fold_gives_each_step_the_right_days(days_data):
    tables, fit, ics = days_data
    booster = FakeBooster()
    test = scoring_rows(tables[DAYS[4]])
    table, out, models = run_fold(fit, test, DAYS[:4], DAYS[4], FEATS, ics, booster)

    rows = {d: len(fit[d]) for d in DAYS}
    (_, X, y, X_val, y_val), (_, X_all, y_all, n_trees) = booster.calls
    assert len(X) == rows[DAYS[0]] + rows[DAYS[1]] + rows[DAYS[2]]  # tuned on days 1..k-1
    assert len(X_val) == rows[DAYS[3]]  # scored on day k
    assert len(X_all) == sum(rows[d] for d in DAYS[:4]) == models.rows  # refit on days 1..k
    assert n_trees == 7 and models.n_trees == 7

    raw = pd.concat([fit[d] for d in DAYS[:4]])["y_5s"].to_numpy()
    assert y_all.max() == pytest.approx(np.quantile(raw, 0.999))  # training target clipped
    assert y_all.min() == pytest.approx(np.quantile(raw, 0.001))
    # LightGBM gets the raw features, unclipped and unscaled
    assert np.array_equal(X_all, pd.concat([fit[d] for d in DAYS[:4]])[FEATS].to_numpy())

    assert list(out.columns) == ["t", "y_5s", "ridge", "lgbm", "baseline"]
    assert len(out) == len(test)
    assert out["y_5s"].max() == pytest.approx(test["y_5s"].max(), rel=1e-6)  # test y raw
    assert set(table["model"]) == {"ridge", "lgbm", "baseline"}
    assert (table["test_day"] == DAYS[4]).all()


def test_run_fold_never_uses_the_test_day_or_later_days(days_data):
    tables, fit, ics = days_data
    test = scoring_rows(tables[DAYS[4]])
    table, out, _ = run_fold(fit, test, DAYS[:4], DAYS[4], FEATS, ics, FakeBooster())

    flipped = test.assign(y_5s=-test["y_5s"])  # the test target only changes the scores
    table2, out2, _ = run_fold(fit, flipped, DAYS[:4], DAYS[4], FEATS, ics, FakeBooster())
    for m in ("ridge", "lgbm", "baseline"):
        assert np.array_equal(out[m], out2[m])
    assert table2["ic"].to_numpy() == pytest.approx(-table["ic"].to_numpy())

    fit2 = dict(fit)
    for d in DAYS[4:]:  # the test day's and later days' rows and ICs change completely
        fit2[d] = fit[d].assign(y_5s=-fit[d]["y_5s"], imb_1=0.0)
    ics2 = ics.copy()
    ics2.loc[ics2["day"].isin(DAYS[4:]) & (ics2["feature"] == "noise"), "ic"] = 0.99
    _, out3, models3 = run_fold(fit2, test, DAYS[:4], DAYS[4], FEATS, ics2, FakeBooster())
    for m in ("ridge", "lgbm", "baseline"):
        assert np.array_equal(out[m], out3[m])
    assert models3.base_feature == "imb_1"


def test_targets_are_clipped_for_fitting_but_never_on_the_test_day(days_data):
    tables, fit, ics = days_data
    fit2 = dict(fit)
    for d in (DAYS[0], DAYS[3]):  # one huge move on a tuning day and on the validation day
        fit2[d] = fit[d].copy()
        fit2[d].loc[0, "y_5s"] = 1000.0
    test = scoring_rows(tables[DAYS[4]])
    test.loc[0, "y_5s"] = 1000.0
    booster = FakeBooster()
    table, out, _ = run_fold(fit2, test, DAYS[:4], DAYS[4], FEATS, ics, booster)
    (_, _, y, _, y_val), (_, _, y_all, _) = booster.calls
    tune_y = pd.concat([fit2[d] for d in DAYS[:3]])["y_5s"].to_numpy()
    all_y = pd.concat([fit2[d] for d in DAYS[:4]])["y_5s"].to_numpy()
    assert y.max() == pytest.approx(np.quantile(tune_y, 0.999))
    assert y.max() < 1000
    assert y_val.max() == pytest.approx(np.quantile(tune_y, 0.999))  # with the tuning bounds
    assert y_all.max() == pytest.approx(np.quantile(all_y, 0.999))
    assert y_all.max() < 1000
    assert out["y_5s"].iloc[0] == 1000.0  # the test day keeps its real move
    s = scores(test["y_5s"].to_numpy(), out["ridge"].to_numpy())
    assert table.set_index("model").loc["ridge", "r2"] == pytest.approx(s["r2"])


def test_baseline_is_chosen_on_every_training_day(days_data):
    _, fit, ics = days_data
    ics2 = ics.copy()  # noise looks great on the validation day alone
    ics2.loc[(ics2["day"] == DAYS[3]) & (ics2["feature"] == "noise"), "ic"] = 0.99
    assert train(fit, DAYS[:4], FEATS, ics2, FakeBooster()).base_feature == "imb_1"


def test_run_fold_finds_the_signal(days_data):
    tables, fit, ics = days_data
    test = scoring_rows(tables[DAYS[4]])
    table, _, models = run_fold(fit, test, DAYS[:4], DAYS[4], FEATS, ics, FakeBooster())
    ic = table.set_index("model")["ic"]
    assert models.base_feature == "imb_1"
    assert ic["ridge"] > 0.5 and ic["baseline"] > 0.4 and ic["ridge"] > ic["baseline"]
    j = FEATS.index("noise")
    assert abs(models.ridge.coef_[j]) < 0.1 * abs(models.ridge.coef_[0])


def test_run_fold_refuses_bad_days(days_data):
    tables, fit, ics = days_data
    test = scoring_rows(tables[DAYS[3]])
    with pytest.raises(ValueError, match="test day"):
        run_fold(fit, test, DAYS[:4], DAYS[3], FEATS, ics, FakeBooster())
    with pytest.raises(ValueError, match="two training days"):
        train(fit, DAYS[:1], FEATS, ics, FakeBooster())


def test_compare_means_and_t():
    table = pd.DataFrame(
        {
            "test_day": ["a", "b", "c"],
            "model": "ridge",
            "ic": [0.1, 0.2, 0.3],
            "r2": [0.01, 0.02, 0.03],
            "hit": [0.55, 0.60, 0.65],
        }
    )
    row = compare(table).iloc[0]
    assert row["ic"] == pytest.approx(0.2) and row["test days"] == 3
    assert row["ic t"] == pytest.approx(0.2 / (0.1 / math.sqrt(3)))
    assert row["r2 t"] == pytest.approx(0.02 / (0.01 / math.sqrt(3)))
    assert row["hit t"] == pytest.approx(0.1 / (0.05 / math.sqrt(3)))  # against 50%, not 0


def _table(lgbm, ridge, base):
    days = [f"d{i}" for i in range(len(lgbm))]
    return pd.DataFrame(
        [
            {"test_day": d, "model": m, "ic": v}
            for m, vals in (("lgbm", lgbm), ("ridge", ridge), ("baseline", base))
            for d, v in zip(days, vals, strict=True)
        ]
    )


def test_decide_follows_the_rule():
    ridge = [0.20] * 9
    lgbm = [0.21] * 7 + [0.19] * 2  # wins 7 of 9
    out = decide(_table(lgbm, ridge, [0.15] * 9))
    assert out == {
        "test_days": 9,
        "lgbm_beats_ridge": 7,
        "chosen": "lgbm",
        "chosen_beats_baseline": 9,
        "s3": "lgbm",
    }
    lgbm = [0.21] * 6 + [0.20] * 3  # 6 wins; ties are not wins
    out = decide(_table(lgbm, ridge, [0.15] * 9))
    assert out["chosen"] == "ridge" and out["lgbm_beats_ridge"] == 6 and out["s3"] == "ridge"
    out = decide(_table(lgbm, ridge, [0.19] * 6 + [0.25] * 3))  # ridge beats it on only 6
    assert out["chosen"] == "ridge" and out["chosen_beats_baseline"] == 6
    assert out["s3"] == "baseline"


def test_describe_is_plain_json(days_data):
    tables, fit, ics = days_data
    models = train(fit, DAYS[:3], FEATS, ics, FakeBooster())
    d = json.loads(json.dumps(describe(models)))
    assert d["features"] == FEATS and d["lgbm"]["n_trees"] == 7
    assert len(d["ridge"]["coef"]) == 3 and d["baseline"]["feature"] == "imb_1"


def test_lightgbm_wrapper(tmp_path):
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    X, X_val = rng.normal(size=(4000, 3)), rng.normal(size=(4000, 3))
    y, y_val = 3 * X[:, 0] + rng.normal(size=4000), 3 * X_val[:, 0] + rng.normal(size=4000)
    params = {**LGBM_PARAMS, "n_estimators": 300, "learning_rate": 0.3, "min_child_samples": 20}
    booster = LightGBM(params, 20)
    with warnings.catch_warnings():  # the renamed argument must not come back
        warnings.filterwarnings("error", message=".*eval_set.*deprecated")
        n = booster.tune(X, y, X_val, y_val)
    assert 1 <= n < 300  # early stopping stopped it
    model = booster.fit(X, y, n)
    assert model.n_estimators == n
    assert np.corrcoef(model.predict(X_val), y_val)[0, 1] > 0.9
    model.booster_.save_model(str(tmp_path / "trees.txt"))
    assert (tmp_path / "trees.txt").stat().st_size > 0
