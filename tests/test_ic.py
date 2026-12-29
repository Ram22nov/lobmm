"""Tests for the information coefficients (src/lobmm/research/ic.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.research.ic import day_ic, feature_names, summarize


def table(n=2000, seed=0):
    """A small Phase D-like table: a feature that predicts, one that is backwards, one noise."""
    rng = np.random.default_rng(seed)
    good = rng.normal(size=n)
    y1 = np.round(np.where(rng.random(n) < 0.6, 0.0, good + rng.normal(size=n)), 0)  # many ties
    return pd.DataFrame(
        {
            "t": np.arange(n),
            "good": good,
            "backwards": -good + rng.normal(scale=2, size=n),
            "noise": rng.normal(size=n),
            "usable": True,
            "y_1s": y1,
            "y_5s": good + rng.normal(scale=3, size=n),
            "y_30s": rng.normal(size=n),
        }
    )


def ic_of(out, feature, h):
    return out.set_index(["feature", "horizon_s"]).loc[(feature, h), "ic"]


def test_feature_names_skip_time_usable_and_targets():
    assert feature_names(table()) == ["good", "backwards", "noise"]


def test_signs_and_sizes():
    out = day_ic(table())
    assert list(out.columns) == ["feature", "horizon_s", "ic", "rows"]
    assert len(out) == 9
    assert ic_of(out, "good", 1) > 0.3
    assert ic_of(out, "backwards", 1) < -0.1
    assert abs(ic_of(out, "noise", 1)) < 0.06
    assert abs(ic_of(out, "good", 30)) < 0.06  # y_30s is pure noise here


def test_it_is_a_rank_correlation():
    # a monotone transform of the feature (here cubing it) leaves the IC unchanged
    rows = table()
    cubed = rows.assign(good=rows["good"] ** 3)
    assert ic_of(day_ic(cubed), "good", 5) == pytest.approx(ic_of(day_ic(rows), "good", 5))
    expected = rows[["good", "y_5s"]].corr(method="spearman").iloc[0, 1]
    assert ic_of(day_ic(rows), "good", 5) == pytest.approx(expected)


def test_only_usable_rows_with_a_target_count():
    rows = table()
    rows.loc[:499, "usable"] = False
    rows.loc[500:599, "y_1s"] = np.nan
    out = day_ic(rows).set_index(["feature", "horizon_s"])
    assert out.loc[("good", 1), "rows"] == 2000 - 500 - 100
    assert out.loc[("good", 5), "rows"] == 1500
    kept = rows[rows["usable"] & rows["y_1s"].notna()]
    expected = kept[["good", "y_1s"]].corr(method="spearman").iloc[0, 1]
    assert out.loc[("good", 1), "ic"] == pytest.approx(expected)


def test_a_feature_with_gaps_is_ranked_on_its_own_rows():
    rows = table()
    rows.loc[::3, "noise"] = np.nan
    out = day_ic(rows, features=["noise"]).set_index(["feature", "horizon_s"])
    have = rows["noise"].notna()
    expected = rows.loc[have, ["noise", "y_1s"]].corr(method="spearman").iloc[0, 1]
    assert out.loc[("noise", 1), "ic"] == pytest.approx(expected)
    assert out.loc[("noise", 1), "rows"] == int(have.sum())


def test_summarize_t_stat_and_sign_agreement():
    ics = [0.05, 0.06, 0.04, 0.05, 0.07, 0.03, 0.05, 0.06, 0.04, 0.05, -0.01, 0.06]
    per_day = pd.DataFrame(
        {"feature": "imb_1", "horizon_s": 1, "day": [f"d{i}" for i in range(12)], "ic": ics}
    )
    s = summarize(per_day).iloc[0]
    ic = np.array(ics)
    assert s["mean_ic"] == pytest.approx(ic.mean())
    assert s["t"] == pytest.approx(ic.mean() / (ic.std(ddof=1) / np.sqrt(12)))
    assert s["days"] == 12 and s["same_sign_days"] == 11 and s["predicts"]


def test_summarize_needs_both_rules():
    days = [f"d{i}" for i in range(12)]
    big_but_mixed = [0.30] * 9 + [-0.01] * 3  # t is large, but only 9 of 12 days agree
    steady_but_tiny = [0.001, -0.001] * 6  # signs split, t near 0
    per_day = pd.concat(
        [
            pd.DataFrame({"feature": "a", "horizon_s": 1, "day": days, "ic": big_but_mixed}),
            pd.DataFrame({"feature": "b", "horizon_s": 1, "day": days, "ic": steady_but_tiny}),
        ]
    )
    s = summarize(per_day).set_index("feature")
    assert abs(s.loc["a", "t"]) >= 3 and s.loc["a", "same_sign_days"] == 9
    assert not s.loc["a", "predicts"] and not s.loc["b", "predicts"]


def test_summarize_skips_days_without_an_ic():
    per_day = pd.DataFrame(
        {"feature": "x", "horizon_s": 1, "day": ["a", "b", "c"], "ic": [0.1, np.nan, 0.2]}
    )
    s = summarize(per_day).iloc[0]
    assert s["days"] == 2 and s["mean_ic"] == pytest.approx(0.15)


def test_summarize_by_contract():
    per_day = pd.DataFrame(
        {
            "symbol": ["SOL"] * 3 + ["XRP"] * 3,
            "feature": "x",
            "horizon_s": 1,
            "day": ["a", "b", "c"] * 2,
            "ic": [0.1, 0.2, 0.3, -0.1, -0.2, -0.3],
        }
    )
    s = summarize(per_day, by=("symbol", "feature", "horizon_s")).set_index("symbol")
    assert s.loc["SOL", "mean_ic"] == pytest.approx(0.2)
    assert s.loc["XRP", "mean_ic"] == pytest.approx(-0.2)
    assert s.loc["XRP", "same_sign_days"] == 3


def test_a_feature_that_never_moves_gets_nan_quietly(recwarn):
    rows = table().assign(flat=1.0)
    out = day_ic(rows, features=["flat"])
    assert out["ic"].isna().all()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
