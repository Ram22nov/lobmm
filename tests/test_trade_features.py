"""Tests for the trade-flow features (src/lobmm/features/trades.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.book.sample import day_start_us
from lobmm.features.trades import trade_features

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds
SEC = 1_000_000


def at(clock: str) -> int:
    h, m, s = clock.split(":")
    return DAY0 + (int(h) * 3600 + int(m) * 60) * SEC + round(float(s) * SEC)


def photos(start, end, last_reset):
    """Photos every 100 ms in [start, end), all after one reset."""
    t = np.arange(start, end, STEP, dtype=np.int64)
    return pd.DataFrame({"t": t, "since_reset_s": ((t - last_reset) / 1e6).astype(np.float32)})


def trades(*rows):
    """rows of (clock or microseconds, side, amount)."""
    ts = [at(c) if isinstance(c, str) else c for c, _, _ in rows]
    return pd.DataFrame(
        {
            "local_timestamp": np.asarray(ts, dtype=np.int64),
            "side": [s for _, s, _ in rows],
            "amount": [float(a) for _, _, a in rows],
        }
    )


def features(p, tr, size=10.0):
    return trade_features(tr, p, np.full(len(p), size)).set_index("t")


P = photos(at("09:59:00.0"), at("10:01:00.0"), at("09:00:00.0"))


def test_columns():
    f = trade_features(trades(), P, np.full(len(P), 10.0))
    names = ["tflow_1s", "tvol_1s", "tflow_5s", "tvol_5s", "tflow_30s", "tvol_30s"]
    assert list(f.columns) == ["t", *names]


def test_flow_and_volume_over_the_window():
    tr = trades(("10:00:00.05", "buy", 3), ("10:00:00.50", "sell", 1), ("10:00:00.70", "buy", 4))
    row = features(P, tr).loc[at("10:00:01.0")]
    assert row["tflow_1s"] == pytest.approx((7 - 1) / 8)
    assert row["tvol_1s"] == pytest.approx(8 / 10)  # 8 coins = 0.8 typical queues


def test_window_is_g_minus_w_to_g_by_local_time():
    exactly = at("10:00:00.1")
    tr = trades((exactly, "buy", 2), (exactly + 1, "sell", 5))
    f = features(P, tr)
    assert f.loc[exactly, "tvol_1s"] == pytest.approx(0.2)  # the trade AT g counts ...
    assert f.loc[exactly, "tflow_1s"] == 1.0  # ... the one 1 microsecond later does not
    assert f.loc[at("10:00:00.2"), "tflow_1s"] == pytest.approx((2 - 5) / 7)
    assert f.loc[at("10:00:01.1"), "tvol_1s"] == pytest.approx(0.5)  # the buy just left


def test_no_trades_is_zero_flow_and_zero_volume():
    row = features(P, trades()).loc[at("10:00:30.0")]
    assert row["tflow_30s"] == 0.0 and row["tvol_30s"] == 0.0


def test_one_tiny_trade_is_plus_one_with_almost_no_volume():
    row = features(P, trades(("10:00:00.05", "buy", 0.2)), size=600.0).loc[at("10:00:00.5")]
    assert row["tflow_1s"] == 1.0 and row["tvol_1s"] == pytest.approx(0.2 / 600)


def test_unknown_side_is_left_out():
    tr = trades(("10:00:00.05", "buy", 1), ("10:00:00.06", "unknown", 50))
    row = features(P, tr).loc[at("10:00:00.5")]
    assert row["tflow_1s"] == 1.0 and row["tvol_1s"] == pytest.approx(0.1)


def test_a_reset_inside_the_window_gives_nan():
    p = photos(at("10:00:00.0"), at("10:00:40.0"), at("10:00:00.0"))
    f = features(p, trades(("10:00:02.5", "buy", 1)))
    row = f.loc[at("10:00:03.0")]
    assert row["tvol_1s"] == pytest.approx(0.1)
    assert np.isnan(row["tflow_5s"]) and np.isnan(row["tvol_5s"])
    assert f.loc[at("10:00:30.0"), "tvol_30s"] == pytest.approx(0.1)  # since = 30.0 exactly
    assert np.isnan(f.loc[at("10:00:29.9"), "tvol_30s"])


def test_tvol_needs_a_typical_size():
    p = P.iloc[:3]
    f = trade_features(trades(), p, np.array([np.nan, 0.0, 10.0]))
    assert np.isnan(f["tvol_1s"][0]) and np.isnan(f["tvol_1s"][1]) and f["tvol_1s"][2] == 0.0
    assert (f["tflow_1s"] == 0.0).all()  # tflow does not need it


def test_trades_outside_the_day_are_dropped():
    last = DAY0 + 863_999 * STEP  # 23:59:59.9
    p = pd.DataFrame({"t": np.array([last], dtype=np.int64), "since_reset_s": [1000.0]})
    tr = trades((last - 50_000, "buy", 1), (last + 50_000, "buy", 9), (DAY0 - 200_000, "sell", 9))
    row = trade_features(tr, p, np.array([10.0])).iloc[0]
    assert row["tvol_1s"] == pytest.approx(0.1) and row["tflow_1s"] == 1.0


def test_no_photos():
    f = trade_features(trades(("10:00:00.05", "buy", 1)), P.iloc[:0], np.array([]))
    assert len(f) == 0 and "tflow_30s" in f.columns
