"""Tests for the Phase D table (src/lobmm/research/dataset.py) and `lobmm features`."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lobmm.features
import lobmm.research.dataset as dataset
from lobmm.book.sample import day_start_us, samples_path
from lobmm.cli import main
from lobmm.research.dataset import build_rows, features_day, features_path

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds
SEC = 1_000_000
TICK = 0.01


def at(clock: str) -> int:
    h, m, s = clock.split(":")
    return DAY0 + (int(h) * 3600 + int(m) * 60) * SEC + round(float(s) * SEC)


START, END = at("09:59:00.0"), at("10:06:00.0")
RESETS = [at("09:59:00.0"), at("10:02:00.0")]  # the second one after a 1.5 s silent gap
CUT = at("10:04:00.0")


def random_day(seed):
    """Photos (every column `lobmm sample` writes) and trades for 09:59-10:06, one reconnect."""
    rng = np.random.default_rng(seed)
    g = np.arange(START, END, STEP, dtype=np.int64)
    g = g[~((g >= RESETS[1] - 1_500_000) & (g < RESETS[1]))]
    last_reset = np.asarray(RESETS)[np.searchsorted(RESETS, g, side="right") - 1]
    level = np.cumsum(rng.integers(-1, 2, len(g)))
    bid = 100.0 + TICK * (level // 2)
    ask = bid + TICK + TICK * (level % 2)
    p = {"t": g}
    for side, best, sign in (("bid", bid, -1), ("ask", ask, 1)):
        for i in range(5):
            p[f"{side}_px_{i}"] = np.round(best + sign * i * TICK, 10)
        for i in range(5):
            p[f"{side}_sz_{i}"] = rng.uniform(1, 2000, len(g))
        p[f"{side}_depth_25"] = rng.uniform(5000, 20000, len(g))
    p["messages"] = rng.integers(0, 9, len(g)).astype(np.int32)
    p["book_age_ms"] = rng.uniform(0, 100, len(g)).astype(np.float32)
    p["since_reset_s"] = ((g - last_reset) / 1e6).astype(np.float32)
    p["ofi"] = rng.normal(0, 300, len(g))
    photos = pd.DataFrame(p)

    n = 20_000
    ts = np.sort(rng.integers(START, END, n))
    trades = pd.DataFrame(
        {
            "local_timestamp": ts,
            "side": rng.choice(["buy", "sell"], n),
            "amount": rng.lognormal(-1, 1.5, n),
        }
    )
    return photos, trades


def feature_columns(table):
    return [c for c in table.columns if not c.startswith("y_")]


def test_columns_in_order():
    photos, trades = random_day(1)
    rows = build_rows(photos, trades, TICK)
    book = ["spread_ticks", "imb_1", "imb_5", "imb_25", "micro_ticks", "ret_1s", "ret_5s"]
    book += ["ret_30s", "mid_changes_30s", "l1_size_5min", "ofi_1s", "ofi_5s", "ofi_30s"]
    flow = ["tflow_1s", "tvol_1s", "tflow_5s", "tvol_5s", "tflow_30s", "tvol_30s"]
    assert list(rows.columns) == ["t", *book, *flow, "usable", "y_1s", "y_5s", "y_30s"]
    assert (rows["t"].to_numpy() == photos["t"].to_numpy()).all()


def test_usable_rows_have_every_feature():
    photos, trades = random_day(1)
    rows = build_rows(photos, trades, TICK)
    usable = rows["usable"].to_numpy()
    assert 0 < usable.sum() < len(rows)
    assert rows.loc[usable, feature_columns(rows)].notna().all().all()


def test_the_table_never_uses_the_future():
    # The end-to-end leakage test: after CUT, give every photo and every trade different values.
    # Every feature at or before CUT must stay the same; so must every target that ends by CUT.
    photos, trades = random_day(1)
    other_photos, other_trades = random_day(2)
    after = photos["t"].to_numpy() > CUT
    values = [c for c in photos.columns if c not in ("t", "since_reset_s")]
    changed = photos.copy()
    changed.loc[after, values] = other_photos.loc[after, values]
    changed_trades = pd.concat(
        [
            trades[trades["local_timestamp"] <= CUT],
            other_trades[other_trades["local_timestamp"] > CUT],
        ]
    )

    a = build_rows(photos, trades, TICK)
    b = build_rows(changed, changed_trades, TICK)
    known = ~after
    cols = feature_columns(a)
    pd.testing.assert_frame_equal(a.loc[known, cols], b.loc[known, cols])
    assert not a.loc[after, cols].equals(b.loc[after, cols])  # the test can see a change
    for h in (1, 5, 30):
        y = f"y_{h}s"
        ends_by_cut = a["t"] + h * SEC <= CUT
        pd.testing.assert_series_equal(a.loc[ends_by_cut, y], b.loc[ends_by_cut, y])
        looks_past = known & ~ends_by_cut
        assert not a.loc[looks_past, y].equals(b.loc[looks_past, y])  # targets look ahead


def test_cutting_the_day_short_changes_nothing_before_the_cut():
    photos, trades = random_day(3)
    full = build_rows(photos, trades, TICK)
    keep = photos["t"] <= CUT
    short = build_rows(photos[keep], trades[trades["local_timestamp"] <= CUT], TICK)
    cols = feature_columns(full)
    pd.testing.assert_frame_equal(full.loc[keep, cols].reset_index(drop=True), short[cols])


def test_feature_code_never_imports_target_code():
    for path in Path(lobmm.features.__file__).parent.glob("*.py"):
        assert "lobmm.research" not in path.read_text(), path.name


def test_paths_and_missing_files(tmp_path):
    p = features_path(tmp_path, "SOLUSDT", "2026-07-01")
    assert p == tmp_path / "features" / "SOLUSDT" / "2026-07-01.parquet"
    with pytest.raises(FileNotFoundError, match="lobmm sample"):
        features_day(tmp_path, tmp_path, "SOLUSDT", "2026-07-01", TICK)


def test_features_day_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    photos, trades = random_day(4)
    photos_file = samples_path(tmp_path / "interim", "SOLUSDT", "2026-07-01")
    photos_file.parent.mkdir(parents=True)
    photos.to_parquet(photos_file)
    trades_file = tmp_path / "parquet" / "trades" / "SOLUSDT" / "2026-07-01.parquet"
    trades_file.parent.mkdir(parents=True)
    trades.assign(price=100.0, timestamp=trades["local_timestamp"] - 3000).to_parquet(trades_file)

    rows, out = features_day(
        tmp_path / "parquet", tmp_path / "interim", "SOLUSDT", "2026-07-01", TICK
    )
    assert out == features_path(tmp_path / "interim", "SOLUSDT", "2026-07-01")
    pd.testing.assert_frame_equal(pd.read_parquet(out), rows)
    pd.testing.assert_frame_equal(rows, build_rows(photos, trades, TICK))


def test_cli_refuses_locked_test_days(capsys):
    assert main(["features", "--day", "2026-11-01"]) == 1
    assert "locked test day" in capsys.readouterr().out


def test_cli_all_days_builds_research_days_only(monkeypatch, capsys):
    photos, trades = random_day(1)
    table = build_rows(photos, trades, TICK)
    calls = []

    def fake_features_day(parquet_dir, interim_dir, symbol, day, tick, **kw):
        calls.append((symbol, day, tick, kw["horizons_s"], kw["reset_skip_s"]))
        return table, features_path(interim_dir, symbol, day)

    monkeypatch.setattr(dataset, "features_day", fake_features_day)
    assert main(["features", "--all-days", "--symbols", "SOLUSDT", "XRPUSDT"]) == 0
    assert len(calls) == 24
    assert calls[0][2:] == (0.01, [1, 5, 30], 60)
    assert not {d for _, d, *_ in calls} & {"2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"}
    out = capsys.readouterr().out
    assert f"{len(table):,}" in out and "100.00" in out  # usable rows have every feature


def test_cli_says_what_to_run_when_photos_are_missing(monkeypatch, capsys, tmp_path):
    def missing(*args, **kw):
        raise FileNotFoundError("data/interim/samples/... not found: run `uv run lobmm sample`")

    monkeypatch.setattr(dataset, "features_day", missing)
    assert main(["features", "--day", "2026-07-01"]) == 1
    assert "lobmm sample" in capsys.readouterr().out
