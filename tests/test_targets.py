"""Tests for the targets (src/lobmm/research/targets.py)."""

import numpy as np
import pandas as pd
import pytest

from lobmm.book.sample import DAY_US, day_start_us
from lobmm.research.targets import grid_slots, horizon_steps, make_targets, target_column

DAY0 = day_start_us("2026-07-01")
STEP = 100_000  # 100 ms in microseconds
SEC = 1_000_000


def at(clock: str) -> int:
    """Microseconds of a clock time on DAY0, e.g. at("10:00:30.0"); "24:00:00" is midnight."""
    h, m, s = clock.split(":")
    return DAY0 + (int(h) * 3600 + int(m) * 60) * SEC + round(float(s) * SEC)


def sampler_photos(start, end, resets, gaps=()):
    """Photos every 100 ms in [start, end), with since_reset_s built as `lobmm sample` does.

    resets: times when snapshot blocks start (the first one is the start of the day's book).
    gaps:   (from, to) pairs with no photos at grid times in [from, to), like the quiet spell
            before a reconnect.
    The mid goes up half a tick at every photo, so every valid move is non-zero.
    """
    g = np.arange(start, end, STEP, dtype=np.int64)
    keep = g >= resets[0]
    for a, b in gaps:
        keep &= ~((g >= a) & (g < b))
    g = g[keep]
    resets = np.asarray(resets, dtype=np.int64)
    last_reset = resets[np.searchsorted(resets, g, side="right") - 1]
    k = (g - DAY0) // STEP
    bid = 100.0 + 0.01 * (k // 2)
    ask = bid + 0.01 + 0.01 * (k % 2)  # spread alternates 1 and 2 ticks: mid +0.5 tick a photo
    return pd.DataFrame(
        {
            "t": g,
            "bid_px_0": bid,
            "ask_px_0": ask,
            "since_reset_s": ((g - last_reset) / 1e6).astype(np.float32),
        }
    )


def row_at(targets, clock):
    rows = targets[targets["t"] == at(clock)]
    assert len(rows) == 1, f"no photo at {clock}"
    return rows.iloc[0]


def test_horizon_steps():
    assert horizon_steps(1) == 10
    assert horizon_steps(5) == 50
    assert horizon_steps(30) == 300
    assert 0.3 / 0.1 < 3  # float noise: int(0.3 / 0.1) is 2
    assert horizon_steps(0.3) == 3
    assert 32.3 * 1000 / 100 < 323  # the same trap with milliseconds
    assert horizon_steps(32.3) == 323
    assert horizon_steps(1, interval_ms=50) == 20
    for bad in (0.05, 0, -1):
        with pytest.raises(ValueError):
            horizon_steps(bad)


def test_target_column():
    assert [target_column(h) for h in (1, 5, 30, 0.5)] == ["y_1s", "y_5s", "y_30s", "y_0.5s"]


def test_grid_slots_checks_the_times():
    assert list(grid_slots(np.array([at("00:00:00.0"), at("00:00:00.3")]))) == [0, 3]
    assert list(grid_slots(np.array([at("23:59:59.9")]))) == [863_999]
    with pytest.raises(ValueError, match="grid"):
        grid_slots(np.array([at("10:00:00.0") + 1]))
    with pytest.raises(ValueError, match="increase"):
        grid_slots(np.array([at("10:00:00.1"), at("10:00:00.1")]))
    with pytest.raises(ValueError, match="one day"):
        grid_slots(np.array([at("23:59:59.9"), at("23:59:59.9") + STEP]))


def test_moves_in_ticks_and_float_noise():
    t = at("10:00:00.0") + np.arange(20) * STEP
    bid = np.array([100.00] * 10 + [100.01] * 5 + [100.01] * 5)
    ask = np.array([100.01] * 10 + [100.02] * 5 + [100.03] * 5)
    photos = pd.DataFrame({"t": t, "bid_px_0": bid, "ask_px_0": ask, "since_reset_s": 1000.0})
    y = make_targets(photos, tick=0.01, horizons_s=(1,))["y_1s"].to_numpy()

    assert (100.015 - 100.005) / 0.01 != 1.0  # raw float noise
    assert y[0] == 1.0  # 100.005 -> 100.015, exactly 1 after rounding
    assert y[5] == 1.5  # 100.005 -> 100.02: half ticks happen when one side moves
    assert np.isnan(y[10:]).all()  # no photo 1 s later


def test_output_shape_and_order():
    photos = sampler_photos(at("10:00:00.0"), at("10:02:00.0"), [at("09:00:00.0")])
    out = make_targets(photos, tick=0.01)
    assert list(out.columns) == ["t", "y_1s", "y_5s", "y_30s", "usable"]
    assert len(out) == len(photos)
    assert (out["t"].to_numpy() == photos["t"].to_numpy()).all()
    # half a tick per photo: 10 photos per second
    first = out.iloc[0]
    assert (first["y_1s"], first["y_5s"], first["y_30s"]) == (5.0, 25.0, 150.0)


# The four cases from the pseudocode review (2026-12-23), plus a short-gap variant of (c).
# expected: (y_1s valid, y_5s valid, y_30s valid, usable)
CASES = {
    "a: 90 s after a reset": dict(
        resets=["09:59:00.0"],
        photos=("09:59:00.0", "10:01:30.0"),
        gaps=[],
        g="10:00:30.0",
        since=90.0,
        expected=(True, True, True, True),
    ),
    "b: 20 s after a reset": dict(
        resets=["10:00:00.0"],
        photos=("10:00:00.0", "10:01:00.0"),
        gaps=[],
        g="10:00:20.0",
        since=20.0,
        expected=(True, True, True, False),
    ),
    "c: reconnect 2 s later, feed quiet for 1.5 s": dict(
        resets=["09:51:38.0", "10:00:00.0"],
        photos=("09:59:00.0", "10:00:40.0"),
        gaps=[("09:59:58.5", "10:00:00.0")],
        g="09:59:58.0",
        since=500.0,
        expected=(False, False, False, True),
    ),
    "c2: same reconnect, feed quiet for 0.5 s": dict(
        resets=["09:51:38.0", "10:00:00.0"],
        photos=("09:59:00.0", "10:00:40.0"),
        gaps=[("09:59:59.5", "10:00:00.0")],
        g="09:59:58.0",
        since=500.0,
        expected=(True, False, False, True),
    ),
    "d: 15 s before midnight": dict(
        resets=["22:36:25.0"],
        photos=("23:58:00.0", "24:00:00.0"),
        gaps=[],
        g="23:59:45.0",
        since=5000.0,
        expected=(True, True, False, True),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_review_cases(name):
    c = CASES[name]
    photos = sampler_photos(
        at(c["photos"][0]),
        at(c["photos"][1]),
        [at(r) for r in c["resets"]],
        [(at(a), at(b)) for a, b in c["gaps"]],
    )
    row = row_at(make_targets(photos, tick=0.01), c["g"])
    assert row_at(photos, c["g"])["since_reset_s"] == pytest.approx(c["since"])
    valid = tuple(not np.isnan(row[col]) for col in ("y_1s", "y_5s", "y_30s"))
    assert valid + (bool(row["usable"]),) == c["expected"]


def test_window_ending_in_a_gap_is_nan():
    # g + 1 s falls in the quiet spell: no photo there, so no target
    photos = sampler_photos(
        at("09:59:00.0"),
        at("10:00:10.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        [(at("09:59:58.5"), at("10:00:00.0"))],
    )
    out = make_targets(photos, tick=0.01, horizons_s=(1,))
    assert not np.isnan(row_at(out, "09:59:57.4")["y_1s"])  # ends at 09:59:58.4, before the gap
    assert np.isnan(row_at(out, "09:59:57.5")["y_1s"])  # ends at 09:59:58.5, in the gap


def test_reset_exactly_at_g_keeps_the_window():
    # The photo at 10:00:00.0 already shows the rebuilt book: since(g + 1 s) = 1.0 exactly
    photos = sampler_photos(
        at("09:59:00.0"),
        at("10:00:10.0"),
        [at("09:00:00.0"), at("10:00:00.0")],
        [(at("09:59:58.5"), at("10:00:00.0"))],
    )
    out = make_targets(photos, tick=0.01, horizons_s=(1,))
    assert row_at(photos, "10:00:01.0")["since_reset_s"] == 1.0
    row = row_at(out, "10:00:00.0")
    assert row["y_1s"] == 5.0 and not row["usable"]


def test_float32_stopwatch_needs_greater_or_equal():
    # Reset 1 us before g: since(g + 60 s) is really 60.000001 but float32 stores 60.0
    reset = at("10:00:00.0") - 1
    photos = sampler_photos(at("10:00:00.0"), at("10:01:10.0"), [reset])
    assert row_at(photos, "10:01:00.0")["since_reset_s"] == 60.0
    row = row_at(make_targets(photos, tick=0.01, horizons_s=(60,)), "10:00:00.0")
    assert row["y_60s"] == 300.0


def test_usable_boundary_and_skip_setting():
    photos = sampler_photos(at("10:00:00.0"), at("10:02:00.0"), [at("10:00:00.0")])
    out = make_targets(photos, tick=0.01)
    assert not row_at(out, "10:00:59.9")["usable"]
    assert row_at(out, "10:01:00.0")["usable"]  # since = 60.0 exactly: kept (>=)
    out30 = make_targets(photos, tick=0.01, reset_skip_s=30)
    assert row_at(out30, "10:00:30.0")["usable"]


def test_targets_never_cross_midnight():
    photos = sampler_photos(at("23:59:00.0"), DAY0 + DAY_US, [at("00:00:00.0")])
    out = make_targets(photos, tick=0.01, horizons_s=(1,))
    assert not np.isnan(row_at(out, "23:59:58.9")["y_1s"])  # ends at 23:59:59.9
    assert np.isnan(row_at(out, "23:59:59.0")["y_1s"])  # would end at midnight


def test_targets_do_not_depend_on_photos_before_g():
    # Leakage check from the other side: a target at g uses only photos at g and g + h,
    # so changing every earlier photo leaves it unchanged.
    photos = sampler_photos(at("10:00:00.0"), at("10:01:00.0"), [at("09:00:00.0")])
    before = make_targets(photos, tick=0.01)
    changed = photos.copy()
    early = changed["t"] < at("10:00:30.0")
    changed.loc[early, ["bid_px_0", "ask_px_0"]] += 1.0
    after = make_targets(changed, tick=0.01)
    late = before["t"] >= at("10:00:30.0")
    pd.testing.assert_frame_equal(before[late], after[late])
