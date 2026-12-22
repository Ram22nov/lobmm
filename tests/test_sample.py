"""Tests for the 100 ms book sampler (src/lobmm/book/sample.py).

A small clock: the "day" starts at 0 and has 10 grid times, 100 microseconds apart
(0, 100, ..., 900). Prices are in units of 1.0, and 2 levels per side are kept.
"""

import math

import numpy as np
import pytest

import lobmm.book.sample as sample_module
from lobmm.book.orderbook import ASK, BID
from lobmm.book.replay import replay_rows
from lobmm.book.sample import BookSampler, day_start_us, samples_path
from lobmm.cli import main


def snap(ts, side, tick, amount):
    return (ts, True, side, tick, amount)


def upd(ts, side, tick, amount):
    return (ts, False, side, tick, amount)


def photograph(rows, levels=2, depth_levels=3):
    sampler = BookSampler(
        0, interval_us=100, span_us=1000, levels=levels, depth_levels=depth_levels
    )
    replay_rows(rows, on_message_end=sampler.on_message_end)
    return sampler.finish(price_unit=1.0)


BASE = [
    snap(150, BID, 10, 1.0),  # first message at 150: no book at grid 0 and 100
    snap(150, BID, 9, 2.0),
    snap(150, ASK, 11, 3.0),
    snap(150, ASK, 12, 4.0),
    upd(300, BID, 10, 5.0),  # exactly on grid time 300
    upd(320, ASK, 11, 6.0),  # replaced before the next grid time (400)
    upd(350, ASK, 13, 7.0),
]


def test_photo_shows_the_book_after_the_last_message_at_or_before_each_grid_time():
    cols, stats = photograph(BASE)
    assert cols["t"].tolist() == [200, 300, 400, 500, 600, 700, 800, 900]
    # grid 200: only the snapshot (t=150) has arrived
    assert cols["bid_sz_0"][0] == 1.0 and cols["ask_sz_0"][0] == 3.0
    # grid 300: the message AT 300 counts (time <= g)
    assert cols["bid_sz_0"][1] == 5.0 and cols["ask_sz_0"][1] == 3.0
    # grid 400 and later: messages at 320 and 350 are both in
    assert cols["ask_sz_0"][2] == 6.0
    assert (stats.photos, stats.before_first, stats.in_gaps) == (8, 2, 0)


def test_never_shows_a_message_that_arrives_after_the_grid_time():
    cols, _ = photograph(BASE)
    # the update at 320 (ask 11 -> 6.0) must not appear in the photo at 300
    assert cols["ask_sz_0"][1] == 3.0


def test_after_the_last_message_its_book_holds_to_the_end_of_the_day():
    cols, _ = photograph(BASE)
    assert cols["t"][-1] == 900
    assert np.all(cols["bid_sz_0"][2:] == 5.0)


def test_levels_prices_sizes_and_depth():
    cols, _ = photograph(BASE)
    # at grid 400: bids 10 x 5, 9 x 2; asks 11 x 6, 12 x 4, 13 x 7 (depth over 3 levels)
    assert (cols["bid_px_0"][2], cols["bid_px_1"][2]) == (10.0, 9.0)
    assert (cols["ask_px_0"][2], cols["ask_px_1"][2]) == (11.0, 12.0)
    assert (cols["ask_sz_0"][2], cols["ask_sz_1"][2]) == (6.0, 4.0)
    assert cols["bid_depth_3"][2] == 7.0 and cols["ask_depth_3"][2] == 17.0


def test_missing_levels_are_nan():
    rows = [snap(50, BID, 10, 1.0), snap(50, ASK, 11, 1.0)]  # one level per side
    cols, _ = photograph(rows)
    assert cols["bid_px_0"][0] == 10.0
    assert math.isnan(cols["bid_px_1"][0]) and math.isnan(cols["bid_sz_1"][0])


def test_messages_book_age_and_time_since_reset():
    cols, _ = photograph(BASE)
    # photo at 200: the snapshot message; at 300: the message at 300;
    # at 400: the messages at 320 and 350 (neither had a photo of its own)
    assert cols["messages"].tolist() == [1, 1, 2, 0, 0, 0, 0, 0]
    assert cols["book_age_ms"][0] == pytest.approx(0.05)  # 200 - 150 us
    assert cols["book_age_ms"][2] == pytest.approx(0.05)  # 400 - 350 us
    assert cols["since_reset_s"][3] == pytest.approx((500 - 150) / 1e6)


def test_no_photos_in_the_gap_before_a_reset():
    rows = BASE + [
        snap(720, BID, 20, 1.0),  # recorder reconnected: new snapshot block at 720
        snap(720, ASK, 21, 1.0),
    ]
    cols, stats = photograph(rows)
    # grid 400, 500, 600, 700 show the book after 350 while the recorder was disconnected
    assert cols["t"].tolist() == [200, 300, 800, 900]
    assert stats.in_gaps == 4
    assert cols["bid_px_0"][2] == 20.0  # after the reset
    assert cols["messages"][2] == 3  # 320, 350 and the snapshot at 720
    assert cols["since_reset_s"][2] == pytest.approx((800 - 720) / 1e6)
    assert stats.photos + stats.before_first + stats.in_gaps == stats.grid_times


def test_prices_are_converted_with_the_price_unit():
    sampler = BookSampler(0, interval_us=100, span_us=300, levels=1, depth_levels=1)
    replay_rows(
        [snap(0, BID, 73640, 1.0), snap(0, ASK, 73650, 2.0)], on_message_end=sampler.on_message_end
    )
    cols, _ = sampler.finish(price_unit=0.001)
    assert cols["bid_px_0"].tolist() == [73.64, 73.64, 73.64]
    assert cols["ask_px_0"][0] == 73.65


def test_day_start_and_path(tmp_path):
    assert day_start_us("2026-07-01") == 1782864000000000
    p = samples_path(tmp_path, "SOLUSDT", "2026-07-01")
    assert p == tmp_path / "samples" / "SOLUSDT" / "2026-07-01.parquet"


def test_cli_refuses_locked_test_days(capsys):
    assert main(["sample", "--day", "2026-11-01"]) == 1
    assert "locked test day" in capsys.readouterr().out


def test_cli_all_days_samples_research_days_only(monkeypatch, capsys):
    calls = []

    def fake_sample_day(parquet_dir, interim_dir, symbol, day, unit, **kw):
        calls.append((symbol, day, unit, kw["interval_ms"], kw["levels"]))
        rep = replay_rows(BASE)
        stats = sample_module.SampleStats(864_000, 863_990, 10, 0)
        return rep, stats, samples_path(interim_dir, symbol, day)

    monkeypatch.setattr(sample_module, "sample_day", fake_sample_day)
    assert main(["sample", "--all-days", "--symbols", "SOLUSDT"]) == 0
    assert len(calls) == 12
    assert calls[0][2:] == (0.001, 100, 5)
    assert not {d for _, d, *_ in calls} & {"2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"}
    assert "863,990" in capsys.readouterr().out
