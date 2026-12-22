"""Tests for the answer-key check (src/lobmm/book/validate.py).

Prices are given directly in ticks (tick size 1.0) and only 2 levels per side are
compared, so the scenarios stay small.
"""

import numpy as np
import pytest

import lobmm.book.validate as validate_module
from lobmm.book.orderbook import ASK, BID
from lobmm.book.replay import replay_rows
from lobmm.book.validate import AnswerKeyChecker, answers_from_arrays, iter_answer_rows
from lobmm.cli import main


def snap(ts, side, tick, amount):
    return (ts, True, side, tick, amount)


def upd(ts, side, tick, amount):
    return (ts, False, side, tick, amount)


def answers(rows, price_unit=1.0):
    """rows: [(t, [(bid tick, size), ...], [(ask tick, size), ...]), ...]"""
    bid_px = np.array([[p for p, _ in r[1]] for r in rows], dtype=float)
    bid_sz = np.array([[s for _, s in r[1]] for r in rows], dtype=float)
    ask_px = np.array([[p for p, _ in r[2]] for r in rows], dtype=float)
    ask_sz = np.array([[s for _, s in r[2]] for r in rows], dtype=float)
    seq = np.arange(len(rows))
    ts = np.array([r[0] for r in rows])
    return list(answers_from_arrays(seq, ts, bid_px, bid_sz, ask_px, ask_sz, price_unit))


def check(updates, answer_rows, reset_skip_us=30_000_000):
    checker = AnswerKeyChecker(answers(answer_rows), levels=2, reset_skip_us=reset_skip_us)
    rep = replay_rows(updates, on_message_end=checker.on_message_end)
    return rep, checker.finish()


# Book: bids 10, 9, 8 and asks 11, 12, 13. Only 2 levels per side are in the answer key.
UPDATES = [
    snap(100, BID, 10, 1.0),
    snap(100, BID, 9, 2.0),
    snap(100, BID, 8, 3.0),
    snap(100, ASK, 11, 1.0),
    snap(100, ASK, 12, 2.0),
    snap(100, ASK, 13, 3.0),
    upd(200, BID, 10, 5.0),  # top 2 changes -> answer row at 200
    upd(300, ASK, 13, 9.0),  # 3rd level only -> no answer row ("quiet")
    upd(400, ASK, 11, 0.0),  # best ask removed -> answer row at 400
]
ROW_100 = (100, [(10, 1.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])
ROW_200 = (200, [(10, 5.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])
ROW_400 = (400, [(10, 5.0), (9, 2.0)], [(12, 2.0), (13, 9.0)])


def test_a_correct_book_matches_everywhere():
    _, v = check(UPDATES, [ROW_100, ROW_200, ROW_400])
    assert (v.answer_rows, v.compared_at_t, v.matched_at_t) == (3, 3, 3)
    assert (v.compared_quiet, v.matched_quiet) == (1, 1)  # the message at 300
    assert v.mismatches == 0 and v.examples == []
    assert (v.skipped_same_time, v.unmatched_answers, v.messages_before_first_answer) == (0, 0, 0)


def test_rows_sharing_a_time_are_compared_with_the_last_one():
    intermediate = (200, [(10, 4.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])  # halfway state
    _, v = check(UPDATES, [ROW_100, intermediate, ROW_200, ROW_400])
    assert v.mismatches == 0
    assert v.skipped_same_time == 1
    assert v.answer_rows == 4


def test_a_wrong_size_is_reported_and_the_book_is_not_corrected():
    wrong = (200, [(10, 6.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])  # key says 6, we have 5
    rep, v = check(UPDATES, [ROW_100, wrong, ROW_400])
    # at 200 and at the quiet message 300 (still compared with the same row): 2 mismatches
    assert (v.mismatches, v.matched_at_t, v.matched_quiet) == (2, 2, 0)
    first = v.examples[0]
    assert (first.kind, first.local_timestamp, first.answer_seq) == ("at t", 200, 1)
    assert (first.side, first.level, first.ours, first.theirs) == ("bid", 0, (10, 5.0), (10, 6.0))
    assert v.examples[1].kind == "quiet"
    assert rep.book.bids[10] == 5.0  # our own value is kept


def test_a_missing_level_on_our_side_is_reported():
    updates = [snap(100, BID, 10, 1.0), snap(100, ASK, 11, 1.0)]  # one level per side
    _, v = check(updates, [(100, [(10, 1.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])])
    assert v.mismatches == 1
    assert (v.examples[0].side, v.examples[0].level, v.examples[0].ours) == ("bid", 1, None)


def test_answer_rows_at_times_no_message_ended_at_are_unmatched():
    stray = (250, [(10, 5.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])  # no message ends at 250
    late = (900, [(10, 5.0), (9, 2.0)], [(12, 2.0), (13, 9.0)])  # after the last message
    _, v = check(UPDATES, [ROW_100, ROW_200, stray, ROW_400, late])
    assert v.unmatched_answers == 2
    assert v.answer_rows == 5
    assert v.mismatches == 0


def test_messages_before_the_first_answer_row_are_not_compared():
    _, v = check(UPDATES, [ROW_200, ROW_400])
    assert v.messages_before_first_answer == 1  # the snapshot message at 100
    assert v.compared == 3 and v.mismatches == 0


@pytest.mark.parametrize(("skip_us", "near"), [(1_000, 2), (50, 0)])
def test_mismatches_soon_after_a_reset_are_counted_separately(skip_us, near):
    wrong = (200, [(10, 6.0), (9, 2.0)], [(11, 1.0), (12, 2.0)])
    _, v = check(UPDATES, [ROW_100, wrong, ROW_400], reset_skip_us=skip_us)
    assert v.mismatches == 2
    assert v.mismatches_near_reset == near  # reset at 100; mismatches at 200 and 300


def test_prices_become_ticks_and_missing_levels_never_match():
    rows = list(
        answers_from_arrays(
            np.array([0]),
            np.array([5]),
            np.array([[73.64, np.nan]]),
            np.array([[1.5, np.nan]]),
            np.array([[73.65, 73.66]]),
            np.array([[2.0, 3.0]]),
            0.01,
        )
    )
    t, seq, (bt, bs, at, asz), i = rows[0]
    assert (t, seq) == (5, 0)
    assert bt[i].tolist() == [7364, -1]  # NaN price -> tick -1: can never match a real level
    assert at[i].tolist() == [7365, 7366]


def test_reads_the_answer_key_from_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    n, levels = 5, 2
    data = {
        "seq": pa.array(range(n), pa.int64()),
        "exchange": ["binance-futures"] * n,
        "symbol": ["SOLUSDT"] * n,
        "timestamp": pa.array([1000 + i for i in range(n)], pa.int64()),
        "local_timestamp": pa.array([2000 + i // 2 for i in range(n)], pa.int64()),
    }
    for i in range(levels):
        data[f"ask_px_{i}"] = [73.65 + 0.01 * i] * n
        data[f"ask_sz_{i}"] = [float(10 + i)] * n
        data[f"bid_px_{i}"] = [73.64 - 0.01 * i] * n
        data[f"bid_sz_{i}"] = [float(20 + i + r) for r in range(n)]
    path = tmp_path / "key.parquet"
    pq.write_table(pa.table(data), path, row_group_size=2)

    rows = list(iter_answer_rows(path, 0.01, levels=levels, batch_rows=2))
    assert [(t, s) for t, s, _, _ in rows] == [(2000 + i // 2, i) for i in range(n)]
    _, _, (bt, bs, at, asz), i = rows[3]
    assert bt[i].tolist() == [7364, 7363] and at[i].tolist() == [7365, 7366]
    assert bs[i].tolist() == [23.0, 24.0] and asz[i].tolist() == [10.0, 11.0]


def test_missing_answer_key_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="lobmm convert"):
        list(iter_answer_rows(tmp_path / "nope.parquet", 0.01))


# ---------------------------------------------------------------- command line


def test_cli_refuses_locked_test_days(capsys):
    assert main(["validate", "--day", "2026-11-01"]) == 1
    assert "locked test day" in capsys.readouterr().out


def test_cli_all_days_means_research_days_only(monkeypatch, capsys):
    calls = []

    def fake_validate_day(parquet_dir, symbol, day, tick, levels, skip_s):
        calls.append((symbol, day))
        rep, v = check(UPDATES, [ROW_100, ROW_200, ROW_400])
        return rep, v

    monkeypatch.setattr(validate_module, "validate_day", fake_validate_day)
    assert main(["validate", "--all-days", "--symbols", "SOLUSDT", "XRPUSDT"]) == 0
    days = {d for _, d in calls}
    assert len(calls) == 24 and len(days) == 12
    assert not days & {"2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"}
    out = capsys.readouterr().out
    assert "100.0000%" in out and "all: " in out
