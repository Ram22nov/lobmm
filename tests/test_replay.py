"""Tests for loading book updates (src/lobmm/book/replay.py)."""

import numpy as np
import pytest

import lobmm.book.replay as replay_module
from lobmm.book.orderbook import ASK, BID
from lobmm.book.replay import book_updates_path, iter_book_rows, replay_rows, rows_from_arrays
from lobmm.cli import main
from lobmm.config import DEFAULT_CONFIG, load_config

# Three rows: a snapshot bid and ask, then a normal update removing the bid.
COLS = {
    "seq": np.array([0, 1, 2]),
    "local_timestamp": np.array([1782864000105000, 1782864000105000, 1782864000301000]),
    "is_snapshot": np.array([True, True, False]),
    "side": np.array(["bid", "ask", "bid"], dtype=object),
    "price": np.array([73.64, 73.65, 73.64]),
    "amount": np.array([1685.38, 1944.52, 0.0]),
}


def _rows(**changes):
    cols = {**COLS, **changes}
    return list(rows_from_arrays(**cols, price_unit=0.01))


def test_path_layout(tmp_path):
    p = book_updates_path(tmp_path, "SOLUSDT", "2026-07-01")
    assert p == tmp_path / "incremental_book_L2" / "SOLUSDT" / "2026-07-01.parquet"


def test_rows_come_out_as_plain_python_values():
    rows = _rows()
    assert rows == [
        (1782864000105000, True, BID, 7364, 1685.38),
        (1782864000105000, True, ASK, 7365, 1944.52),
        (1782864000301000, False, BID, 7364, 0.0),
    ]
    ts, snap, side, tick, amount = rows[0]
    assert type(ts) is int and type(snap) is bool and type(tick) is int
    assert type(amount) is float and side is BID  # the shared constant, not a copy


def test_ticks_round_instead_of_truncating():
    # 73.64 / 0.01 = 7363.999999999999 in floating point
    rows = _rows(price=np.array([73.64, 73.65, 0.29]))
    assert [r[3] for r in rows] == [7364, 7365, 29]


def test_empty_batch_gives_no_rows():
    empty = {k: v[:0] for k, v in COLS.items()}
    assert list(rows_from_arrays(**empty, price_unit=0.01)) == []


def test_first_seq_is_checked():
    with pytest.raises(ValueError, match="seq order"):
        list(rows_from_arrays(**COLS, price_unit=0.01, first_seq=5))


@pytest.mark.parametrize("bad_seq", [[0, 2, 3], [0, 1, 1], [1, 0, 2]])
def test_gaps_or_reordering_in_seq_raise(bad_seq):
    with pytest.raises(ValueError, match="seq order"):
        _rows(seq=np.array(bad_seq))


def test_unknown_side_raises():
    with pytest.raises(ValueError, match="unknown side 'buy'"):
        _rows(side=np.array(["bid", "buy", "ask"], dtype=object))


@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_negative_or_missing_amount_raises(bad):
    with pytest.raises(ValueError, match="bad amount"):
        _rows(amount=np.array([1.0, bad, 0.0]))


def test_wrong_price_unit_raises():
    with pytest.raises(ValueError, match="not a multiple of the price unit"):
        list(rows_from_arrays(**COLS, price_unit=0.1))


def test_missing_file_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="lobmm convert"):
        list(iter_book_rows(tmp_path / "nope.parquet", 0.01))


def test_reads_parquet_in_seq_order_across_batches(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    n = 7
    ticks = [7360 + i for i in range(n)]
    table = pa.table(
        {
            "seq": pa.array(range(n), pa.int64()),
            "exchange": ["binance-futures"] * n,
            "symbol": ["SOLUSDT"] * n,
            "timestamp": pa.array([1782864000000000 + i for i in range(n)], pa.int64()),
            "local_timestamp": pa.array([1782864000005000 + i // 2 for i in range(n)], pa.int64()),
            "is_snapshot": [True, True, False, False, False, False, False],
            "side": ["bid", "ask", "bid", "ask", "bid", "ask", "bid"],
            "price": [t / 100 for t in ticks],
            "amount": [float(i) for i in range(n)],
        }
    )
    path = tmp_path / "day.parquet"
    pq.write_table(table, path, row_group_size=3)

    rows = list(iter_book_rows(path, 0.01, batch_rows=2))  # batches cross row groups
    assert len(rows) == n
    assert [r[3] for r in rows] == ticks
    assert [r[0] for r in rows] == [1782864000005000 + i // 2 for i in range(n)]
    assert [r[1] for r in rows] == [True, True, False, False, False, False, False]
    assert [r[2] for r in rows] == [BID, ASK, BID, ASK, BID, ASK, BID]
    assert [r[4] for r in rows] == [float(i) for i in range(n)]


# ---------------------------------------------------------------- replay loop


def snap(ts, side, tick, amount):
    return (ts, True, side, tick, amount)


def upd(ts, side, tick, amount):
    return (ts, False, side, tick, amount)


# A snapshot block (4 rows, one timestamp), then two normal messages.
DAY = [
    snap(100, BID, 7364, 5.0),
    snap(100, BID, 7363, 4.0),
    snap(100, ASK, 7365, 3.0),
    snap(100, ASK, 7366, 2.0),
    upd(200, BID, 7364, 6.0),
    upd(200, ASK, 7365, 0.0),
    upd(300, ASK, 7365, 1.0),
]


def test_counts_rows_messages_and_resets():
    res = replay_rows(DAY)
    assert (res.rows, res.messages, res.resets, res.crossed_messages) == (7, 3, 1, 0)
    assert res.reset_times == [100]
    assert res.book.bids == {7364: 6.0, 7363: 4.0}
    assert res.book.asks == {7365: 1.0, 7366: 2.0}
    assert (res.book.best_bid, res.book.best_ask) == (7364, 7365)
    assert res.flag_flips_within_timestamp == 0


def test_only_the_first_row_of_a_snapshot_block_clears_the_book():
    # Clearing on every snapshot row would leave only the block's last level.
    res = replay_rows(DAY[:4])
    assert len(res.book.bids) == 2 and len(res.book.asks) == 2
    assert res.resets == 1


def test_a_new_snapshot_block_wipes_stale_levels():
    rows = DAY + [
        upd(400, BID, 7360, 9.0),  # will be stale after the reset
        snap(500, BID, 7362, 1.0),
        snap(500, ASK, 7367, 1.0),
        upd(600, ASK, 7368, 2.0),
    ]
    res = replay_rows(rows)
    assert res.reset_times == [100, 500]
    assert res.book.bids == {7362: 1.0}
    assert res.book.asks == {7367: 1.0, 7368: 2.0}


def test_crossed_halfway_through_a_message_is_not_counted():
    rows = [
        snap(100, BID, 7365, 1.0),
        snap(100, ASK, 7366, 1.0),
        upd(200, BID, 7366, 2.0),  # 73.66 moves from ask to bid: crossed here ...
        upd(200, ASK, 7366, 0.0),
        upd(200, ASK, 7367, 3.0),  # ... and fine once the whole message is in
    ]
    res = replay_rows(rows)
    assert res.crossed_messages == 0
    assert (res.book.best_bid, res.book.best_ask) == (7366, 7367)


def test_a_crossed_message_is_logged_and_the_replay_continues():
    rows = [
        snap(100, BID, 7365, 1.0),  # seq 0
        snap(100, ASK, 7366, 1.0),  # seq 1
        upd(200, BID, 7367, 1.0),  # seq 2: crossed after this message
        upd(300, BID, 7367, 0.0),  # seq 3: fixed again
        upd(400, ASK, 7368, 1.0),  # seq 4
    ]
    res = replay_rows(rows)
    assert (res.crossed_messages, res.messages, res.rows) == (1, 4, 5)
    assert res.crossed_examples == [(200, 2, 7367, 7366)]  # (time, last seq, bid, ask)
    assert res.book.asks == {7366: 1.0, 7368: 1.0}


def test_the_last_message_is_checked_too():
    rows = [snap(100, BID, 7365, 1.0), snap(100, ASK, 7366, 1.0), upd(200, BID, 7366, 1.0)]
    res = replay_rows(rows)
    assert (res.messages, res.crossed_messages) == (2, 1)


def test_the_message_before_a_reset_is_checked_before_the_book_is_cleared():
    rows = [
        snap(100, BID, 7365, 1.0),
        snap(100, ASK, 7366, 1.0),
        upd(200, BID, 7366, 1.0),  # leaves the book crossed ...
        snap(300, BID, 7364, 1.0),  # ... right before a reconnect
        snap(300, ASK, 7365, 1.0),
    ]
    res = replay_rows(rows)
    assert res.crossed_messages == 1
    assert res.crossed_examples[0][0] == 200


def test_snapshot_sharing_a_timestamp_with_normal_rows_still_splits_the_message():
    rows = [
        snap(100, BID, 7365, 1.0),
        snap(100, ASK, 7366, 1.0),
        upd(200, BID, 7366, 1.0),  # crossed ...
        snap(200, BID, 7364, 1.0),  # ... and a reset with the same local time
        snap(200, ASK, 7365, 1.0),
    ]
    res = replay_rows(rows)
    assert res.flag_flips_within_timestamp == 1
    assert (res.messages, res.resets, res.crossed_messages) == (3, 2, 1)
    assert res.book.bids == {7364: 1.0}


def test_hooks_are_told_whether_the_message_was_snapshot_rows():
    # a snapshot block spread over two timestamps, a normal message, then a reconnect
    rows = [
        (100, True, BID, 10, 1.0),
        (100, True, ASK, 11, 1.0),
        (200, True, BID, 9, 1.0),
        (300, False, BID, 10, 2.0),
        (400, True, BID, 5, 1.0),
    ]
    seen = []
    replay_rows(rows, on_message_end=lambda res, t, *_: seen.append((t, res.message_is_snapshot)))
    assert seen == [(100, True), (200, True), (300, False), (400, True)]


def test_empty_input():
    res = replay_rows([])
    assert (res.rows, res.messages, res.resets, res.crossed_messages) == (0, 0, 0, 0)
    assert res.book.best_bid is None


# ---------------------------------------------------------------- command line


def test_cli_refuses_a_locked_test_day(capsys):
    test_day = load_config(DEFAULT_CONFIG)["days"]["test"][0]
    assert main(["replay", "--day", str(test_day)]) == 1
    assert "locked test day" in capsys.readouterr().out


def test_cli_prints_the_report(monkeypatch, capsys):
    seen = {}

    def fake_rows(path, price_unit):
        seen["path"], seen["unit"] = path, price_unit
        # DAY is in 0.01 steps; SOL's book stores 0.001s, so 7364 -> 73640
        return iter([(1782864000000000 + ts, s, side, t * 10, a) for ts, s, side, t, a in DAY])

    monkeypatch.setattr(replay_module, "iter_book_rows", fake_rows)
    assert main(["replay", "--day", "2026-07-01", "--symbol", "SOLUSDT"]) == 0
    text = capsys.readouterr().out

    assert seen["unit"] == 0.001
    assert seen["path"].parts[-3:] == ("incremental_book_L2", "SOLUSDT", "2026-07-01.parquet")
    report = {line.split()[0]: line.split()[1] for line in text.splitlines()[1:] if line.strip()}
    assert report["rows"] == "7" and report["messages"] == "3" and report["resets"] == "1"
    assert "at 00:00:00.000" in text  # reset time in UTC
    assert "final best bid/ask 73.64 / 73.65" in text
