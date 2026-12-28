"""Tests for the order-flow imbalance counter (src/lobmm/book/ofi.py).

The small clock of test_sample.py: the "day" starts at 0 and has 10 grid times, 100
microseconds apart (0, 100, ..., 900). Prices are in whole units.
"""

import pytest

from lobmm.book.ofi import OfiCounter, ofi_event
from lobmm.book.orderbook import ASK, BID
from lobmm.book.replay import replay_rows
from lobmm.book.sample import photograph_rows


def snap(ts, side, tick, amount):
    return (ts, True, side, tick, amount)


def upd(ts, side, tick, amount):
    return (ts, False, side, tick, amount)


def count(rows):
    flow = OfiCounter(0, interval_us=100, span_us=1000)
    replay_rows(rows, on_message_end=flow.on_message_end)
    return flow


BEFORE = (7741, 900.0, 7742, 100.0)  # bid 77.41 x 900, ask 77.42 x 100 (units of 0.01)


@pytest.mark.parametrize(
    ("now", "e"),
    [
        ((7741, 900.0, 7742, 100.0), 0.0),  # nothing changed at the best levels
        ((7741, 1000.0, 7742, 100.0), 100.0),  # a buy order joins the bid
        ((7740, 700.0, 7742, 100.0), -900.0),  # the bid queue is gone; 700 below doesn't count
        ((7741, 900.0, 7742, 40.0), 60.0),  # 1. buyers eat 60 of the ask
        ((7741, 900.0, 7743, 500.0), 100.0),  # 2. the ask queue is gone; next ask is best
        ((7741, 600.0, 7742, 100.0), -300.0),  # 3. 300 of the bid cancelled
    ],
)
def test_ofi_event_cases(now, e):
    assert ofi_event(BEFORE, now) == e


def test_case_4_bid_steps_up_after_case_2():
    assert ofi_event((7741, 900.0, 7743, 500.0), (7742, 50.0, 7743, 500.0)) == 50.0


def test_a_seller_steps_down_into_a_2_tick_spread():
    assert ofi_event((7741, 900.0, 7743, 500.0), (7741, 900.0, 7742, 50.0)) == -50.0


def test_each_message_goes_to_the_first_grid_time_at_or_after_it():
    flow = count(
        [
            snap(150, BID, 10, 900.0),
            snap(150, ASK, 11, 100.0),
            upd(250, ASK, 11, 40.0),  # +60, slot 3 (grid 300)
            upd(300, BID, 10, 600.0),  # -300, exactly on grid 300: slot 3
            upd(301, ASK, 11, 0.0),  # one message: the ask at 11 is gone ...
            upd(301, ASK, 12, 500.0),  # ... and 12 is the best: +40 (old size), slot 4
        ]
    )
    assert flow.per_slot.tolist() == [0, 0, 0, -240, 40, 0, 0, 0, 0, 0]
    assert (flow.events, flow.no_before, flow.outside) == (3, 1, 0)


def test_rounding_down_would_leak():
    # a message 1 microsecond after a grid time is first shown by the NEXT photo
    flow = count(
        [
            snap(50, BID, 10, 5.0),
            snap(50, ASK, 11, 5.0),
            upd(300, BID, 10, 6.0),
            upd(301, BID, 10, 8.0),
        ]
    )
    assert (flow.per_slot[3], flow.per_slot[4]) == (1.0, 2.0)


def test_a_reconnect_adds_nothing():
    # The book reloaded after a reconnect is far from the stale one: that jump is not flow.
    flow = count(
        [
            snap(150, BID, 10, 900.0),
            snap(150, ASK, 11, 100.0),
            upd(250, BID, 10, 1000.0),  # +100, slot 3
            snap(550, BID, 20, 5.0),  # reconnect: new snapshot block
            snap(550, ASK, 21, 7.0),
            upd(650, BID, 20, 8.0),  # +3 against the reloaded book, slot 7
        ]
    )
    assert flow.per_slot.tolist() == [0, 0, 0, 100, 0, 0, 0, 3, 0, 0]
    assert flow.no_before == 2


def test_every_message_of_a_snapshot_block_adds_nothing():
    # A block spread over two timestamps: the second part is still the book being reloaded.
    flow = count(
        [
            snap(150, BID, 10, 900.0),
            snap(150, ASK, 11, 100.0),
            snap(160, BID, 10, 950.0),  # same block, later timestamp
            upd(250, BID, 10, 1000.0),  # +50 against the whole snapshot
        ]
    )
    assert flow.per_slot.tolist() == [0, 0, 0, 50, 0, 0, 0, 0, 0, 0]
    assert flow.no_before == 2


def test_an_empty_side_gives_no_event_now_or_next_time():
    flow = count(
        [
            snap(150, BID, 10, 900.0),
            snap(150, ASK, 11, 100.0),
            upd(250, ASK, 11, 0.0),  # the ask side is empty now
            upd(350, ASK, 12, 30.0),  # empty before
            upd(450, ASK, 12, 20.0),  # normal again: +10, slot 5
        ]
    )
    assert flow.per_slot.tolist() == [0, 0, 0, 0, 0, 10, 0, 0, 0, 0]
    assert flow.no_before == 3


def test_messages_after_the_last_grid_time_are_dropped():
    flow = count(
        [
            snap(50, BID, 10, 5.0),
            snap(50, ASK, 11, 5.0),
            upd(900, BID, 10, 6.0),  # the last grid time itself: slot 9
            upd(950, BID, 10, 9.0),  # would be the next day's first slot
        ]
    )
    assert flow.per_slot[9] == 1.0
    assert (flow.events, flow.outside) == (1, 1)


def test_the_photos_get_the_flow_of_the_last_100_ms():
    # one replay, two hooks; a 1-second "day" on the real 100 ms grid (times in microseconds)
    ms = 1_000
    rows = [
        snap(150 * ms, BID, 10, 1.0),
        snap(150 * ms, BID, 9, 2.0),
        snap(150 * ms, ASK, 11, 3.0),
        snap(150 * ms, ASK, 12, 4.0),
        upd(300 * ms, BID, 10, 5.0),  # +4, shown first by the photo at 300 ms
        upd(320 * ms, ASK, 11, 6.0),  # -3, photo at 400 ms
        upd(350 * ms, ASK, 13, 7.0),  # not the best level: 0
    ]
    rep, cols, stats = photograph_rows(rows, 0, 1.0, levels=2, span_us=1_000 * ms)
    assert cols["t"].tolist() == [t * ms for t in (200, 300, 400, 500, 600, 700, 800, 900)]
    assert cols["ofi"].tolist() == [0.0, 4.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert cols["bid_sz_0"][1] == 5.0  # the photos themselves are unchanged
    assert stats.no_ofi == rep.resets == 1
