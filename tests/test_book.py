"""Tests for the order book. Write src/lobmm/book/orderbook.py until all of these pass.

Prices are in integer ticks (SOL tick 0.01): 7364 means 73.64.
Several sequences below are real rows from SOLUSDT on 2026-07-01.
"""

import random

import pytest

from lobmm.book.orderbook import ASK, BID, OrderBook, price_to_tick

# --- price_to_tick -------------------------------------------------------------------


def test_price_to_tick_rounds_instead_of_truncating():
    assert price_to_tick(73.64, 0.01) == 7364  # 73.64 / 0.01 = 7363.999999999999
    assert price_to_tick(73.65, 0.01) == 7365
    assert price_to_tick(1.0491, 0.0001) == 10491  # XRP
    assert price_to_tick(59358.4, 0.1) == 593584  # BTC


def test_price_to_tick_returns_int():
    assert isinstance(price_to_tick(73.64, 0.01), int)


# --- empty book ----------------------------------------------------------------------


def test_new_book_is_empty():
    book = OrderBook()
    assert book.best_bid is None and book.best_ask is None
    assert not book.is_crossed()
    assert book.top(25) == ([], [])


# --- the update rule -----------------------------------------------------------------


def test_set_levels_and_read_best_prices():
    book = OrderBook()
    book.apply(BID, 7364, 343.06)
    book.apply(ASK, 7365, 1944.52)
    assert book.best_bid == 7364
    assert book.best_ask == 7365
    assert book.bids[7364] == 343.06
    assert book.asks[7365] == 1944.52


def test_amount_is_the_new_total_not_a_change():
    # Real data: ask 73.66 was 2,080.51 in the snapshot, then row 2077 says 1,048.01.
    book = OrderBook()
    book.apply(ASK, 7366, 2080.51)
    book.apply(ASK, 7366, 1048.01)
    assert book.asks[7366] == 1048.01  # replaced, not 3,128.52


def test_zero_removes_the_level_and_moves_the_best():
    # Real data: row 2076 removes ask 73.65, so the best ask moves up to 73.66.
    book = OrderBook()
    for tick, size in [(7365, 1944.52), (7366, 2080.51), (7367, 1770.04)]:
        book.apply(ASK, tick, size)
    book.apply(ASK, 7365, 0.0)
    assert 7365 not in book.asks
    assert book.best_ask == 7366


def test_zero_for_a_missing_level_does_nothing():
    # Real data: the snapshot starts with ask 73.63 = 0 and ask 73.64 = 0 on an empty book.
    book = OrderBook()
    book.apply(ASK, 7363, 0.0)
    book.apply(ASK, 7364, 0.0)
    assert book.asks == {}
    assert book.best_ask is None


def test_a_zero_size_level_is_never_stored():
    book = OrderBook()
    book.apply(BID, 7364, 10.0)
    book.apply(BID, 7364, 0.0)
    book.apply(BID, 7363, 0.0)
    assert book.bids == {}
    assert all(size > 0 for _, size in book.top(25)[0])


def test_a_better_new_price_becomes_the_best():
    book = OrderBook()
    book.apply(BID, 7364, 1685.38)
    book.apply(BID, 7365, 1720.99)  # buyers step up (real data, row 2710)
    assert book.best_bid == 7365
    book.apply(ASK, 7367, 587.76)
    book.apply(ASK, 7366, 1048.01)
    assert book.best_ask == 7366


def test_a_worse_new_price_does_not_change_the_best():
    book = OrderBook()
    book.apply(BID, 7364, 1.0)
    book.apply(BID, 7360, 1.0)
    assert book.best_bid == 7364
    book.apply(ASK, 7365, 1.0)
    book.apply(ASK, 7370, 1.0)
    assert book.best_ask == 7365


def test_removing_the_best_bid_finds_the_next_best():
    book = OrderBook()
    for tick in (7363, 7364, 7366):
        book.apply(BID, tick, 1.0)
    book.apply(BID, 7366, 0.0)  # like row 3572: bid 73.66 removed
    assert book.best_bid == 7364


def test_removing_a_non_best_level_keeps_the_best():
    book = OrderBook()
    for tick in (7363, 7364, 7366):
        book.apply(BID, tick, 1.0)
    book.apply(BID, 7363, 0.0)
    assert book.best_bid == 7366


def test_removing_the_last_level_leaves_none():
    book = OrderBook()
    book.apply(ASK, 7365, 5.0)
    book.apply(ASK, 7365, 0.0)
    assert book.best_ask is None


def test_unknown_side_raises():
    book = OrderBook()
    with pytest.raises(ValueError):
        book.apply("buy", 7364, 1.0)


# --- clear, crossed, top ---------------------------------------------------------------


def test_clear_empties_both_sides():
    book = OrderBook()
    book.apply(BID, 7364, 1.0)
    book.apply(ASK, 7365, 1.0)
    book.clear()
    assert book.bids == {} and book.asks == {}
    assert book.best_bid is None and book.best_ask is None


def test_is_crossed():
    book = OrderBook()
    book.apply(BID, 7365, 1.0)
    book.apply(ASK, 7366, 1.0)
    assert not book.is_crossed()  # normal: 1-tick spread
    book.apply(ASK, 7365, 1.0)
    assert book.is_crossed()  # locked: bid == ask counts as crossed
    book.apply(ASK, 7365, 0.0)
    book.apply(BID, 7367, 1.0)
    assert book.is_crossed()  # bid above ask


def test_top_orders_and_limits_levels():
    book = OrderBook()
    for tick, size in [(7362, 3.0), (7364, 1.0), (7363, 2.0)]:
        book.apply(BID, tick, size)
    for tick, size in [(7367, 7.0), (7365, 5.0), (7366, 6.0)]:
        book.apply(ASK, tick, size)
    bids, asks = book.top(2)
    assert bids == [(7364, 1.0), (7363, 2.0)]  # highest first
    assert asks == [(7365, 5.0), (7366, 6.0)]  # lowest first
    bids, asks = book.top(25)
    assert len(bids) == 3 and len(asks) == 3


# --- a real sequence from SOLUSDT, 2026-07-01 ------------------------------------------


def test_real_snapshot_then_two_messages():
    book = OrderBook()
    # Snapshot rows (seq 0-4 and the best bids at 00:00:00.528)
    snapshot = [
        (ASK, 7363, 0.0),
        (ASK, 7364, 0.0),
        (ASK, 7365, 1944.52),
        (ASK, 7366, 2080.51),
        (ASK, 7367, 1770.04),
        (BID, 7364, 343.06),
        (BID, 7363, 1000.0),  # size made up for the test; the price is real
    ]
    for side, tick, amount in snapshot:
        book.apply(side, tick, amount)
    assert (book.best_bid, book.best_ask) == (7364, 7365)

    # Message at 00:00:00.994 (rows 2074-2075)
    book.apply(BID, 7362, 1758.36)
    book.apply(BID, 7364, 1685.38)
    # Message at 00:00:01.040 (rows 2076-2078)
    book.apply(ASK, 7365, 0.0)
    book.apply(ASK, 7366, 1048.01)
    book.apply(ASK, 7367, 1562.86)

    assert (book.best_bid, book.best_ask) == (7364, 7366)  # ask moved up one tick
    assert book.bids[7364] == 1685.38
    assert not book.is_crossed()
    bids, asks = book.top(2)
    assert bids == [(7364, 1685.38), (7363, 1000.0)]
    assert asks == [(7366, 1048.01), (7367, 1562.86)]


# --- many random sequences checked against a brute-force answer ----------------------


@pytest.mark.parametrize("seed", range(200))
def test_best_prices_match_brute_force(seed):
    """Apply random updates; best_bid/best_ask must always equal max/min of each side."""
    rng = random.Random(seed)
    book = OrderBook()
    ref = {BID: {}, ASK: {}}
    for _ in range(300):
        side = rng.choice([BID, ASK])
        tick = rng.randint(7350, 7380)
        amount = rng.choice([0.0, 0.0, 1.0, 2.5, 100.0])  # zeros are common on purpose
        book.apply(side, tick, amount)
        if amount == 0:
            ref[side].pop(tick, None)
        else:
            ref[side][tick] = amount
        assert book.bids == ref[BID]
        assert book.asks == ref[ASK]
        assert book.best_bid == (max(ref[BID]) if ref[BID] else None)
        assert book.best_ask == (min(ref[ASK]) if ref[ASK] else None)


@pytest.mark.parametrize("seed", range(100))
def test_top_n_matches_brute_force(seed):
    """top(n) must equal sorting the dicts by hand, for any n, after any updates."""
    rng = random.Random(1000 + seed)
    book = OrderBook()
    ref = {BID: {}, ASK: {}}
    for step in range(400):
        if step == 200:  # a reset in the middle, like a snapshot start
            book.clear()
            ref = {BID: {}, ASK: {}}
        side = rng.choice([BID, ASK])
        tick = rng.randint(7300, 7400)
        amount = rng.choice([0.0, 0.0, 1.0, 2.5, 100.0])
        book.apply(side, tick, amount)
        if amount == 0:
            ref[side].pop(tick, None)
        else:
            ref[side][tick] = amount
        n = rng.choice([0, 1, 3, 25, 200])
        assert book.top(n) == (
            sorted(ref[BID].items(), reverse=True)[:n],
            sorted(ref[ASK].items())[:n],
        )
