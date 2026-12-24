# Features and targets: design note

## Q1. What a row is
One row per 100 ms photo (`lobmm sample`), per contract and day: features (what is known at grid time g), targets (what happens after g) and `usable`.
Saved later as data/interim/features/<SYMBOL>/<day>.parquet (`lobmm features`).

## Q2. The leakage rule
A feature at g uses only data that had arrived by g: photos at or before g, book messages and trades with local_timestamp <= g.
Targets use only the photos at g and g + h.
Features live in src/lobmm/features, targets in src/lobmm/research/targets.py, so feature code never imports target code.

## Q3. Targets (agreed 2026-12-23)
y_h = (mid at g + h - mid at g) / tick for h = 1, 5, 30 s, rounded to 6 decimals (1.0000000000005 -> 1). Mid moves come in half ticks.
NaN when there is no photo at g + h (the day is over, or g + h is in the gap before a reset), or when a reset happened in (g, g + h]: then since_reset_s at g + h is below h, because the reset set the stopwatch back.
Research days are not consecutive, so no target crosses midnight.

## Q4. usable (agreed 2026-12-23)
usable = since_reset_s >= book.reset_skip_s (60 s). It is about the row: right after a reconnect the book and the features are not reliable (Phase B).
A NaN target drops only that horizon: a photo at 23:59:45 keeps its 1 s and 5 s targets. Phase D uses rows that are usable and have the target it studies.

## Q5. Boundaries
- Reset check uses >=: since(g + h) = h exactly when the reset was at g itself, and float32 stores a true 60.000001 as 60.0.
- Feature windows are (g - w, g]: a message exactly at g was known at g, and each message falls in exactly one 100 ms bucket.
- Grid steps are rounded, not truncated: 0.3 / 0.1 = 2.9999999999999996 in floating point.
- With microsecond local timestamps, exact boundary hits are rare (about 1 in 100,000 times). Binance's own timestamps are whole milliseconds, where 1 in 100 would sit exactly on a grid time.

## Q6. Features (proposed 2026-12-23; each confirmed when its piece is built)
| Column | At grid time g | Why |
|---|---|---|
| spread_ticks | (ask_0 - bid_0) / tick | Almost always 1; flags the rare wide moments |
| imb_1 | (bid_sz_0 - ask_sz_0) / (bid_sz_0 + ask_sz_0) | The thinner queue tends to be eaten first |
| imb_5, imb_25 | Same over 5 / 25 levels | Pressure deeper in the book |
| micro_ticks | (microprice - mid) / tick = imb_1 x spread / 2 / tick | Standard; = 0.5 x imb_1 at a 1-tick spread, so nearly a copy |
| ret_1s, ret_5s, ret_30s | (mid(g) - mid(g - h)) / tick | Phase B: moves slightly continue |
| mid_changes_30s | Mid changes in the last 30 s | Busy vs quiet |
| ofi_1s, ofi_5s, ofi_30s | Order-flow imbalance (Cont, Kukanov, Stoikov 2014) over (g - w, g], / typical best-level size | Net pressure on the two best queues |
| tflow_1s, tflow_5s, tflow_30s | (buy - sell volume) / (buy + sell) over (g - w, g] | Who is the aggressor |
| tvol_1s, tvol_5s, tvol_30s | (buy + sell volume) / typical best-level size | How fast the queues are eaten |

Typical best-level size = mean of (bid_sz_0 + ask_sz_0) / 2 over the last 5 minutes (backward only; a day median would leak).
Left out: messages and book_age_ms (the recording change of June 2026 breaks them).

## Pieces
1. Targets and usable: done 2026-12-23 (src/lobmm/research/targets.py, tests/test_targets.py)
2. Book features
3. Order-flow imbalance (new replay hook)
4. Trade flow
5. `lobmm features` and an end-to-end leakage test
