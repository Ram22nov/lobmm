# Features and targets: design note

## Q1. What a row is
One row per 100 ms photo (`lobmm sample`), per contract and day: features (what is known at grid time g), targets (what happens after g) and `usable`.
Saved later as data/interim/features/<SYMBOL>/<day>.parquet (`lobmm features`).

## Q2. The leakage rule
A feature at g uses only data that had arrived by g: photos at or before g, book messages and trades with local_timestamp <= g.
Targets use only the photos at g and g + h.
Features live in src/lobmm/features, targets in src/lobmm/research/targets.py, so feature code never imports target code.
Both use the grid helpers in src/lobmm/book/grid.py (slots, steps, trailing sums that end at g).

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
| mid_changes_30s | Photos in (g - 30 s, g] showing a new mid | Busy vs quiet |
| l1_size_5min | Mean of (bid_sz_0 + ask_sz_0) / 2 over the photos in (g - 5 min, g] | Helper, not a model input: scales OFI and trade volume |
| ofi_1s, ofi_5s, ofi_30s | Order-flow imbalance (Cont, Kukanov, Stoikov 2014) over (g - w, g], / typical best-level size | Net pressure on the two best queues |
| tflow_1s, tflow_5s, tflow_30s | (buy - sell volume) / (buy + sell) over (g - w, g] | Who is the aggressor |
| tvol_1s, tvol_5s, tvol_30s | (buy + sell volume) / typical best-level size | How fast the queues are eaten |

Typical best-level size = l1_size_5min (backward only; a day median would leak).
Left out: messages and book_age_ms (the recording change of June 2026 breaks them).

## Q7. Book features (2026-12-24, written before the pseudocode check)
- A missing level (NaN size) counts as 0 in imb_5.
- micro_ticks is computed as (ask - bid) / 2 x imb_1 / tick, which equals (microprice - mid) / tick and never divides by zero.
- ret_h is valid when there is a photo at g - h and since_reset_s at g >= h (the mirror image of the target check).
- mid_changes_30s counts on the photos (at most one change per 100 ms), window (g - 30 s, g], same validity as ret_30s.
- l1_size_5min skips empty slots (a gap counted as 0 would drag the mean down) and keeps photos from before a reconnect (it is only a scale).
- Tick differences (spread_ticks, ret_h) are rounded to 6 decimals; ratios and the mean size are not.

## Q8. Order-flow imbalance (agreed 2026-12-28)
- e per whole book message (Cont, Kukanov, Stoikov 2014), from the best levels before (') and after:
  e = 1[Pb >= Pb'] qb - 1[Pb <= Pb'] qb' - 1[Pa <= Pa'] qa + 1[Pa >= Pa'] qa'. Bid half: same price -> size change, up -> +new size, down -> -old size; ask half mirrored with the signs flipped. Positive = buying pressure.
- No e without a fair "before": the first message, every message made of snapshot rows (the book reloaded after a reconnect: the jump from the stale book is missed messages lumped together, not flow), or a side empty before or now. Those levels still become the next "before".
- A message at t goes to slot ceil((t - midnight) / 100 ms), the first photo that shows it; rounding down would leak. So each photo saves ofi = sum of e over (g - 100 ms, g]. Counted in the same replay as the photos (`lobmm sample`).
- ofi_w = sum of the photos' ofi over (g - w, g] / l1_size_5min (in typical queues). A sum, so an empty slot adds 0 (a NaN would also break the running total). Valid when since_reset_s at g >= w, like ret_w; the 60 s rule is `usable`, not part of it.
- `lobmm sample` prints "no OFI" per day: messages without a fair before. It should equal the resets (one snapshot message per reset).

## Pieces
1. Targets and usable: done 2026-12-23 (src/lobmm/research/targets.py, tests/test_targets.py)
2. Book features: done 2026-12-24, pseudocode check 2026-12-26 (src/lobmm/features/book.py, tests/test_book_features.py)
3. Order-flow imbalance: code and tests 2026-12-28 (src/lobmm/book/ofi.py, ofi_w in features/book.py, tests/test_ofi.py); photos re-run with the ofi column
4. Trade flow
5. `lobmm features` and an end-to-end leakage test
