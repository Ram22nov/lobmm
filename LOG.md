# Work log

## 2026-11-25 to 2026-11-29: setup, data, raw-data tour, book design
- Repo, CI, config with 12 research days and 4 locked test days
- Downloaded 16 free first-of-month days from Tardis: SOLUSDT, XRPUSDT (BTCUSDT: 3 days)
- Converted to Parquet with a `seq` column: 128 files, all row counts verified, 11.7 GB
- Raw-data tour (notebooks/00_raw_data_tour.ipynb), 2026-07-01:
  - 9 snapshot resets per day (recorder reconnects); zero amounts inside snapshots
  - 95% of SOL messages change several levels (median 7, max 387); timestamps never go backwards
  - Feed delay p50 ~2 ms, p99 20-40 ms
  - Tick/price: SOL 1.32 bp, XRP 0.95 bp, BTC 0.02 bp; spread 1 tick >99.7% of the time
- Decision: SOLUSDT main contract, XRPUSDT robustness check, BTCUSDT small-tick comparison
- Book design note (notebooks/book_design.md): integer ticks, tracked best prices,
  clear at snapshot starts, one update rule, check after each whole message

## 2026-12-20: order book and first full-day replay
- OrderBook (src/lobmm/book/orderbook.py): integer-tick levels, tracked best bid/ask, one
  update rule; 218 tests, including 200 random sequences checked against brute force
- Replay (src/lobmm/book/replay.py, `uv run lobmm replay`), SOLUSDT 2026-07-01:
  - 28,056,572 rows, 2,770,933 messages (10.1 rows each): matches the raw-data tour
  - 9 resets, at the same times as the tour
  - 0 crossed messages; final book 77.41 / 77.42 (1 tick), 1,775 bid and 1,718 ask levels
  - 18.5 s for the day (1.5M rows/s): pure Python is fast enough for now

## 2026-12-21: book validated against the answer key
- OrderBook keeps a sorted price list per side: top(25) went from 0.7 ms to ~1 us;
  one SOL day replays in 16.8 s
- `lobmm validate`: after every message, the top 25 levels (prices and sizes, both sides)
  must equal the latest book_snapshot_25 row at or before that time; mismatches are
  recorded, never corrected from the answer key
- SOL book prices stored in 0.001 units: >= 99.999% sit on the 0.01 tick, but a few rows a
  day sit at 3-decimal prices (likely old orders); XRP is 100% on its 0.0001 tick
- 12 research days, SOL + XRP: 749,516,499 rows and 42,989,028 messages checked against
  39,693,991 answer rows: 0 mismatches, 0 unmatched answer rows, 0 crossed books
  (~17 min for all 24 day-files)
- Locked test days not opened; they get the same check in the final run
- For market facts: messages per day ~1.5-1.6M through May 2026, ~2.9M from June 2026;
  resets per day vary from 1 to 14; tick/price SOL 0.47-1.32 bp, XRP 0.34-0.97 bp

## 2026-12-22: market facts (Phase B)
- `lobmm sample`: the rebuilt book photographed every 100 ms (top 5 levels, depth over 25
  levels, messages since the last photo, book age, time since reset) for the 12 research
  days x SOL, XRP: 864,000 grid times a day, minus 8-30 before the first message and the
  gaps before reconnects
- notebooks 01 and 01b (research days only), main facts:
  - spread = 1 tick 99.7-99.998% of the time (XRP 98.8-99.995%); 1 tick = 0.47-1.32 bp
    for SOL and 0.34-0.95 bp for XRP, rising as prices fell
  - best level SOL 558-1,967 coins (63k-165k USD); 1,000-3,200 typical trades to clear
    it; only 0.1-1.5% of SOL trades (0.4-4% XRP) sweep it alone
  - 1 s moves 0.4-1.8 bp, 30 s 2.7-10.9 bp; moves slightly continue (back-to-back 1 s
    correlation +0.02 to +0.12, variance ratio above 1)
  - best price lasts 0.2-3 s (median), changing 7-139 times a minute
  - busiest hours 13-17 and 0 UTC (funding at 00 and 08 shows as small spikes), quietest
    5 and 10-11 UTC; the typical 1 s move doubles between quiet and busy hours
  - 46 reconnects per contract; silent gap before each median 1.5 s, max 12.3 s; 1 s moves
    and off-quote trades stay above normal for 30-60 s afterwards
  - funding 0.1-1.4 bp per 8 h on average, paid only by positions open at 00, 08, 16 UTC
  - feed delay median 2-3 ms; worst 1% of trades up to 133 ms (2026)
  - book messages per day double from June 2026 while trading does not: a recording change
- Decisions:
  - book.reset_skip_s 30 -> 60 s; also drop samples whose target window crosses a reset
  - horizons stay 1, 5, 30 s
  - pool the 12 research days, measure moves and P&L in ticks, report per day and
    2025 vs 2026; holidays and weekends kept but marked
  - message counts are not comparable across June 2026, so never use them raw as features
  - order latency base stays 50 ms (feed delay is 2-3 ms; the grid tests 0, 50, 200, 500 ms)

## 2026-12-23 to 12-28: features and targets (Phase C)
- Rules in notebooks/features_design.md: one row per 100 ms photo on a full-day grid of
  864,000 slots; windows looked up by slot, never by row; features look back over
  (g - w, g], targets forward over (g, g + h]; NaN, never 0, where data is missing
- Targets y_1s, y_5s, y_30s: mid move in ticks, NaN when the window runs past the day, into
  a gap or across a reset (since_reset_s(g + h) < h); usable = 60 s or more after a reset
- Book features: spread, imbalances (1, 5, 25 levels), microprice, past moves, mid changes
  in 30 s, typical best-level size over 5 minutes
- Order-flow imbalance per book message (Cont, Kukanov, Stoikov 2014), counted in the same
  replay as the photos; photos re-run for the 24 day-files (~13 min): "no OFI" = resets on
  every day, so every snapshot block is one message and no side of the book ever emptied
- Trade flow by local_timestamp: tflow (aggressor balance, -1 to +1) and tvol (volume in
  typical queues) over 1, 5, 30 s
- `lobmm features` writes the Phase D table per contract and day; end-to-end leakage test:
  changing every photo and trade after a time T changes no feature at or before T
- `lobmm features` on the 24 day-files (4-6 s each): usable 99.1-99.9% of rows (each reset
  costs 60 s), every usable row has every feature, targets on 99.5-100% of usable rows
- notebooks/02_features_check.ipynb:
  - every bound holds; the spread is never 0 or negative; SOL has 100 photos (0.001%) with
    a spread below one tick, on 5 days, none after Feb 2026 (resting orders at 3-decimal
    prices; smallest 0.1 tick); XRP none. The first run's "at least 1 tick" check was too
    strict and was changed to "above 0"
  - ret_h at g + h = y_h at g on ~10.4M photo pairs per contract and horizon: 0 mismatches
  - correlation with the mid move over the same window: OFI median 0.79-0.86, trade flow
    0.39-0.53, all positive; OFI explains about two-thirds of the same-window move, as in
    Cont, Kukanov, Stoikov (2014); about 2 typical queues of net flow per tick
  - XRP's best queues are very lopsided (imb_1 piles up near -1 and +1); most 1 s windows
    have trades from one side only (tflow_1s at -1 or +1)

## 2026-12-28 to 12-30: signals, part 1 (Phase D: IC table and decay curve)
- Rules in notebooks/signals_design.md, set before any result: IC = Spearman rank
  correlation between a feature at g and y_h, on usable rows with a target; one IC per
  contract and day, since neighbouring rows overlap; t = mean / (std / sqrt(12)); a feature
  predicts when |t| >= 3 and its IC has the mean's sign on at least 10 of the 12 days
- IC table (src/lobmm/research/ic.py, notebooks/03_signals.ipynb), research days only:
  - 13 of 19 features pass at 1 s on both contracts; spread, mid changes, best-level size
    and tvol do not (IC about 0)
  - imb_1 leads: IC +0.312 (SOL, t = 32) / +0.319 (XRP) at 1 s, +0.222 / +0.244 at 5 s,
    +0.098 / +0.107 at 30 s; then imb_5, ofi_1s, ofi_5s, ret_1s, tflow_1s (+0.08 to +0.23
    at 1 s)
  - micro_ticks has imb_1's IC (the spread is almost always 1 tick); 2025 and 2026 agree in
    sign, 2026 weaker at 1 s
- Decay curve and ticks table (src/lobmm/research/decay.py, notebooks/03b_decay.ipynb):
  targets at 1, 2, 5, 10, 30, 60 s from the photos; imb_1 cut into 10 bins, one vote per day
  - the IC halves by 10 s for flow over the last seconds (ofi_1s, ret_1s, tflow_1s), by
    30 s for the book's shape (imb_1, imb_5, imb_25) and longer flow windows
  - imb_1's move arrives fast and stays: the extreme bins average 0.72 (SOL) / 0.82 (XRP)
    ticks after 1 s, 1.12 / 1.40 after 10 s, 1.18 / 1.48 after 60 s; more than half within
    1 s, 95% by 10 s, no reversal by 60 s. After 10 s the IC falls only by dilution
    (IC(60) / IC(10) about 0.4; sqrt(10/60) = 0.41)
  - the extreme bins (|imb_1| > 0.8) hold 15% (SOL) / 23% (XRP) of photos; there the next
    1 s move beats the half tick a quote earns: a SOL ask filled at imb_1 > 0.8 loses about
    0.6 ticks by 10 s
  - the move bends at the ends (at 1 s, middle bins about 0.10 ticks apart, the last one
    0.30), and the weighted mid under-reacts (+0.45 ticks at imb_1 = 0.9 vs +0.72 within
    1 s)
  - the average research day drifted down (every bin about -0.10 ticks at 60 s on XRP,
    growing with h): a trend, cancelled by comparing the top and bottom bins
- ic.py and decay.py: 30 tests; 25 planted bugs (7 + 18), all caught

## 2026-12-30: signals, part 2 (Phase D: walk-forward and the frozen S3 signal)
- Rules in notebooks/signals_design.md Q8, set before any model was fitted: target y_5s;
  18 features (l1_size_5min out: its level moves with the price); 9 expanding-window folds
  (train on days 1..k, test on day k + 1); the last training day picks ridge's penalty and
  LightGBM's number of trees, then both refit on all training days; clip bounds, means and
  stds only from the fitting rows; baseline = the best single feature on the training days,
  put in ticks by a one-feature fit
- src/lobmm/research/walkforward.py, notebooks/03c_walkforward.ipynb (about 4 minutes); 18
  tests, 34 planted bugs, all caught
- Out of sample, mean of the 9 test days (SOL / XRP):
  - IC: ridge +0.233 / +0.252, LightGBM +0.235 / +0.255, imb_1 alone +0.236 / +0.256
    (t 8-11); all three positive on every test day (+0.12 to +0.38)
  - R2 against no move: ridge 0.030 / 0.034, LightGBM 0.034 / 0.040, imb_1 alone 0.016 /
    0.020 (t 4-6 vs about 2): the other features size the move better without changing the
    order of the predictions
  - hit rate on photos where the mid moved within 5 s: 63.5-64.7% for all three
- Decision (Q8, on SOL): LightGBM beats ridge on 7 of 9 test days but imb_1 alone on only 2
  (XRP: 8 and 3), so S3 uses imb_1 alone, put in ticks by a one-feature fit
- The models lean on imb_1: with micro_ticks (the same signal) it carries 89% of LightGBM's
  gain on SOL (81% XRP), and early stopping keeps only 14-80 trees. Once the book is known,
  past moves and 30 s trade flow lean slightly the other way (small negative ridge weights)
- Frozen on all 12 research days: reports/s3_signal.json (settings, ridge and baseline
  numbers, SHA-256 of the LightGBM file); walk-forward predictions for days 4-12 kept for
  Phase F
- LightGBM 4.7 renamed eval_set to eval_X and eval_y; the wrapper uses the new names

## Next
- Phase E: the backtester (queue position, fills, 50 ms latency, fees); then Phase F,
  strategies S1, S2 and S3 (S3 leans its quotes on the frozen imb_1 signal)
- Resume: lobmm replaces the cross-momentum project
