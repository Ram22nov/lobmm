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

## Next
- Market facts: spread, depth and mid-price moves per day; the June 2026 change;
  reset gap -> book.reset_skip_s
