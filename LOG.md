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

## Next
- Validate the rebuilt book against book_snapshot_25 (top 25 prices and sizes) on
  2026-07-01, then all 16 SOL days and XRP
