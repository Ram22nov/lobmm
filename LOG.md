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

## Next
- Implement OrderBook (tests in tests/test_book.py), then replay a full SOL day and validate
  against book_snapshot_25
