# Order-book rebuild: design note

## Q1. Storing each side
Choice: dict of integer ticks -> size (73.64 -> 7364, using round(price / tick), never int()).
Why: dicts are fast to find and modify; integer ticks are exact, while float arithmetic is not (73.64 - 0.01 != 73.63 exactly).

## Q2. Best bid / best ask
Choice: track the best and update it only when needed.
Why: most updates cost nothing; a full scan of one side (~1,000 levels) happens only when the best level is removed. Scanning after every message would be ~2.8 billion steps a day.

## Q3. Snapshot resets
Choice: when a snapshot block starts (snapshot row after a normal row), clear both sides, then apply the snapshot rows with the normal rule.
Why: 9 starts per day (start of file + 8 recorder reconnects); without clearing, stale levels would stay forever.

## Q4. Applying a row
amount = 0 -> remove the level if present; do nothing if it is not there.
amount > 0 -> set the level to exactly that size (add or overwrite); amount is the new total, not a change.
Inside snapshots -> same rule. Zeros usually do nothing (book just cleared), but they still remove a level set earlier in the same block.

## Q5. When to check best bid < best ask
Choice: apply rows one at a time in seq order, but check after each whole message (same local_timestamp).
Why: 95% of messages have 2+ rows (max 387); the book can look crossed halfway through a message (e.g. 73.66 switching from bid to ask).

## Q6. Crossed after a whole message
Choice: log it (time, seq, prices) and continue; count how often it happens.
Why: it should never happen (answer key never crossed). Rare and near resets = data gap; spread through the day = a bug to fix. Never silently drop levels.

## Q7. Matching against book_snapshot_25
Choice: match on local_timestamp (after applying the message with local time t, compare with the last snapshot row with local time t); confirm on a sample against timestamp.
Why: snapshot rows are built from the same messages, so they should carry the same timestamps.

## Q8. The seconds around a reset
Choice: the rebuild processes every row and records reset times; features and the backtester skip a window after each reset (config book.reset_skip_s, start at 30 s; tune after measuring the gap).
Update 2026-12-22 (market facts): set to 60 s. Gaps before reconnects were up to 12 s, and 1 s moves and off-quote trades stayed above normal for 30-60 s after a reconnect.
Why: the feed was disconnected before each reset, and book/trade times look out of step right after a snapshot.

## Q9. Speed
At ~1M rows/s: one SOL day ~28 s; 16 days ~7.5 min. Real pure Python may be 0.3-1M rows/s.
Plan: pure Python first and time one day; switch to Numba (compiles Python loops to machine code, works best with arrays and integers) if one day takes more than ~5 min, or when the backtester needs many replays.
