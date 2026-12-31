# lobmm: signal-aware market making on crypto order books

![CI](https://github.com/Ram22nov/lobmm/actions/workflows/ci.yml/badge.svg)

Can a market maker lose less to better-informed traders by reading the order book? This project
rebuilds the Binance USD-M futures book from tick data, measures how well the book predicts the
next 1 to 60 seconds of price, and then tests whether quoting around that signal helps.

**Status, 30 December 2026:** the order book, the features and the signal research are done. The
backtester and the three quoting strategies come next, so there are no P&L results yet.

## Results so far

Twelve research days (the first of each month, August 2025 to July 2026) on SOLUSDT, with XRPUSDT
as a check. Four later days are locked away for one final test and have not been opened.

| Question | Answer |
| --- | --- |
| Is the rebuilt book correct? | Yes. 43.0 million messages were checked against 39.7 million Tardis snapshots, top 25 levels on both sides, with 0 mismatches. |
| What predicts the next second? | 13 of 19 features pass a rule set in advance. The queue imbalance at the best price leads: rank correlation (IC) of 0.31 with the next move, t = 32 across days. |
| How fast does the signal fade? | About 60% of the predicted move arrives within 1 second and 95% within 10. It does not reverse within 60 seconds. |
| Do ridge or LightGBM on 18 features beat that one feature? | Not at ranking moves: out-of-sample IC of 0.233 and 0.235, against 0.236 for the imbalance alone. They do size moves better: R² of 0.030 and 0.034, against 0.016. |

The first row covers both contracts. The other numbers are for SOLUSDT, and XRPUSDT tells the same
story.

**Why a market maker should care.** The spread is one tick almost all the time, so a filled quote
earns half a tick against the mid. The queue imbalance is (bid size − ask size) / (bid size + ask
size) at the best prices, so it runs from −1 to 1. When it is above 0.8, the mid rises by 0.72 ticks
in the next second and 1.12 ticks in ten. An offer filled at that moment loses about 0.6 ticks,
before fees. SOLUSDT spends 15% of its time at one extreme or the other.

The charts behind these numbers are in the notebooks for [signals](notebooks/03_signals.ipynb),
[decay](notebooks/03b_decay.ipynb) and [walk-forward](notebooks/03c_walkforward.ipynb).

## How the results are checked

- The rules for what counts as a signal, and for choosing a model, were written down
  [before any result](notebooks/signals_design.md). By those rules the strategy uses the single
  feature, not LightGBM.
- Walk-forward only: train on days 1 to k, test on day k + 1. Clip bounds, scaling and tuning come
  from the training days.
- One IC per day, with t-statistics across days, because rows 100 ms apart are near copies.
- A leakage test changes every book photo and trade after a time T, and checks that no feature at
  or before T changes.
- The four locked test days are August to November 2026. The `validate`, `sample` and `features`
  commands refuse them unless `--allow-test-day` is given. They will be used once, on 17 January
  2027.

The [work log](LOG.md) has every step, including what went wrong.

## What comes next

- An event-driven backtester: queue position, fills, 50 ms latency, fees.
- Three strategies: symmetric quotes, quotes that lean against inventory, and quotes that also lean
  on the signal.
- P&L split into spread earned, adverse selection, inventory and fees, over a grid of fees and
  delays.

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for you.

```bash
uv sync                      # create .venv and install pinned dependencies
uv run pre-commit install    # lint on every commit
uv run pytest                # 531 tests, a few seconds, no data needed
uv run lobmm show-config     # validate and print configs/base.yaml
```

## Pipeline

```bash
uv run lobmm download --day 2026-07-01                          # one Tardis day (repeat per day)
uv run lobmm convert --all-days                                 # every downloaded day to Parquet
uv run lobmm validate --all-days --symbols SOLUSDT XRPUSDT      # rebuilt book vs Tardis top 25
uv run lobmm sample --all-days --symbols SOLUSDT XRPUSDT        # 100 ms photos + order-flow imbalance
uv run lobmm features --all-days --symbols SOLUSDT XRPUSDT      # features and targets per photo
```

Then run the notebooks in order: [market facts](notebooks/01_market_facts.ipynb)
([part 2](notebooks/01b_market_facts_part2.ipynb)), [features](notebooks/02_features_check.ipynb),
[signals](notebooks/03_signals.ipynb), [decay](notebooks/03b_decay.ipynb) and
[walk-forward](notebooks/03c_walkforward.ipynb).

## Data

Free first-of-month [Tardis.dev](https://tardis.dev) files for Binance USD-M perpetual futures:
`incremental_book_L2`, `book_snapshot_25`, `trades`, `derivative_ticker`. No API key is needed.
Data lives in `data/` and is never committed.

## Layout

```
configs/            YAML: market, days, fees, latency, strategy settings
src/lobmm/
  data/             download, convert to Parquet
  book/             order-book rebuild, validation, 100 ms photos, order-flow imbalance
  features/         imbalance, microprice, past moves, trade flow
  research/         targets, IC table, decay, walk-forward models
  analysis/         market facts, feature checks (P&L split to come)
  strategy/         quoting rules (to come)
  backtest/         event loop, fills, latency, fees (to come)
  cli.py            one command per stage
notebooks/          results and design notes; pipeline logic lives in src/
tests/              pytest suite, run by GitHub Actions
reports/            the frozen signal; figures to come
```
