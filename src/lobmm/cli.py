"""Command line entry point: one command per pipeline stage.

uv run lobmm show-config
uv run lobmm download --day 2026-07-01 --symbols SOLUSDT XRPUSDT BTCUSDT
uv run lobmm convert --day 2026-07-01
uv run lobmm replay --day 2026-07-01 --symbol SOLUSDT
uv run lobmm validate --all-days --symbols SOLUSDT XRPUSDT
uv run lobmm sample --all-days --symbols SOLUSDT XRPUSDT
uv run lobmm features --all-days --symbols SOLUSDT XRPUSDT
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import yaml

from lobmm.config import DEFAULT_CONFIG, load_config


def _cmd_show_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(yaml.safe_dump(cfg, sort_keys=False))
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    from lobmm.data.download import download_day

    cfg = load_config(args.config)
    day = (
        dt.date.fromisoformat(args.day)
        if args.day
        else dt.date.fromisoformat(cfg["days"]["dev_day"])
    )
    symbols = args.symbols or cfg["market"]["candidates"]
    out = download_day(cfg, day, symbols)
    print(f"downloaded {day} for {', '.join(symbols)} into {out}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from lobmm.config import REPO_ROOT
    from lobmm.data.convert import convert_file, find_raw_files

    cfg = load_config(args.config)
    raw_dir = REPO_ROOT / cfg["data"]["raw_dir"]
    parquet_dir = REPO_ROOT / cfg["data"]["parquet_dir"]
    days = None if args.all_days else [args.day or cfg["days"]["dev_day"]]

    files = find_raw_files(raw_dir, days=days, symbols=args.symbols, data_types=args.types)
    if not files:
        print(f"no raw files found in {raw_dir} for days={days} symbols={args.symbols}")
        return 1

    total_raw = total_pq = 0.0
    for rf in files:
        res = convert_file(rf, parquet_dir, overwrite=args.overwrite, verify=args.verify)
        total_raw += res.raw_mb
        total_pq += res.parquet_mb
        status = "skip" if res.skipped else f"{res.seconds:6.1f}s"
        print(
            f"{rf.day} {rf.symbol:8s} {rf.data_type:20s} {res.rows:>12,} rows  "
            f"{res.raw_mb:8.1f} MB -> {res.parquet_mb:8.1f} MB  {status}"
        )
    ratio = total_pq / total_raw if total_raw else 0.0
    print(
        f"\n{len(files)} files: {total_raw:,.0f} MB csv.gz -> {total_pq:,.0f} MB parquet "
        f"({ratio:.0%} of the raw size)"
    )
    return 0


def _utc_time(us: int) -> str:
    """Microseconds since 1970 -> 'HH:MM:SS.mmm' (UTC)."""
    t = dt.datetime.fromtimestamp(us / 1e6, tz=dt.UTC)
    return t.strftime("%H:%M:%S.") + f"{t.microsecond // 1000:03d}"


def _cmd_replay(args: argparse.Namespace) -> int:
    from lobmm.book.replay import replay_day
    from lobmm.config import REPO_ROOT, ConfigError, get_price_unit, get_test_days, units_per_tick

    cfg = load_config(args.config)
    day = args.day or cfg["days"]["dev_day"]
    symbol = args.symbol or cfg["market"]["symbol"]
    if dt.date.fromisoformat(day) in get_test_days(cfg) and not args.allow_test_day:
        print(f"{day} is a locked test day: not opened (use --allow-test-day for the final run)")
        return 1
    try:
        unit, per_tick = get_price_unit(cfg, symbol), units_per_tick(cfg, symbol)
    except ConfigError as e:
        print(e)
        return 1

    print(f"replaying {symbol} {day} (price unit {unit}, {per_tick} per tick) ...")
    res = replay_day(REPO_ROOT / cfg["data"]["parquet_dir"], symbol, day, unit)

    book = res.book
    bid = f"{book.best_bid * unit:.10g}" if book.best_bid is not None else "none"
    ask = f"{book.best_ask * unit:.10g}" if book.best_ask is not None else "none"
    rate = res.rows / res.seconds / 1e6 if res.seconds else 0.0
    print(f"rows               {res.rows:>14,}")
    per_msg = res.rows / max(res.messages, 1)
    print(f"messages           {res.messages:>14,}   ({per_msg:.1f} rows each)")
    print(f"resets             {res.resets:>14,}   at {', '.join(map(_utc_time, res.reset_times))}")
    print(f"crossed messages   {res.crossed_messages:>14,}")
    for ts, seq, b, a in res.crossed_examples[:10]:
        print(f"    {_utc_time(ts)}  seq {seq:,}  bid {b * unit:.10g}  ask {a * unit:.10g}")
    if res.flag_flips_within_timestamp:
        print(f"snapshot flag flips inside one timestamp: {res.flag_flips_within_timestamp}")
    levels = f"{len(book.bids):,} bid and {len(book.asks):,} ask levels"
    print(f"final best bid/ask {bid} / {ask}   ({levels})")
    print(f"run time           {res.seconds:>14.1f} s   ({rate:.2f}M rows/s)")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from lobmm.book.validate import validate_day
    from lobmm.config import (
        REPO_ROOT,
        ConfigError,
        get_price_unit,
        get_research_days,
        get_test_days,
    )

    cfg = load_config(args.config)
    test_days = {d.isoformat() for d in get_test_days(cfg)}
    if args.all_days:
        days = [d.isoformat() for d in get_research_days(cfg)]
    else:
        days = [args.day or str(cfg["days"]["dev_day"])]
    locked = [d for d in days if d in test_days]
    if locked and not args.allow_test_day:
        print(f"{', '.join(locked)}: locked test day(s), not opened (final run: --allow-test-day)")
        return 1
    symbols = args.symbols or [cfg["market"]["symbol"]]
    try:
        units = {s: get_price_unit(cfg, s) for s in symbols}
    except ConfigError as e:
        print(e)
        return 1

    parquet_dir = REPO_ROOT / cfg["data"]["parquet_dir"]
    levels = cfg["book"]["top_n"]
    skip_s = cfg["book"]["reset_skip_s"]
    print(
        f"{'day':10}  {'symbol':8} {'rows':>12} {'messages':>10} {'resets':>6} {'crossed':>7} "
        f"{'answer rows':>11} {'compared':>10} {'mismatch':>8} {'match %':>9} "
        f"{'same-t':>7} {'unmatched':>9} {'near reset':>10} {'secs':>6}",
        flush=True,
    )
    totals = dict(rows=0, messages=0, answers=0, compared=0, mismatches=0, crossed=0)
    with_examples = []
    for symbol in symbols:
        unit = units[symbol]  # book prices are whole numbers of price units
        for day in days:
            rep, val = validate_day(parquet_dir, symbol, day, unit, levels, skip_s)
            rate = 100 * (val.compared - val.mismatches) / val.compared if val.compared else 0.0
            print(
                f"{day:10}  {symbol:8} {rep.rows:>12,} {rep.messages:>10,} {rep.resets:>6} "
                f"{rep.crossed_messages:>7,} {val.answer_rows:>11,} {val.compared:>10,} "
                f"{val.mismatches:>8,} {rate:>8.4f}% {val.skipped_same_time:>7,} "
                f"{val.unmatched_answers:>9,} {val.mismatches_near_reset:>10,} "
                f"{rep.seconds:>6.0f}",
                flush=True,
            )
            totals["rows"] += rep.rows
            totals["messages"] += rep.messages
            totals["answers"] += val.answer_rows
            totals["compared"] += val.compared
            totals["mismatches"] += val.mismatches
            totals["crossed"] += rep.crossed_messages
            if val.examples:
                with_examples.append((symbol, day, unit, val))

    if len(days) * len(symbols) > 1:
        print(
            f"\nall: {totals['rows']:,} rows, {totals['messages']:,} messages, "
            f"{totals['answers']:,} answer rows, {totals['compared']:,} messages compared, "
            f"{totals['mismatches']:,} mismatches, {totals['crossed']:,} crossed"
        )
    for symbol, day, unit, val in with_examples:
        print(f"\nfirst mismatches, {symbol} {day}:")
        for m in val.examples[:5]:
            ours = f"{m.ours[0] * unit:.10g} x {m.ours[1]}" if m.ours else "missing"
            theirs = f"{m.theirs[0] * unit:.10g} x {m.theirs[1]}"
            print(
                f"  {_utc_time(m.local_timestamp)} ({m.kind}, answer seq {m.answer_seq:,}) "
                f"{m.side} level {m.level}: ours {ours}, answer key {theirs}"
            )
    return 0


def _days_to_run(args: argparse.Namespace, cfg: dict) -> list[str] | None:
    """--all-days = research days; otherwise --day or dev_day. None if a locked day is refused."""
    from lobmm.config import get_research_days, get_test_days

    if args.all_days:
        days = [d.isoformat() for d in get_research_days(cfg)]
    else:
        days = [args.day or str(cfg["days"]["dev_day"])]
    test_days = {d.isoformat() for d in get_test_days(cfg)}
    locked = [d for d in days if d in test_days]
    if locked and not args.allow_test_day:
        print(f"{', '.join(locked)}: locked test day(s), not opened (final run: --allow-test-day)")
        return None
    return days


def _cmd_sample(args: argparse.Namespace) -> int:
    from lobmm.book.sample import sample_day
    from lobmm.config import REPO_ROOT, ConfigError, get_price_unit

    cfg = load_config(args.config)
    days = _days_to_run(args, cfg)
    if days is None:
        return 1
    symbols = args.symbols or [cfg["market"]["symbol"]]
    try:
        units = {s: get_price_unit(cfg, s) for s in symbols}
    except ConfigError as e:
        print(e)
        return 1

    parquet_dir = REPO_ROOT / cfg["data"]["parquet_dir"]
    interim_dir = REPO_ROOT / cfg["data"]["interim_dir"]
    interval_ms = cfg["sampling"]["interval_ms"]
    print(
        f"{'day':10}  {'symbol':8} {'photos':>9} {'before 1st':>10} {'in gaps':>8} "
        f"{'resets':>6} {'no OFI':>6} {'messages':>10} {'secs':>5}",
        flush=True,
    )
    for symbol in symbols:
        for day in days:
            rep, st, _ = sample_day(
                parquet_dir,
                interim_dir,
                symbol,
                day,
                units[symbol],
                interval_ms=interval_ms,
                levels=cfg["sampling"]["levels"],
                depth_levels=cfg["book"]["top_n"],
            )
            print(
                f"{day:10}  {symbol:8} {st.photos:>9,} {st.before_first:>10,} {st.in_gaps:>8,} "
                f"{rep.resets:>6} {st.no_ofi:>6} {rep.messages:>10,} {rep.seconds:>5.0f}",
                flush=True,
            )
    print(f"\nsaved to {interim_dir / 'samples'} (one Parquet file per contract and day)")
    print("no OFI = messages with no fair 'before' for OFI; expected to equal resets")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    import time

    from lobmm.config import REPO_ROOT, ConfigError, get_tick_size
    from lobmm.research import dataset
    from lobmm.research.targets import target_column

    cfg = load_config(args.config)
    days = _days_to_run(args, cfg)
    if days is None:
        return 1
    symbols = args.symbols or [cfg["market"]["symbol"]]
    try:
        ticks = {s: get_tick_size(cfg, s) for s in symbols}
    except ConfigError as e:
        print(e)
        return 1

    parquet_dir = REPO_ROOT / cfg["data"]["parquet_dir"]
    interim_dir = REPO_ROOT / cfg["data"]["interim_dir"]
    horizons = cfg["sampling"]["horizons_s"]
    ys = [target_column(h) for h in horizons]
    print(
        f"{'day':10}  {'symbol':8} {'rows':>9} {'usable%':>8} {'feats%':>7} "
        + " ".join(f"{y + '%':>7}" for y in ys)
        + f" {'secs':>5}",
        flush=True,
    )
    for symbol in symbols:
        for day in days:
            start = time.perf_counter()
            try:
                rows, _ = dataset.features_day(
                    parquet_dir,
                    interim_dir,
                    symbol,
                    day,
                    ticks[symbol],
                    horizons_s=horizons,
                    interval_ms=cfg["sampling"]["interval_ms"],
                    reset_skip_s=cfg["book"]["reset_skip_s"],
                )
            except (FileNotFoundError, ValueError) as e:
                print(f"{day} {symbol}: {e}")
                return 1
            usable = rows["usable"].to_numpy()
            features = rows.drop(columns=["t", "usable", *ys])
            complete = features[usable].notna().all(axis=1).mean() if usable.any() else 0.0
            have = [rows.loc[usable, y].notna().mean() if usable.any() else 0.0 for y in ys]
            print(
                f"{day:10}  {symbol:8} {len(rows):>9,} {100 * usable.mean():>8.2f} "
                f"{100 * complete:>7.2f} "
                + " ".join(f"{100 * x:>7.2f}" for x in have)
                + f" {time.perf_counter() - start:>5.0f}",
                flush=True,
            )
    print(f"\nsaved to {interim_dir / 'features'} (one Parquet file per contract and day)")
    print("usable% = rows 60 s or more after a reset; feats% and y_h% are shares of usable rows")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lobmm", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to a YAML config")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("show-config", help="validate and print the config")
    p.set_defaults(func=_cmd_show_config)

    p = sub.add_parser("download", help="download one free Tardis day")
    p.add_argument("--day", help="YYYY-MM-01 (default: days.dev_day in the config)")
    p.add_argument("--symbols", nargs="+", help="default: market.candidates in the config")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("convert", help="convert raw CSV.gz files to Parquet")
    p.add_argument("--day", help="YYYY-MM-DD (default: days.dev_day in the config)")
    p.add_argument("--all-days", action="store_true", help="convert every downloaded day")
    p.add_argument("--symbols", nargs="+", help="default: every symbol found")
    p.add_argument("--types", nargs="+", help="data types (default: all found)")
    p.add_argument("--overwrite", action="store_true", help="redo files that already exist")
    p.add_argument("--verify", action="store_true", help="recount CSV rows (slow, thorough)")
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("replay", help="rebuild the order book for one day and report on it")
    p.add_argument("--day", help="YYYY-MM-DD (default: days.dev_day in the config)")
    p.add_argument("--symbol", help="default: market.symbol in the config")
    p.add_argument("--allow-test-day", action="store_true", help="only for the final run")
    p.set_defaults(func=_cmd_replay)

    p = sub.add_parser("validate", help="rebuild the book and check it against book_snapshot_25")
    p.add_argument("--day", help="YYYY-MM-DD (default: days.dev_day in the config)")
    p.add_argument("--all-days", action="store_true", help="every research day")
    p.add_argument("--symbols", nargs="+", help="default: market.symbol in the config")
    p.add_argument("--allow-test-day", action="store_true", help="only for the final run")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("sample", help="photograph the rebuilt book every 100 ms and save it")
    p.add_argument("--day", help="YYYY-MM-DD (default: days.dev_day in the config)")
    p.add_argument("--all-days", action="store_true", help="every research day")
    p.add_argument("--symbols", nargs="+", help="default: market.symbol in the config")
    p.add_argument("--allow-test-day", action="store_true", help="only for the final run")
    p.set_defaults(func=_cmd_sample)

    p = sub.add_parser("features", help="features, usable and targets for every 100 ms photo")
    p.add_argument("--day", help="YYYY-MM-DD (default: days.dev_day in the config)")
    p.add_argument("--all-days", action="store_true", help="every research day")
    p.add_argument("--symbols", nargs="+", help="default: market.symbol in the config")
    p.add_argument("--allow-test-day", action="store_true", help="only for the final run")
    p.set_defaults(func=_cmd_features)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
