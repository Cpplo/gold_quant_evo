"""Read-only health and position-parity report for the v001 paper soak.

The default mode reads only the paper SQLite ledger and wrapper logs. Optional
--verify-entry-sizing uses public Binance market data only (no API credentials).
This tool never enables the task or submits orders.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

import ccxt
import numpy as np
import pandas as pd

from strategies.v001 import Donchian120_48LS48Tv16Cap80


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "archive" / "execution_paper.sqlite3"
LOG_DIR = ROOT / "logs"
SYMBOL = "PAXG/USDT:USDT"
HOUR = pd.Timedelta(hours=1)
HOUR_MS = 3_600_000
BAR_LIMIT = 160
COMPLETED_RE = re.compile(r"Completed paper cycle on closed bar (\S+)")
DUPLICATE_RE = re.compile(r"latest closed bar was already processed")
EXIT_RE = re.compile(r"Finished with exit code (-?\d+)")
START_RE = re.compile(r"^\[([^]]+Z)\] Starting hourly paper run")
DECISION_EVENTS = {
    "flat_no_signal",
    "strategy_entry",
    "strategy_exit",
    "hold_entry_locked_position",
    "drawdown_kill_switch",
    "kill_switch_flatten",
    "strategy_entry_error",
    "strategy_exit_error",
    "position_reconciliation_halt",
}


def read_ledger() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Paper ledger does not exist: {DB_PATH}")
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        state_row = connection.execute("SELECT * FROM bot_state WHERE id=1").fetchone()
        if state_row is None or state_row["mode"] != "paper":
            raise RuntimeError("Paper database is missing its expected paper state")
        events = [dict(row) for row in connection.execute(
            "SELECT * FROM execution_ledger WHERE mode='paper' ORDER BY id"
        )]
    return dict(state_row), events


def read_logs() -> tuple[list[str], list[str], list[int], int, list[pd.Timestamp]]:
    completed_bars: list[str] = []
    errors: list[str] = []
    exit_codes: list[int] = []
    duplicate_skips = 0
    starts: list[pd.Timestamp] = []
    for path in sorted(LOG_DIR.glob("paper_*.log")) if LOG_DIR.exists() else []:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            match = COMPLETED_RE.search(line)
            if match:
                completed_bars.append(match.group(1))
            if DUPLICATE_RE.search(line):
                duplicate_skips += 1
            match = START_RE.search(line)
            if match:
                starts.append(pd.Timestamp(match.group(1)))
            match = EXIT_RE.search(line)
            if match:
                exit_codes.append(int(match.group(1)))
            if any(token in line for token in (
                "Startup blocked (", "Cycle failed (", "Kill-switch flatten failed (",
                "position mismatch", "strategy_entry_error", "strategy_exit_error",
            )):
                errors.append(f"{path.name}: {line.strip()[-220:]}")
    return completed_bars, errors, exit_codes, duplicate_skips, starts


def check_locked_quantities(events: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    locked_quantity: float | None = None
    for event in events:
        kind = event["event"]
        quantity = event.get("quantity")
        if kind in {"strategy_entry", "reconciled_existing_position"} and quantity is not None:
            locked_quantity = abs(float(quantity))
        elif kind == "hold_entry_locked_position" and quantity is not None and locked_quantity is not None:
            observed = abs(float(quantity))
            tolerance = max(1e-8, locked_quantity * 1e-6)
            if abs(observed - locked_quantity) > tolerance:
                problems.append(
                    f"{event['bar_ts']}: held quantity {observed:.12g} differs from entry lock {locked_quantity:.12g}"
                )
        elif kind in {"strategy_exit", "kill_switch_flatten", "external_position_close"}:
            locked_quantity = None
    return problems


def verify_entry_sizes(events: list[dict[str, Any]]) -> list[str]:
    entries = [row for row in events if row["event"] == "strategy_entry"]
    if not entries:
        print("Entry-size check: no v001 Demo entries yet; nothing to compare.")
        return []

    exchange = ccxt.binanceusdm({"enableRateLimit": True, "options": {"defaultType": "future"}})
    strategy = Donchian120_48LS48Tv16Cap80()
    problems: list[str] = []
    try:
        exchange.load_markets()
        market = exchange.market(SYMBOL)
        contract_size = float(market.get("contractSize") or 1.0)
        for entry in entries:
            bar_ts = pd.Timestamp(entry["bar_ts"])
            if bar_ts.tzinfo is None:
                problems.append(f"{entry['bar_ts']}: entry bar has no timezone")
                continue
            start_ms = int((bar_ts - pd.Timedelta(hours=BAR_LIMIT - 1)).timestamp() * 1000)
            rows = exchange.fetch_ohlcv(SYMBOL, timeframe="1h", since=start_ms, limit=BAR_LIMIT)
            bars = pd.DataFrame(rows, columns=["timestamp_ms", "open", "high", "low", "close", "volume"])
            bars["timestamp"] = pd.to_datetime(bars["timestamp_ms"], unit="ms", utc=True)
            bars = bars.drop_duplicates("timestamp").set_index("timestamp").sort_index()
            if len(bars) != BAR_LIMIT or bars.index[-1] != bar_ts:
                problems.append(f"{entry['bar_ts']}: public replay did not return the exact 160-bar entry window")
                continue
            bars["funding_rate"] = 0.0  # v001 does not use funding_rate
            frame = bars[["open", "high", "low", "close", "volume", "funding_rate"]].astype(float)
            signal = float(strategy.generate_signals(frame).iloc[-1])
            if abs(signal) <= 1e-12:
                problems.append(f"{entry['bar_ts']}: v001 replay was flat at the recorded entry bar")
                continue
            equity = float(entry["equity"])
            reference_close = float(entry["reference_close"])
            raw_quantity = equity * abs(signal) / (reference_close * contract_size)
            expected_quantity = float(exchange.amount_to_precision(SYMBOL, raw_quantity))
            actual_quantity = abs(float(entry["quantity"]))
            tolerance = max(1e-8, expected_quantity * 0.005)
            if abs(actual_quantity - expected_quantity) > tolerance:
                problems.append(
                    f"{entry['bar_ts']}: order quantity {actual_quantity:.12g} differs from replay/precision {expected_quantity:.12g}"
                )
            rvol = (
                frame["close"].pct_change().rolling(72).std().shift(1).iloc[-1] * math.sqrt(8760.0)
            )
            print(
                f"Entry {entry['bar_ts']}: signal={signal:+.4f}, rvol72_ann={float(rvol):.6f}, "
                f"expected_qty={expected_quantity:.8g}, ledger_qty={actual_quantity:.8g}"
            )
    except Exception as exc:
        problems.append(f"Public entry replay failed ({type(exc).__name__})")
    finally:
        exchange.close()
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only 72-hour v001 paper soak/parity check")
    parser.add_argument("--hours", type=int, default=72, help="Expected soak duration in hours")
    parser.add_argument(
        "--verify-entry-sizing",
        action="store_true",
        help="Replay any recorded entries using public Binance candles and current public lot precision",
    )
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error("--hours must be positive")

    state, events = read_ledger()
    log_bars, log_errors, exit_codes, duplicate_skips, starts = read_logs()
    elapsed: pd.Timedelta | None = None
    if starts:
        elapsed = pd.Timestamp.now(tz="UTC") - min(starts)
    db_bars = sorted({row["bar_ts"] for row in events})
    duplicate_completions = [bar for bar, count in Counter(log_bars).items() if count > 1]

    gaps: list[str] = []
    if db_bars:
        timestamps = pd.DatetimeIndex(pd.to_datetime(db_bars, utc=True)).sort_values()
        expected = pd.date_range(timestamps[0], timestamps[-1], freq=HOUR)
        gaps = [ts.isoformat() for ts in expected.difference(timestamps)]

    repeated_event_rows = [
        (bar, kind, count)
        for bar, grouped in _group_events_by_bar(events).items()
        for kind, count in Counter(row["event"] for row in grouped).items()
        if count > 1
    ]
    groups = _group_events_by_bar(events)
    malformed_bar_events = []
    for bar, grouped in groups.items():
        decisions = [row["event"] for row in grouped if row["event"] in DECISION_EVENTS]
        # The drawdown event and its flatten event are a single expected kill-switch action.
        valid_kill_pair = decisions == ["drawdown_kill_switch", "kill_switch_flatten"]
        if len(decisions) != 1 and not valid_kill_pair:
            malformed_bar_events.append((bar, decisions))
    logged_without_ledger = sorted(set(log_bars).difference(db_bars))
    parity_problems = check_locked_quantities(events)
    sizing_problems = verify_entry_sizes(events) if args.verify_entry_sizing else []

    print(f"Ledger bars: {len(db_bars)} | wrapper starts: {len(starts)} | completed bars in logs: {len(log_bars)}")
    if db_bars:
        print(f"Ledger span: {db_bars[0]} -> {db_bars[-1]}")
    if elapsed is None:
        print("Scheduled soak elapsed: waiting for the first wrapper run")
    else:
        print(f"Scheduled soak elapsed: {elapsed} / {timedelta(hours=args.hours)}")
    print(f"Runner state: halted={bool(state['halted'])}, target={float(state['locked_target']):+.4f}, quantity={float(state['position_qty']):.12g}")
    print(f"Duplicate-bar skip messages: {duplicate_skips}; duplicate completed cycles: {len(duplicate_completions)}")
    print(f"Repeated same-event ledger rows: {len(repeated_event_rows)}")
    print(f"Bars without exactly one decision event: {len(malformed_bar_events)}")
    print(f"Completed log bars absent from ledger: {len(logged_without_ledger)}")
    print(f"Nonzero wrapper exits: {sum(code != 0 for code in exit_codes)}")
    print(f"Operational errors: {len(log_errors)}; hourly ledger gaps: {len(gaps)}")

    problems: list[str] = []
    if bool(state["halted"]):
        problems.append("SQLite state is halted")
    if gaps:
        problems.append("Ledger has missing hourly bars")
    if duplicate_completions:
        problems.append("Wrapper logs show duplicate completed processing for a bar")
    if repeated_event_rows:
        problems.append("SQLite contains repeated identical event rows for a bar")
    if malformed_bar_events:
        problems.append("A ledger bar is missing a unique decision event")
    if logged_without_ledger:
        problems.append("A completed wrapper cycle has no matching SQLite ledger bar")
    if any(code != 0 for code in exit_codes) or log_errors:
        problems.append("Logs contain a failed run or operational error")
    if len(starts) > len(exit_codes):
        problems.append("A wrapper start has no recorded completion/exit code")
    if parity_problems:
        problems.extend(parity_problems)
    if sizing_problems:
        problems.extend(sizing_problems)

    if problems:
        print("Soak check: REVIEW REQUIRED")
        for problem in problems:
            print(f"- {problem}")
        return 1

    if not events:
        print("Soak check: no paper ledger events yet")
    elif elapsed is None or elapsed < timedelta(hours=args.hours):
        print("Soak check: IN PROGRESS; no failures or parity issues detected in recorded data")
    else:
        print("Soak check: COMPLETE; no failures or parity issues detected in recorded data")
    return 0


def _group_events_by_bar(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[event["bar_ts"]].append(event)
    return grouped


if __name__ == "__main__":
    raise SystemExit(main())
