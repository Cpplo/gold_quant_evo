"""Guarded hourly v001 executor with separate Binance demo and live clients.

Default invocation is a single paper/demo cycle. Live orders require a command
line confirmation, a separate environment opt-in, live-only API keys, and a
passing one-shot sealed OOS audit. This module never reads keys from source.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import ccxt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from core.contract import BaseStrategy


ROOT = Path(__file__).resolve().parent
STRATEGY_PATH = ROOT / "strategies" / "v001.py"
AUDIT_REPORT = ROOT / "archive" / "oos_audit_v002.json"
SYMBOL = "PAXG/USDT:USDT"
TIMEFRAME = "1h"
HOUR_MS = 3_600_000
BAR_LIMIT = 160
MAX_POSITION_FRACTION = 0.80
MAX_EXCHANGE_LEVERAGE = 2
MAX_DRAWDOWN_FRACTION = 0.15
MAX_BAR_STALENESS = timedelta(minutes=20)
POSITION_EPS = 1e-10
EXPECTED_V001_SHA256 = "7aa34b0515a7d9a847abe6ad75608a4eb28512cb0a7f29d9da36b681f32f2e74"

LOGGER = logging.getLogger("gold_quant.live_runner")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_error(exc: BaseException) -> str:
    """Return an exception class only; never log URLs, headers, or credentials."""
    return type(exc).__name__


def _strategy_hash() -> str:
    return hashlib.sha256(STRATEGY_PATH.read_bytes()).hexdigest()


def load_verified_v001() -> BaseStrategy:
    if not STRATEGY_PATH.is_file():
        raise FileNotFoundError("strategies/v001.py is missing")
    digest = _strategy_hash()
    if digest != EXPECTED_V001_SHA256:
        raise RuntimeError(f"v001 hash mismatch; expected frozen strategy, found sha256:{digest}")

    spec = importlib.util.spec_from_file_location("frozen_v001", STRATEGY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the frozen v001 strategy")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    subclasses = [
        obj for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, BaseStrategy) and obj is not BaseStrategy
    ]
    if len(subclasses) != 1:
        raise RuntimeError(f"Expected one BaseStrategy subclass in v001, found {len(subclasses)}")
    strategy = subclasses[0]()
    if strategy.version != "v001" or strategy.name != "donchian_120_48_ls_volscale_tv16_cap80":
        raise RuntimeError("Frozen strategy metadata does not match the promoted v001")
    return strategy


def _closed_bars(exchange: ccxt.Exchange, symbol: str, now_ms: int) -> pd.DataFrame:
    # Ask for one extra so dropping the currently forming hour still leaves 160.
    raw = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=BAR_LIMIT + 1)
    frame = pd.DataFrame(raw, columns=["bar_open_ms", "open", "high", "low", "close", "volume"])
    if frame.empty:
        raise RuntimeError(f"No recent candles returned for {symbol}")
    frame = frame[frame["bar_open_ms"] + HOUR_MS <= now_ms].copy()
    frame["timestamp"] = pd.to_datetime(frame["bar_open_ms"], unit="ms", utc=True)
    frame = frame.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    if len(frame) < BAR_LIMIT:
        raise RuntimeError(f"Only {len(frame)} closed bars available for {symbol}; need {BAR_LIMIT}")
    frame = frame.tail(BAR_LIMIT)
    gaps = frame.index.to_series().diff().dropna()
    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise RuntimeError(f"Hourly candle gap detected for {symbol}")
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    if not np.isfinite(frame[["open", "high", "low", "close", "volume"]].to_numpy()).all():
        raise RuntimeError(f"Non-finite OHLCV values in {symbol} candles")
    return frame[["open", "high", "low", "close", "volume"]]


def fetch_closed_1h_frame(public_usdm: ccxt.Exchange, limit: int = BAR_LIMIT) -> pd.DataFrame:
    if limit != BAR_LIMIT:
        raise ValueError("v001 live warmup is pinned to exactly 160 closed hourly bars")
    now = utc_now()
    now_ms = int(now.timestamp() * 1000)
    paxg = _closed_bars(public_usdm, SYMBOL, now_ms)
    frame = paxg.copy()
    frame["funding_rate"] = 0.0
    since_ms = int(frame.index[0].timestamp() * 1000)
    paxg_funding = public_usdm.fetch_funding_rate_history(SYMBOL, since=since_ms, limit=1000)
    if paxg_funding:
        rates = pd.DataFrame(
            {
                "timestamp": [item["timestamp"] for item in paxg_funding],
                "funding_rate": [float(item["fundingRate"]) for item in paxg_funding],
            }
        )
        rates["timestamp"] = pd.to_datetime(rates["timestamp"], unit="ms", utc=True).dt.floor("h")
        rates = rates.drop_duplicates("timestamp", keep="last").set_index("timestamp")["funding_rate"]
        frame["funding_rate"] = rates.reindex(frame.index).fillna(0.0)
    if frame.isna().any().any():
        raise RuntimeError("PAXG/BTC hourly data does not align without missing values")
    latest_close_time = frame.index[-1] + pd.Timedelta(hours=1)
    if now - latest_close_time.to_pydatetime() > MAX_BAR_STALENESS:
        raise RuntimeError("Latest closed candle is stale; refusing to act on delayed market data")
    if frame.index[-1] + pd.Timedelta(hours=1) > pd.Timestamp(now):
        raise RuntimeError("Current, incomplete hour candle reached the strategy frame")
    return frame


def make_public_client() -> ccxt.binanceusdm:
    client = ccxt.binanceusdm({"enableRateLimit": True, "options": {"defaultType": "future"}})
    client.load_markets()
    if SYMBOL not in client.markets:
        raise RuntimeError("Mainnet market metadata is missing the PAXG USD-M symbol")
    return client


def _required_env(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    lowered = value.lower()
    if not value or any(token in lowered for token in ("your_", "placeholder", "changeme", "replace_me", "xxx")):
        raise RuntimeError(f"Required environment setting {name} is empty or a placeholder")
    return value


def make_exec_client(mode: str) -> ccxt.binanceusdm:
    if mode == "paper":
        api_key = _required_env("BINANCE_DEMO_API_KEY")
        api_secret = _required_env("BINANCE_DEMO_API_SECRET")
    else:
        api_key = _required_env("BINANCE_LIVE_API_KEY")
        api_secret = _required_env("BINANCE_LIVE_API_SECRET")
        if os.getenv("ENABLE_LIVE_TRADING", "").strip() != "I_ACCEPT_LIVE_ORDER_RISK":
            raise RuntimeError("Live mode requires ENABLE_LIVE_TRADING=I_ACCEPT_LIVE_ORDER_RISK")

    client = ccxt.binanceusdm({
        "apiKey": api_key,
        "secret": api_secret,
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })
    if mode == "paper":
        client.enable_demo_trading(True)
        fapi_host = client.urls["api"]["fapiPrivate"]
        if "demo-fapi.binance.com" not in fapi_host:
            raise RuntimeError("Paper client did not resolve to Binance USD-M demo host")
    else:
        fapi_host = client.urls["api"]["fapiPrivate"]
        if "fapi.binance.com" not in fapi_host or "demo-fapi" in fapi_host:
            raise RuntimeError("Live client endpoint guard failed")

    markets = client.load_markets()
    market = markets.get(SYMBOL)
    if market is None or market.get("active") is False:
        raise RuntimeError("PAXG USD-M market is not active on the selected execution backend")
    return client


def verify_oos_audit() -> None:
    current_strategy_hash = _strategy_hash()
    if current_strategy_hash != EXPECTED_V001_SHA256:
        raise RuntimeError("Current strategies/v001.py hash does not match the frozen v001")
    if not AUDIT_REPORT.is_file():
        raise RuntimeError("Paper/live execution is locked until the one-shot sealed OOS report validates v001")
    report = json.loads(AUDIT_REPORT.read_text(encoding="utf-8"))
    if (
        report.get("audit") != "single_final_sealed_oos"
        or report.get("score_start_exclusive_utc") != "2026-09-24T21:00:00+00:00"
    ):
        raise RuntimeError("Sealed OOS report does not identify the pinned final audit interval")
    strategies = report.get("strategies") or {}
    v001_report = strategies.get("v001") or {}
    if (
        v001_report.get("strategy_version") != "v001"
        or v001_report.get("strategy_code_hash") != "sha256:" + current_strategy_hash
    ):
        raise RuntimeError("Sealed OOS report does not match the frozen v001 strategy")
    warmup = report.get("warmup") or {}
    if warmup.get("source") != "development_v3_only" or warmup.get("rows") != 150:
        raise RuntimeError("Sealed OOS report does not record the required 150-bar dev-only warmup")
    metrics = v001_report.get("metrics") or {}
    stress = v001_report.get("stress_2x_cost_metrics") or {}
    if (
        not isinstance(metrics.get("sharpe_ratio"), (int, float))
        or not np.isfinite(metrics["sharpe_ratio"])
        or metrics["sharpe_ratio"] <= 0.0
        or not isinstance(metrics.get("max_drawdown_pct"), (int, float))
        or not np.isfinite(metrics["max_drawdown_pct"])
        or metrics["max_drawdown_pct"] <= -15.0
        or not isinstance(stress.get("sharpe_ratio"), (int, float))
        or not np.isfinite(stress["sharpe_ratio"])
        or stress["sharpe_ratio"] <= 0.0
        or not isinstance(stress.get("max_drawdown_pct"), (int, float))
        or not np.isfinite(stress["max_drawdown_pct"])
        or stress["max_drawdown_pct"] <= -15.0
    ):
        raise RuntimeError("Frozen v001 did not pass the sealed OOS paper-execution gate")


def connect_state(mode: str) -> sqlite3.Connection:
    db_path = ROOT / "archive" / f"execution_{mode}.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS bot_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            mode TEXT NOT NULL,
            locked_target REAL NOT NULL DEFAULT 0,
            position_qty REAL NOT NULL DEFAULT 0,
            entry_bar_ts TEXT,
            peak_equity REAL,
            halted INTEGER NOT NULL DEFAULT 0,
            last_bar_ts TEXT,
            updated_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS execution_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            bar_ts TEXT NOT NULL,
            mode TEXT NOT NULL,
            event TEXT NOT NULL,
            side TEXT,
            quantity REAL,
            fill_price REAL,
            reference_close REAL,
            fee REAL,
            slippage_bps REAL,
            equity REAL,
            order_id TEXT,
            detail TEXT
        );
        """
    )
    row = connection.execute("SELECT * FROM bot_state WHERE id=1").fetchone()
    now_text = utc_now().isoformat()
    if row is None:
        connection.execute("INSERT INTO bot_state (id, mode, updated_utc) VALUES (1, ?, ?)", (mode, now_text))
    elif row["mode"] != mode:
        connection.close()
        raise RuntimeError("Execution DB mode mismatch; paper and live ledgers must remain separate")
    return connection


def send_telegram(text: str, *, priority: bool = False) -> None:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return
    body = json.dumps({"chat_id": chat_id, "text": ("🚨 " if priority else "") + text}).encode("utf-8")
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            response.read()
    except (URLError, TimeoutError, OSError) as exc:
        LOGGER.error("Telegram alert failed (%s)", _safe_error(exc))


def account_equity(exchange: ccxt.Exchange) -> float:
    balance = exchange.fetch_balance()
    info = balance.get("info") or {}
    candidates = (info.get("totalMarginBalance"), info.get("totalWalletBalance"))
    for raw in candidates:
        if raw not in (None, ""):
            value = float(raw)
            if np.isfinite(value) and value > 0:
                return value
    usdt = balance.get("USDT") or {}
    total = usdt.get("total")
    if total is not None and np.isfinite(float(total)) and float(total) > 0:
        return float(total)
    raise RuntimeError("Could not determine positive USDT futures equity")


def fetch_signed_position(exchange: ccxt.Exchange) -> tuple[float, float]:
    if exchange.has.get("fetchPositionMode"):
        mode = exchange.fetch_position_mode(SYMBOL)
        if mode.get("hedged") is True:
            raise RuntimeError("Hedge mode is not supported; switch USD-M account to one-way mode")
    positions = exchange.fetch_positions([SYMBOL])
    signed = 0.0
    for position in positions:
        if position.get("symbol") not in (None, SYMBOL):
            continue
        info = position.get("info") or {}
        position_side = str(info.get("positionSide", "BOTH")).upper()
        if position_side not in ("BOTH", ""):
            raise RuntimeError("Hedge-side position found; refusing automatic reconciliation")
        contracts = position.get("contracts")
        if contracts is None:
            contracts = info.get("positionAmt")
        amount = float(contracts or 0.0)
        if position.get("contracts") is not None:
            side = position.get("side")
            amount = abs(amount) * (1.0 if side == "long" else -1.0 if side == "short" else 0.0)
        signed += amount
    market = exchange.market(SYMBOL)
    base_qty = signed * float(market.get("contractSize") or 1.0)
    return base_qty, signed


def configure_risk_limits(exchange: ccxt.Exchange) -> None:
    try:
        exchange.set_margin_mode("isolated", SYMBOL)
    except ccxt.ExchangeError as exc:
        message = str(exc).lower()
        if "-4046" not in message and "no need to change margin type" not in message:
            raise
    exchange.set_leverage(MAX_EXCHANGE_LEVERAGE, SYMBOL)


def _fees_from_order(order: dict[str, Any]) -> float | None:
    values: list[float] = []
    fee = order.get("fee")
    if isinstance(fee, dict) and fee.get("cost") is not None:
        values.append(float(fee["cost"]))
    fees = order.get("fees")
    if isinstance(fees, list):
        values.extend(float(item["cost"]) for item in fees if isinstance(item, dict) and item.get("cost") is not None)
    return sum(values) if values else None


def _order_fill_details(exchange: ccxt.Exchange, order: dict[str, Any]) -> tuple[float, float | None, float | None, str | None]:
    if not order.get("average") and order.get("id"):
        try:
            order = exchange.fetch_order(order["id"], SYMBOL)
        except ccxt.BaseError:
            pass
    fill_price = order.get("average") or order.get("price")
    filled = order.get("filled")
    return (
        float(fill_price) if fill_price else float("nan"),
        float(filled) if filled is not None else None,
        _fees_from_order(order),
        str(order.get("id")) if order.get("id") is not None else None,
    )


def ledger_event(
    connection: sqlite3.Connection,
    *,
    mode: str,
    bar_ts: str,
    event: str,
    side: str | None = None,
    quantity: float | None = None,
    fill_price: float | None = None,
    reference_close: float | None = None,
    fee: float | None = None,
    equity: float | None = None,
    order_id: str | None = None,
    detail: str | None = None,
) -> None:
    signed_slippage = None
    if fill_price is not None and reference_close is not None and side in {"buy", "sell"}:
        direction = 1.0 if side == "buy" else -1.0
        # Positive means adverse execution; negative means price improvement.
        signed_slippage = (fill_price - reference_close) / reference_close * direction * 10_000.0
    connection.execute(
        """INSERT INTO execution_ledger (
            timestamp_utc, bar_ts, mode, event, side, quantity, fill_price,
            reference_close, fee, slippage_bps, equity, order_id, detail
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (utc_now().isoformat(), bar_ts, mode, event, side, quantity, fill_price,
         reference_close, fee, signed_slippage, equity, order_id, detail),
    )


def submit_market_order(
    exchange: ccxt.Exchange,
    *,
    side: str,
    amount: float,
    reduce_only: bool,
) -> dict[str, Any]:
    params: dict[str, Any] = {"newOrderRespType": "RESULT"}
    if reduce_only:
        params["reduceOnly"] = True
    return exchange.create_order(SYMBOL, "market", side, amount, None, params)


def latest_exit_trigger(frame: pd.DataFrame, current_target: float) -> bool:
    close = float(frame["close"].iloc[-1])
    exit_low = frame["low"].shift(1).rolling(48, min_periods=48).min().iloc[-1]
    exit_high = frame["high"].shift(1).rolling(48, min_periods=48).max().iloc[-1]
    if not np.isfinite(exit_low) or not np.isfinite(exit_high):
        raise RuntimeError("Insufficient causal bars to evaluate v001's 48-hour exit")
    return (current_target > 0 and close < float(exit_low)) or (
        current_target < 0 and close > float(exit_high)
    )


def _precision_quantity(exchange: ccxt.Exchange, notional_usdt: float, reference_close: float) -> float:
    market = exchange.market(SYMBOL)
    contract_size = float(market.get("contractSize") or 1.0)
    raw_amount = notional_usdt / (reference_close * contract_size)
    amount = float(exchange.amount_to_precision(SYMBOL, raw_amount))
    minimum_amount = ((market.get("limits") or {}).get("amount") or {}).get("min")
    minimum_cost = ((market.get("limits") or {}).get("cost") or {}).get("min")
    if amount <= 0 or (minimum_amount is not None and amount < float(minimum_amount)):
        raise RuntimeError("Signal size is below the exchange's minimum quantity; skipping entry")
    estimated_cost = amount * reference_close * contract_size
    if minimum_cost is not None and estimated_cost < float(minimum_cost):
        raise RuntimeError("Signal size is below the exchange's minimum notional; skipping entry")
    if estimated_cost > notional_usdt * 1.005:
        raise RuntimeError("Rounded order exceeds the requested risk budget; skipping entry")
    return amount


def _update_state(
    connection: sqlite3.Connection,
    *,
    locked_target: float,
    position_qty: float,
    entry_bar_ts: str | None,
    peak_equity: float,
    halted: bool,
    last_bar_ts: str,
) -> None:
    connection.execute(
        """UPDATE bot_state SET locked_target=?, position_qty=?, entry_bar_ts=?,
            peak_equity=?, halted=?, last_bar_ts=?, updated_utc=? WHERE id=1""",
        (locked_target, position_qty, entry_bar_ts, peak_equity, int(halted), last_bar_ts, utc_now().isoformat()),
    )


def _close_position(
    exchange: ccxt.Exchange,
    connection: sqlite3.Connection,
    *,
    mode: str,
    signed_contracts: float,
    reference_close: float,
    equity: float,
    bar_ts: str,
    event: str,
) -> tuple[float, float | None, str | None]:
    side = "sell" if signed_contracts > 0 else "buy"
    amount = float(exchange.amount_to_precision(SYMBOL, abs(signed_contracts)))
    order = submit_market_order(exchange, side=side, amount=amount, reduce_only=True)
    fill_price, filled, fee, order_id = _order_fill_details(exchange, order)
    actual_position, actual_contracts = fetch_signed_position(exchange)
    if abs(actual_contracts) > 1e-10:
        raise RuntimeError("Reduce-only close did not fully flatten; runner will halt for reconciliation")
    ledger_event(
        connection, mode=mode, bar_ts=bar_ts, event=event, side=side,
        quantity=filled or amount, fill_price=fill_price if np.isfinite(fill_price) else None,
        reference_close=reference_close, fee=fee, equity=equity, order_id=order_id,
    )
    return actual_position, fee, order_id


def run_cycle(
    mode: str,
    strategy: BaseStrategy,
    frame: pd.DataFrame,
    exchange: ccxt.Exchange,
    connection: sqlite3.Connection,
) -> None:
    signals = strategy.generate_signals(frame.copy())
    if not isinstance(signals, pd.Series) or not signals.index.equals(frame.index):
        raise RuntimeError("v001 signals are not aligned to the live feature frame")
    signal_values = signals.to_numpy(dtype=float)
    if not np.isfinite(signal_values).all() or np.max(np.abs(signal_values)) > MAX_POSITION_FRACTION + 1e-9:
        raise RuntimeError("v001 returned invalid/non-finite target positions")
    target = float(signal_values[-1])
    bar_ts = frame.index[-1].isoformat()
    reference_close = float(frame["close"].iloc[-1])

    connection.execute("BEGIN IMMEDIATE")
    try:
        state = connection.execute("SELECT * FROM bot_state WHERE id=1").fetchone()
        equity = account_equity(exchange)
        exchange_base_qty, signed_contracts = fetch_signed_position(exchange)
        contract_size = float(exchange.market(SYMBOL).get("contractSize") or 1.0)
        exchange_signed_base = exchange_base_qty
        previous_target = float(state["locked_target"])
        previous_qty = float(state["position_qty"])
        entry_bar_ts = state["entry_bar_ts"]
        halted = bool(state["halted"])

        if abs(signed_contracts) > 1e-10 and abs(previous_qty) <= 1e-10:
            recovered_target = np.sign(signed_contracts) * min(
                MAX_POSITION_FRACTION,
                abs(exchange_signed_base) * reference_close / equity,
            )
            previous_target = float(recovered_target)
            previous_qty = float(signed_contracts)
            entry_bar_ts = None
            ledger_event(
                connection, mode=mode, bar_ts=bar_ts, event="reconciled_existing_position",
                quantity=abs(signed_contracts), reference_close=reference_close, equity=equity,
                detail="Recovered exchange position; locked size reconstructed conservatively",
            )
            send_telegram(f"{mode}: reconciled an existing PAXG position after restart", priority=True)
        elif abs(signed_contracts) <= 1e-10 and abs(previous_qty) > 1e-10:
            previous_target = 0.0
            previous_qty = 0.0
            entry_bar_ts = None
            ledger_event(
                connection, mode=mode, bar_ts=bar_ts, event="external_position_close",
                reference_close=reference_close, equity=equity,
                detail="Exchange is flat while SQLite expected an open position",
            )
            send_telegram(f"{mode}: exchange position was closed outside the runner", priority=True)
        elif abs(signed_contracts) > 1e-10:
            sign_mismatch = np.sign(signed_contracts) != np.sign(previous_qty)
            tolerance = max(1e-8, abs(previous_qty) * 0.01)
            quantity_mismatch = abs(signed_contracts - previous_qty) > tolerance
            if sign_mismatch or quantity_mismatch:
                halted = True
                ledger_event(
                    connection, mode=mode, bar_ts=bar_ts, event="position_reconciliation_halt",
                    quantity=abs(signed_contracts), reference_close=reference_close, equity=equity,
                    detail="Exchange quantity/side differs from the SQLite entry lock",
                )
                _update_state(
                    connection, locked_target=previous_target, position_qty=signed_contracts,
                    entry_bar_ts=entry_bar_ts, peak_equity=max(float(state["peak_equity"] or equity), equity),
                    halted=True, last_bar_ts=bar_ts,
                )
                connection.commit()
                send_telegram(f"{mode}: position mismatch; entries halted for manual reconciliation", priority=True)
                return

        peak_equity = max(float(state["peak_equity"] or equity), equity)
        drawdown_limit = peak_equity * (1.0 - MAX_DRAWDOWN_FRACTION)
        if equity <= drawdown_limit:
            halted = True
            ledger_event(
                connection, mode=mode, bar_ts=bar_ts, event="drawdown_kill_switch",
                reference_close=reference_close, equity=equity,
                detail="Equity reached the persisted 15% peak drawdown limit",
            )
        if halted:
            if abs(signed_contracts) > 1e-10:
                try:
                    _close_position(
                        exchange, connection, mode=mode, signed_contracts=signed_contracts,
                        reference_close=reference_close, equity=equity, bar_ts=bar_ts,
                        event="kill_switch_flatten",
                    )
                    previous_target, previous_qty, entry_bar_ts = 0.0, 0.0, None
                except Exception as exc:
                    LOGGER.error("Kill-switch flatten failed (%s)", _safe_error(exc))
                    ledger_event(
                        connection, mode=mode, bar_ts=bar_ts, event="kill_switch_flatten_error",
                        quantity=abs(signed_contracts), reference_close=reference_close,
                        equity=equity, detail=_safe_error(exc),
                    )
            _update_state(
                connection, locked_target=previous_target, position_qty=previous_qty,
                entry_bar_ts=entry_bar_ts, peak_equity=peak_equity, halted=True, last_bar_ts=bar_ts,
            )
            connection.commit()
            send_telegram(f"{mode}: drawdown kill-switch active; new entries locked", priority=True)
            return

        if state["last_bar_ts"] == bar_ts:
            _update_state(
                connection, locked_target=previous_target, position_qty=previous_qty,
                entry_bar_ts=entry_bar_ts, peak_equity=peak_equity,
                halted=False, last_bar_ts=bar_ts,
            )
            connection.commit()
            LOGGER.info("Reconciled account state; latest closed bar was already processed")
            return

        if abs(signed_contracts) > 1e-10:
            if latest_exit_trigger(frame, previous_target):
                try:
                    _close_position(
                        exchange, connection, mode=mode, signed_contracts=signed_contracts,
                        reference_close=reference_close, equity=equity, bar_ts=bar_ts,
                        event="strategy_exit",
                    )
                    previous_target, previous_qty, entry_bar_ts = 0.0, 0.0, None
                    send_telegram(f"{mode}: v001 closed PAXG position at {bar_ts}")
                except Exception as exc:
                    halted = True
                    ledger_event(
                        connection, mode=mode, bar_ts=bar_ts, event="strategy_exit_error",
                        quantity=abs(signed_contracts), reference_close=reference_close,
                        equity=equity, detail=_safe_error(exc),
                    )
                    send_telegram(f"{mode}: exit order/reconciliation error ({_safe_error(exc)})", priority=True)
            else:
                # Ignore target magnitude changes while an exchange position is open.
                ledger_event(
                    connection, mode=mode, bar_ts=bar_ts, event="hold_entry_locked_position",
                    quantity=abs(signed_contracts), reference_close=reference_close,
                    equity=equity, detail="No 48-hour exit; locked quantity unchanged",
                )
        elif not halted and abs(target) > POSITION_EPS:
            notional = equity * abs(target)
            amount = _precision_quantity(exchange, notional, reference_close)
            side = "buy" if target > 0 else "sell"
            try:
                order = submit_market_order(exchange, side=side, amount=amount, reduce_only=False)
                fill_price, filled, fee, order_id = _order_fill_details(exchange, order)
                new_base_qty, new_contracts = fetch_signed_position(exchange)
                if abs(new_contracts) <= 1e-10 or np.sign(new_contracts) != np.sign(target):
                    raise RuntimeError("Entry order did not create the expected one-way position")
                actual_notional = abs(new_base_qty) * reference_close
                locked_target = float(np.sign(target) * min(MAX_POSITION_FRACTION, actual_notional / equity))
                ledger_event(
                    connection, mode=mode, bar_ts=bar_ts, event="strategy_entry", side=side,
                    quantity=filled or amount,
                    fill_price=fill_price if np.isfinite(fill_price) else None,
                    reference_close=reference_close, fee=fee, equity=equity, order_id=order_id,
                    detail="Entry-locked target; quantity will not be recomputed while open",
                )
                previous_target = locked_target
                previous_qty = float(new_contracts)
                entry_bar_ts = bar_ts
                send_telegram(f"{mode}: v001 entered {side} PAXG at {bar_ts}")
            except Exception as exc:
                halted = True
                ledger_event(
                    connection, mode=mode, bar_ts=bar_ts, event="strategy_entry_error",
                    side=side, quantity=amount, reference_close=reference_close,
                    equity=equity, detail=_safe_error(exc),
                )
                send_telegram(f"{mode}: entry error ({_safe_error(exc)}); trading halted", priority=True)
        else:
            ledger_event(
                connection, mode=mode, bar_ts=bar_ts, event="flat_no_signal",
                reference_close=reference_close, equity=equity,
            )

        _update_state(
            connection, locked_target=previous_target, position_qty=previous_qty,
            entry_bar_ts=entry_bar_ts, peak_equity=peak_equity, halted=halted, last_bar_ts=bar_ts,
        )
        connection.commit()
        LOGGER.info("Completed %s cycle on closed bar %s", mode, bar_ts)
    except Exception:
        connection.rollback()
        raise


def next_hour_target(now: datetime | None = None) -> datetime:
    now = now or utc_now()
    next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return next_hour + timedelta(seconds=5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen v001 on closed mainnet bars and route paper/live orders")
    parser.add_argument("--mode", choices=("paper", "live"), default="paper")
    parser.add_argument("--confirm-live", action="store_true", help="Required command-line confirmation for mainnet order routing")
    parser.add_argument("--loop", action="store_true", help="Repeat once per UTC hour at :00:05; default is one cycle")
    args = parser.parse_args()

    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s")
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(handler)
    load_dotenv(ROOT / ".env")
    if args.mode == "live" and not args.confirm_live:
        parser.error("Live mode requires --confirm-live in addition to the .env opt-in")

    try:
        strategy = load_verified_v001()
        verify_oos_audit()
        public_client = make_public_client()
        execution_client = make_exec_client(args.mode)
        configure_risk_limits(execution_client)
        connection = connect_state(args.mode)
    except Exception as exc:
        LOGGER.error("Startup blocked (%s)", _safe_error(exc))
        send_telegram(f"{args.mode}: startup blocked ({_safe_error(exc)})", priority=True)
        return 2

    try:
        while True:
            try:
                frame = fetch_closed_1h_frame(public_client)
                run_cycle(args.mode, strategy, frame, execution_client, connection)
            except Exception as exc:
                LOGGER.error("Cycle failed (%s)", _safe_error(exc))
                try:
                    connection.execute("BEGIN IMMEDIATE")
                    current = connection.execute("SELECT * FROM bot_state WHERE id=1").fetchone()
                    _update_state(
                        connection,
                        locked_target=float(current["locked_target"]),
                        position_qty=float(current["position_qty"]),
                        entry_bar_ts=current["entry_bar_ts"],
                        peak_equity=float(current["peak_equity"] or 0.0),
                        halted=True,
                        last_bar_ts=current["last_bar_ts"],
                    )
                    ledger_event(
                        connection, mode=args.mode,
                        bar_ts=current["last_bar_ts"] or utc_now().isoformat(),
                        event="cycle_error_halt", detail=_safe_error(exc),
                    )
                    connection.commit()
                except Exception as db_exc:
                    connection.rollback()
                    LOGGER.error("Could not persist cycle halt (%s)", _safe_error(db_exc))
                send_telegram(f"{args.mode}: cycle failed ({_safe_error(exc)}); trading halted", priority=True)
                return 1
            if not args.loop:
                return 0
            target = next_hour_target()
            delay = max(0.0, (target - utc_now()).total_seconds())
            LOGGER.info("Next closed-bar cycle scheduled for %s", target.isoformat())
            time.sleep(delay)
    finally:
        connection.close()
        public_client.close()
        execution_client.close()


if __name__ == "__main__":
    raise SystemExit(main())
