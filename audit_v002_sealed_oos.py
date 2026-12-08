"""Prepare a one-shot, development-isolated final audit of v002 on sealed OOS.

This script is intentionally separate from the evolver and sandbox worker.
It never writes OOS metrics to registry.json or feeds them into an LLM.
Run only with --run-final-audit after deciding to spend the sealed holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import ccxt

from build_dev_v3_macro import (
    CORE_COLS,
    HOUR,
    fetch_funding_range,
    fetch_ohlcv_range,
)
from core.backtester import DEFAULT_SLIPPAGE, DEFAULT_TAKER_FEE, simulate_slice
from core.contract import verify_strategy_contract
from strategies.v001 import Donchian120_48LS48Tv16Cap80
from strategies.v002 import V3ProbeCorrDampen


ROOT = Path(__file__).resolve().parent
SEALED_BASE = ROOT / "data" / "sealed_oos" / "PAXG_USDT_USDT_1h_365d.parquet"
SEALED_V3 = ROOT / "data" / "sealed_oos" / "paxgusdt_1h_v3_cross_oos.parquet"
DEV_V3 = ROOT / "data" / "development_v2" / "paxgusdt_1h_v3_cross_dev.parquet"
REGISTRY = ROOT / "archive" / "registry.json"
AUDIT_REPORT = ROOT / "archive" / "oos_audit_v002.json"
OOS_CUTOFF = pd.Timestamp("2026-09-24T21:00:00Z")
WARMUP_BARS = 150
MIN_V002_OOS_SHARPE = 0.50
EXPECTED_V001_SHA256 = "7aa34b0515a7d9a847abe6ad75608a4eb28512cb0a7f29d9da36b681f32f2e74"
EXPECTED_V002_SHA256 = "743b5e149c1d1ea6b36bea0e76d0a9c9e2ce3a4d7bee6f4f3bf2214aadefb34e"
EXPECTED_COLS = CORE_COLS + [
    "btc_close",
    "btc_volume",
    "btc_funding_rate",
    "eth_close",
    "eth_volume",
    "paxg_spot_close",
    "paxg_spot_volume",
]


def sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def validate_index(frame: pd.DataFrame, label: str) -> None:
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC":
        raise ValueError(f"{label} must have a UTC DatetimeIndex")
    if index.empty or not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError(f"{label} index is empty, unordered, or duplicated")
    if len(index) > 1 and not index.to_series().diff().dropna().eq(HOUR).all():
        raise ValueError(f"{label} index is not continuous hourly data")


def build_sealed_v3(base: pd.DataFrame) -> pd.DataFrame:
    if list(base.columns) != CORE_COLS:
        raise ValueError(f"Unexpected sealed base schema: {list(base.columns)}")
    validate_index(base, "sealed base")
    if base.index[0] <= OOS_CUTOFF:
        raise ValueError("Sealed OOS rows must start strictly after the pre-registered cutoff")
    if base.index[-1] + HOUR > pd.Timestamp.now(tz="UTC").floor("h"):
        raise ValueError("Sealed base contains a current or unclosed hourly candle")
    if not DEV_V3.is_file():
        raise FileNotFoundError(f"Development v3 cache is missing: {DEV_V3}")
    dev = pd.read_parquet(DEV_V3)
    validate_index(dev, "development v3")
    if dev.index[-1] + HOUR != base.index[0]:
        raise ValueError("Development/sealed boundary is not adjacent by exactly one UTC hour")

    start_ms = int(base.index[0].timestamp() * 1000)
    end_ms = int((base.index[-1] + HOUR).timestamp() * 1000)
    usdm = ccxt.binanceusdm({"enableRateLimit": True})
    spot = ccxt.binance({"enableRateLimit": True})

    btc = fetch_ohlcv_range(usdm, "BTC/USDT:USDT", start_ms, end_ms)
    eth = fetch_ohlcv_range(usdm, "ETH/USDT:USDT", start_ms, end_ms)
    paxg_spot = fetch_ohlcv_range(spot, "PAXG/USDT", start_ms, end_ms)
    btc_funding = fetch_funding_range(usdm, "BTC/USDT:USDT", start_ms, end_ms)
    if btc_funding.empty:
        raise RuntimeError("No BTC funding history returned for the sealed interval")

    for label, frame in (("BTC perp", btc), ("ETH perp", eth), ("PAXG spot", paxg_spot)):
        validate_index(frame, label)
        if not frame.index.equals(base.index):
            missing = len(base.index.difference(frame.index))
            extra = len(frame.index.difference(base.index))
            raise ValueError(f"{label} index mismatch: {missing} missing rows, {extra} extra rows")

    aligned = {
        "btc_close": btc["close"].reindex(base.index),
        "btc_volume": btc["volume"].reindex(base.index),
        "btc_funding_rate": btc_funding["funding_rate"].reindex(base.index).fillna(0.0),
        "eth_close": eth["close"].reindex(base.index),
        "eth_volume": eth["volume"].reindex(base.index),
        "paxg_spot_close": paxg_spot["close"].reindex(base.index),
        "paxg_spot_volume": paxg_spot["volume"].reindex(base.index),
    }
    features = pd.DataFrame(aligned, index=base.index)
    if features.isna().any().any():
        missing = features.isna().sum()
        raise ValueError(f"Sealed cross-asset alignment has missing bars: {missing[missing > 0].to_dict()}")
    result = base.copy()
    for column in features:
        result[column] = features[column]
    if list(result.columns) != EXPECTED_COLS:
        raise AssertionError("Sealed v3 column order/schema mismatch")
    pd.testing.assert_frame_equal(result[CORE_COLS], base, check_exact=True)
    return result


def atomic_parquet_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite sealed feature dataset: {path}")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.stem}.", suffix=".parquet.tmp", dir=path.parent, delete=False
        ) as temp:
            temp_path = Path(temp.name)
        frame.to_parquet(temp_path)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_promoted_strategies() -> tuple[Donchian120_48LS48Tv16Cap80, V3ProbeCorrDampen]:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if registry.get("oos_sealed") is not True or registry.get("champion_version") != "v002":
        raise RuntimeError("Registry must still identify v002 as champion with OOS sealed")

    paths = {
        "v001": (ROOT / "strategies" / "v001.py", EXPECTED_V001_SHA256),
        "v002": (ROOT / "strategies" / "v002.py", EXPECTED_V002_SHA256),
    }
    for version, (strategy_path, expected_hash) in paths.items():
        actual_hash = hashlib.sha256(strategy_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f"{version} hash does not match the pre-registered frozen strategy")
        record = next(
            (
                row for row in reversed(registry.get("runs", []))
                if row.get("version") == version and row.get("status") == "promoted"
            ),
            None,
        )
        if record is None or record.get("code_hash") != "sha256:" + actual_hash:
            raise RuntimeError(f"{version} code hash does not match its promoted registry record")
    return Donchian120_48LS48Tv16Cap80(), V3ProbeCorrDampen()


def _load_warmup_context() -> pd.DataFrame:
    dev = pd.read_parquet(DEV_V3)
    validate_index(dev, "development v3")
    if list(dev.columns) != EXPECTED_COLS:
        raise ValueError("Development v3 companion has an unexpected schema")
    if dev.index[-1] != OOS_CUTOFF:
        raise ValueError("Development v3 must end at the pre-registered 2026-09-24 21:00 UTC cutoff")
    if len(dev) < WARMUP_BARS:
        raise ValueError(f"Development v3 has fewer than {WARMUP_BARS} warmup bars")
    warmup = dev.loc[:OOS_CUTOFF].tail(WARMUP_BARS).copy()
    if len(warmup) != WARMUP_BARS or warmup.index[-1] > OOS_CUTOFF:
        raise ValueError("Could not construct the trailing development-only warmup buffer")
    return warmup


def dry_preflight() -> None:
    """Check frozen inputs and public endpoints without reading/scoring sealed data."""
    v001, v002 = load_promoted_strategies()
    if v001.version != "v001" or v002.version != "v002":
        raise RuntimeError("The loaded frozen strategies have unexpected version metadata")
    _load_warmup_context()
    if not SEALED_BASE.is_file():
        raise FileNotFoundError(f"Sealed base Parquet is missing: {SEALED_BASE}")
    if AUDIT_REPORT.exists():
        raise FileExistsError(f"Final sealed OOS audit already exists: {AUDIT_REPORT}")

    usdm = ccxt.binanceusdm({"enableRateLimit": True})
    spot = ccxt.binance({"enableRateLimit": True})
    try:
        usdm.load_markets()
        spot.load_markets()
        for exchange, symbol in (
            (usdm, "PAXG/USDT:USDT"),
            (usdm, "BTC/USDT:USDT"),
            (usdm, "ETH/USDT:USDT"),
            (spot, "PAXG/USDT"),
        ):
            if symbol not in exchange.markets:
                raise RuntimeError(f"Public market metadata unavailable for {symbol}")
            if len(exchange.fetch_ohlcv(symbol, timeframe="1h", limit=2)) < 2:
                raise RuntimeError(f"Public hourly klines unavailable for {symbol}")
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        for symbol in ("PAXG/USDT:USDT", "BTC/USDT:USDT"):
            if not usdm.fetch_funding_rate_history(symbol, since=now_ms - 24 * 60 * 60 * 1000, limit=10):
                raise RuntimeError(f"Public funding history unavailable for {symbol}")
    finally:
        usdm.close()
        spot.close()
    print("Preflight passed: frozen strategy hashes, dev warmup, sealed file presence, and public endpoints checked.")
    print("No sealed OOS Parquet rows or performance metrics were read or computed.")


def atomic_json_write(payload: dict) -> None:
    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    if AUDIT_REPORT.exists():
        raise FileExistsError(f"Final sealed OOS audit already exists: {AUDIT_REPORT}")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".oos_audit_v002.", suffix=".tmp",
            dir=AUDIT_REPORT.parent, delete=False,
        ) as temp:
            json.dump(payload, temp, indent=2, ensure_ascii=False, allow_nan=False)
            temp.flush()
            os.fsync(temp.fileno())
            temp_path = Path(temp.name)
        os.replace(temp_path, AUDIT_REPORT)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def run_final_audit() -> None:
    if AUDIT_REPORT.exists():
        raise FileExistsError(f"Refusing a second sealed audit: {AUDIT_REPORT}")
    v001, v002 = load_promoted_strategies()
    if not SEALED_BASE.is_file():
        raise FileNotFoundError(f"Sealed base Parquet is missing: {SEALED_BASE}")

    base = pd.read_parquet(SEALED_BASE)
    validate_index(base, "sealed base")
    if list(base.columns) != CORE_COLS:
        raise ValueError("Sealed base core schema differs from the v3 development schema")
    if base.index[0] <= OOS_CUTOFF:
        raise ValueError("Sealed scoring timestamps must be strictly after 2026-09-24 21:00 UTC")
    if base.index[-1] + HOUR > pd.Timestamp.now(tz="UTC").floor("h"):
        raise ValueError("Sealed base includes a current or unclosed hourly candle")
    warmup = _load_warmup_context()

    if SEALED_V3.exists():
        sealed_v3 = pd.read_parquet(SEALED_V3)
        if list(sealed_v3.columns) != EXPECTED_COLS or not sealed_v3.index.equals(base.index):
            raise ValueError("Existing sealed v3 companion does not match the sealed base index/schema")
        pd.testing.assert_frame_equal(sealed_v3[CORE_COLS], base, check_exact=True)
        if sealed_v3.isna().any().any():
            raise ValueError("Existing sealed v3 companion contains missing values")
    else:
        sealed_v3 = build_sealed_v3(base)
        atomic_parquet_write(sealed_v3, SEALED_V3)

    pd.testing.assert_frame_equal(sealed_v3[CORE_COLS], base, check_exact=True)
    if not sealed_v3.index.equals(base.index):
        raise ValueError("Sealed feature index is not identical to the sealed base UTC index")
    if sealed_v3.isna().any().any():
        raise ValueError("Sealed v3 companion contains NaN values")
    if (sealed_v3.index <= OOS_CUTOFF).any():
        raise ValueError("A pre-cutoff timestamp entered the sealed scoring slice")

    eval_frame = pd.concat([warmup, sealed_v3], axis=0)
    validate_index(eval_frame, "development warmup + sealed OOS context")
    if not eval_frame.index.is_unique or eval_frame.index[-1] != sealed_v3.index[-1]:
        raise ValueError("Warmup/context timestamps overlap or do not end with the sealed slice")

    reports: dict[str, dict] = {}
    for version, strategy in (("v001", v001), ("v002", v002)):
        if strategy.version != version:
            raise RuntimeError(f"Loaded strategy metadata does not match {version}")
        verify_strategy_contract(strategy, eval_frame.copy())
        context_signals = strategy.generate_signals(eval_frame.copy()).astype(float)
        if not context_signals.index.equals(eval_frame.index) or not np.isfinite(context_signals.to_numpy()).all():
            raise RuntimeError(f"{version} returned invalid signals on the warmup/context frame")

        # Indicators see the last 150 dev bars for warmup. Scoring uses only
        # timestamps strictly after the fixed cutoff; simulate_slice resets flat
        # at OOS bar zero and retains the kernel's one-bar execution delay.
        oos_signals = context_signals.reindex(sealed_v3.index).copy()
        if not oos_signals.index.equals(sealed_v3.index) or not np.isfinite(oos_signals.to_numpy()).all():
            raise RuntimeError(f"{version} OOS signal slice is missing or invalid")
        cutoff_signal = float(context_signals.loc[OOS_CUTOFF])
        if abs(cutoff_signal) > 1e-12:
            post_cutoff_flat = np.flatnonzero(np.abs(oos_signals.to_numpy()) <= 1e-12)
            if len(post_cutoff_flat):
                # Do not recreate a dev-open position in an OOS simulation that
                # starts flat. Resume new entries only after the inherited state exits.
                oos_signals.iloc[: int(post_cutoff_flat[0]) + 1] = 0.0
            else:
                oos_signals.iloc[:] = 0.0
        base_metrics = simulate_slice(sealed_v3, oos_signals, "sealed_oos", leverage=1.0)
        stress_metrics = simulate_slice(
            sealed_v3,
            oos_signals,
            "sealed_oos_2x_cost_stress",
            leverage=1.0,
            taker_fee=DEFAULT_TAKER_FEE * 2.0,
            slippage=DEFAULT_SLIPPAGE * 2.0,
        )
        code_path = ROOT / "strategies" / f"{version}.py"
        reports[version] = {
            "strategy_version": version,
            "strategy_name": strategy.name,
            "strategy_code_hash": sha256_file(code_path),
            "metrics": base_metrics.__dict__,
            "stress_2x_cost_metrics": stress_metrics.__dict__,
        }

    v001_metrics = reports["v001"]["metrics"]
    v002_metrics = reports["v002"]["metrics"]
    v002_stress = reports["v002"]["stress_2x_cost_metrics"]
    gates = {
        "v002_oos_sharpe_gt_0_50": v002_metrics["sharpe_ratio"] > MIN_V002_OOS_SHARPE,
        "v002_2x_cost_sharpe_positive": v002_stress["sharpe_ratio"] > 0.0,
        "v002_oos_max_drawdown_above_minus_15_pct": v002_metrics["max_drawdown_pct"] > -15.0,
        "v002_sharpe_at_least_v001": v002_metrics["sharpe_ratio"] >= v001_metrics["sharpe_ratio"],
        "v002_drawdown_no_worse_than_v001": v002_metrics["max_drawdown_pct"] >= v001_metrics["max_drawdown_pct"],
    }
    payload = {
        "audit": "single_final_sealed_oos",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "strategy_version": "v002",
        "strategy_code_hash": reports["v002"]["strategy_code_hash"],
        "sealed_base_hash": sha256_file(SEALED_BASE),
        "sealed_v3_hash": sha256_file(SEALED_V3),
        "leverage": 1.0,
        "score_start_exclusive_utc": OOS_CUTOFF.isoformat(),
        "warmup": {
            "source": "development_v3_only",
            "rows": WARMUP_BARS,
            "last_timestamp_utc": warmup.index[-1].isoformat(),
        },
        "position_initialization": "Both strategies receive identical 150-bar dev warmup. simulate_slice starts flat on OOS bar zero and applies the locked one-bar delay. If a strategy is already open at the cutoff, that inherited signal is suppressed until it returns flat; no pre-cutoff PnL or position is carried into OOS metrics.",
        "strategies": reports,
        "promotion_rule": {
            "v002_oos_sharpe_strictly_above": MIN_V002_OOS_SHARPE,
            "v002_2x_cost_sharpe_strictly_above": 0.0,
            "v002_oos_max_drawdown_strictly_above_pct": -15.0,
            "v002_sharpe_at_least_v001": True,
            "v002_drawdown_no_worse_than_v001": True,
        },
        "gates": gates,
        "passed_all_gates": all(gates.values()),
        "registry_updated": False,
    }
    atomic_json_write(payload)
    print(f"Final sealed OOS audit saved to {AUDIT_REPORT}")
    print(f"Demo advancement gates: {'PASS' if payload['passed_all_gates'] else 'FAIL'}")
    print(f"{'Strategy':<8} {'Cost':<7} {'Sharpe':>8} {'Return%':>10} {'MaxDD%':>10} {'Trades':>8} {'PF':>8}")
    print("-" * 65)
    for version in ("v001", "v002"):
        for cost_label, metric_key in (("1x", "metrics"), ("2x cost", "stress_2x_cost_metrics")):
            metrics = reports[version][metric_key]
            print(
                f"{version:<8} {cost_label:<7} {metrics['sharpe_ratio']:>8.3f} "
                f"{metrics['total_return_pct']:>10.2f} {metrics['max_drawdown_pct']:>10.2f} "
                f"{metrics['trade_count']:>8d} {metrics['profit_factor']:>8.3f}"
            )
    print("Gates: " + ", ".join(f"{name}={'PASS' if passed else 'FAIL'}" for name, passed in gates.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight or run one final v001/v002 sealed OOS audit")
    parser.add_argument(
        "--run-final-audit",
        action="store_true",
        help="Explicitly score the sealed holdout once and write archive/oos_audit_v002.json",
    )
    args = parser.parse_args()
    if not args.run_final_audit:
        dry_preflight()
        return
    run_final_audit()


if __name__ == "__main__":
    main()
