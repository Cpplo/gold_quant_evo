import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

from core.data_loader import fetch_gold_perp_data
from core.backtester import evaluate_strategy
from strategies.v000_baseline import BaselineStrategy


ARCHIVE_FILE = Path("archive/registry.json")
ARCHIVE_FILE.parent.mkdir(exist_ok=True)


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    print("[1/3] Fetching PAXG/USDT:USDT 1h perpetual data + funding rates...")
    df = fetch_gold_perp_data(symbol="PAXG/USDT:USDT", timeframe="1h", days=365)
    print(f"      Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")

    print("[2/3] Verifying contract & running development-only Train/Validation on v000...")
    strategy = BaselineStrategy()
    report = evaluate_strategy(strategy, df, leverage=1.0)
    code_hash = "sha256:" + hashlib.sha256(Path("strategies/v000_baseline.py").read_bytes()).hexdigest()
    report["code_sha256"] = code_hash
    report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    report["hypothesis"] = "Initial EMA 24/96 trend baseline with 2x volatility regime gate."

    print("\n=== Phase 1 Benchmark Results ===")
    for split_name, m in report["splits"].items():
        print(
            f"{split_name.upper():<12} | Ret: {m['total_return_pct']:>6.2f}% | "
            f"Sharpe: {m['sharpe_ratio']:>6.3f} | MaxDD: {m['max_drawdown_pct']:>6.2f}% | "
            f"PF: {m['profit_factor']:>5.3f} | Trades: {m['trade_count']:>4d} | "
            f"Long/short PnL: {m['long_net_pnl_pct']:>7.2f}%/{m['short_net_pnl_pct']:>7.2f}% | "
            f"In market: {m['time_in_market_pct']:>5.1f}% | Top-5 gain share: {m['top5_trade_concentration_pct']:>5.1f}%"
        )

    print("\n=== Rolling Walk-Forward Validation ===")
    for fold in report["walk_forward"]:
        m = fold["validation"]
        print(
            f"Fold {fold['fold']} ({fold['validation_period']['start']} to "
            f"{fold['validation_period']['end']}) | Ret: {m['total_return_pct']:>6.2f}% | "
            f"Sharpe: {m['sharpe_ratio']:>6.3f} | Long/short PnL: "
            f"{m['long_net_pnl_pct']:>7.2f}%/{m['short_net_pnl_pct']:>7.2f}% | "
            f"In market: {m['time_in_market_pct']:>5.1f}% | "
            f"Top-5 gain share: {m['top5_trade_concentration_pct']:>5.1f}%"
        )

    print("\n[3/3] Writing benchmark to archive/registry.json...")
    existing = json.loads(ARCHIVE_FILE.read_text(encoding="utf-8")) if ARCHIVE_FILE.exists() else None
    if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
        runs = existing["runs"]
        champion_version = existing.get("champion_version", "v000")
    else:
        runs = []
        if isinstance(existing, list):
            for old in existing:
                if not isinstance(old, dict):
                    continue
                old_eval = old.get("evaluation") if isinstance(old.get("evaluation"), dict) else old
                old_version = old.get("version", old_eval.get("version", "v000"))
                old_splits = old_eval.get("splits", {})
                old_diag = {name: old_splits[name] for name in ("train", "validation") if name in old_splits}
                runs.append({
                    "run_id": old.get("run_id", "phase1-legacy"),
                    "status": "baseline" if old_version == "v000" else "promoted",
                    "version": old_version,
                    "parent_version": None,
                    "code_path": "strategies/v000_baseline.py" if old_version == "v000" else old.get("candidate_file"),
                    "code_hash": old.get("code_hash", old.get("code_sha256")),
                    "hypothesis": old.get("hypothesis", "Migrated Phase 1 record"),
                    "diagnostics": old_diag,
                    "passed_gates": [],
                    "failed_gates": [],
                    "data_scope": "development_only",
                })
        champion_version = next(
            (item.get("version") for item in reversed(runs) if item.get("status") == "promoted"),
            "v000",
        )

    diagnostic_fields = {
        "total_return_pct", "sharpe_ratio", "max_drawdown_pct", "profit_factor", "trade_count",
        "liquidated", "long_net_pnl_pct", "short_net_pnl_pct", "time_in_market_pct",
        "top5_trade_pnl_pct", "top5_trade_concentration_pct",
    }
    diagnostics = {"leverage": report["leverage"]}
    diagnostics.update({
        name: {key: value for key, value in metrics.items() if key in diagnostic_fields}
        for name, metrics in report["splits"].items()
        if name in {"train", "validation"}
    })
    diagnostics["walk_forward_validation"] = [
        {
            "fold": fold["fold"],
            "validation_period": fold["validation_period"],
            "validation": {key: value for key, value in fold["validation"].items() if key in diagnostic_fields},
        }
        for fold in report.get("walk_forward", [])
    ]
    data_hash = "sha256:" + hashlib.sha256(
        (Path("data/development") / "PAXG_USDT_USDT_1h_365d.parquet").read_bytes()
    ).hexdigest()
    runs.append({
        "run_id": report["timestamp_utc"].replace(":", "-"),
        "timestamp_utc": report["timestamp_utc"],
        "status": "baseline",
        "version": "v000",
        "parent_version": None,
        "code_path": "strategies/v000_baseline.py",
        "code_hash": code_hash,
        "hypothesis": report["hypothesis"],
        "diagnostics": diagnostics,
        "passed_gates": ["strategy_contract"],
        "failed_gates": [],
        "data_hash": data_hash,
        "data_latest_timestamp": df.index[-1].isoformat(),
        "data_scope": "development_only",
    })
    registry = {"champion_version": champion_version, "oos_sealed": True, "runs": runs}
    fd, temp_name = tempfile.mkstemp(prefix=".registry.", suffix=".tmp", dir=ARCHIVE_FILE.parent)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(registry, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_name, ARCHIVE_FILE)
    print("Phase 1 kernel ready. Paste the benchmark numbers back to launch the self-rewriting loop.")


if __name__ == "__main__":
    main()

