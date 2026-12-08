"""Summarize recent evolver outcomes across current and legacy registry shapes."""

import json
from pathlib import Path
from typing import Any


def first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def fmt(value: Any, spec: str = ".2f") -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, spec)
    return "-"


def main() -> None:
    registry = json.loads(Path("archive/registry.json").read_text(encoding="utf-8"))
    runs = registry.get("runs", [])
    recent = runs[-5:]
    champion_version = registry.get("champion_version")
    champion_val_sharpe = registry.get("champion_val_sharpe")
    if champion_val_sharpe is None:
        for run in reversed(runs):
            if (
                run.get("version") == champion_version
                and run.get("status") in {"baseline", "promoted"}
            ):
                diagnostics = run.get("diagnostics") or {}
                validation = diagnostics.get("validation") or run.get("validation") or {}
                champion_val_sharpe = validation.get("sharpe_ratio")
                if champion_val_sharpe is not None:
                    break

    print(f"Champion: {champion_version} | Val Sharpe: {champion_val_sharpe}\n")
    header = (
        f"{'Ver':<6} {'Status':<10} {'TrnShp':>7} {'ValShp':>7} {'2xCost':>7} "
        f"{'MaxDD':>8} {'Trades':>7} {'InMkt%':>7} {'Long%':>8} {'Short%':>8}  Failure / Error"
    )
    print(header)
    print("-" * len(header))

    for run in recent:
        diagnostics = run.get("diagnostics") or {}
        train = run.get("train") or diagnostics.get("train") or {}
        validation = run.get("validation") or diagnostics.get("validation") or {}
        stress = run.get("stress_validation") or diagnostics.get("stress_validation") or {}
        val_diagnostics = run.get("val_diagnostics") or diagnostics.get("val_diagnostics") or {}

        status = str(run.get("status") or ("promoted" if run.get("promoted") else "unknown"))
        if status.lower() == "baseline":
            status = "PROMOTED"
        else:
            status = status.upper()

        failure = first(run, "error", "reason", "rejection_reasons", "failed_gates") or ""
        if isinstance(failure, list):
            failure = ", ".join(map(str, failure))

        val_sharpe = first(validation, "sharpe_ratio", "val_sharpe")
        stress_sharpe = first(
            stress,
            "sharpe_ratio",
            "validation_2x_cost_sharpe",
        )
        if stress_sharpe is None:
            stress_sharpe = first(run, "validation_2x_cost_sharpe", "stress_sharpe")

        drawdown = first(validation, "max_drawdown_pct", "max_drawdown")
        trades = first(validation, "trade_count", "num_trades", "turnover")
        in_market = first(val_diagnostics, "pct_time_in_market", "time_in_market_pct")
        if in_market is None:
            in_market = first(validation, "time_in_market_pct", "pct_time_in_market")
        long_pnl = first(val_diagnostics, "long_gross_return_pct", "long_net_pnl_pct")
        short_pnl = first(val_diagnostics, "short_gross_return_pct", "short_net_pnl_pct")
        if long_pnl is None:
            long_pnl = first(validation, "long_gross_return_pct", "long_net_pnl_pct")
        if short_pnl is None:
            short_pnl = first(validation, "short_gross_return_pct", "short_net_pnl_pct")
        failure_display = str(failure).encode("ascii", "backslashreplace").decode("ascii")

        print(
            f"{str(run.get('version') or '-'):<6} {status:<10} "
            f"{fmt(first(train, 'sharpe_ratio', 'train_sharpe')):>7} "
            f"{fmt(val_sharpe):>7} {fmt(stress_sharpe):>7} {fmt(drawdown):>8} "
            f"{fmt(trades, '.0f'):>7} {fmt(in_market, '.1f'):>7} "
            f"{fmt(long_pnl, '.1f'):>8} {fmt(short_pnl, '.1f'):>8}  {failure_display[:60]}"
        )


if __name__ == "__main__":
    main()
