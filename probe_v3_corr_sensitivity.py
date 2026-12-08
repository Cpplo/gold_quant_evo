"""Run the pre-registered 3x3 correlation-dampening sensitivity grid on v3."""

from __future__ import annotations

import tempfile
from pathlib import Path

from probe_baselines import V3_CROSS_PROBES
from run_evolver import ARCHIVE_DIR, run_sandbox


ROOT = Path(__file__).resolve().parent
V3_PARQUET = ROOT / "data" / "development_v2" / "paxgusdt_1h_v3_cross_dev.parquet"
THRESHOLDS = (0.30, 0.35, 0.40)
MULTIPLIERS = (0.50, 0.55, 0.60)
BASE_CODE = V3_CROSS_PROBES["v3_probe_corr_dampen"]


def candidate_code(threshold: float, multiplier: float) -> str:
    code = BASE_CODE.replace(
        "v3_probe_corr_dampen", f"v3_probe_corr_t{threshold:.2f}_m{multiplier:.2f}"
    )
    threshold_replacements = code.count("corr72.iloc[i] > 0.35")
    multiplier_replacements = code.count("sz *= 0.55")
    if threshold_replacements != 1 or multiplier_replacements != 1:
        raise RuntimeError("Could not uniquely parameterize the reference probe")
    return code.replace(
        "corr72.iloc[i] > 0.35", f"corr72.iloc[i] > {threshold:.2f}"
    ).replace("sz *= 0.55", f"sz *= {multiplier:.2f}")


def main() -> None:
    if not V3_PARQUET.is_file():
        raise FileNotFoundError(f"Verified v3 dataset is missing: {V3_PARQUET}")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'Threshold':>9} {'Multiplier':>11} {'TrnShp':>7} {'ValShp':>7} {'2xCost':>7} {'WorstDD':>9} {'RollTr':>7} {'F2Shp':>7} {'F3Shp':>7} {'Gate':>6}")
    print("-" * 91)

    for threshold in THRESHOLDS:
        for multiplier in MULTIPLIERS:
            code = candidate_code(threshold, multiplier)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".py", dir=ARCHIVE_DIR, delete=False
            ) as temp:
                temp.write(code)
                candidate_path = Path(temp.name)
            try:
                result = run_sandbox(V3_PARQUET, candidate_path, leverage=1.0)
            finally:
                candidate_path.unlink(missing_ok=True)

            if result.get("error"):
                print(f"{threshold:>9.2f} {multiplier:>11.2f} ERROR: {result['error']}")
                continue
            candidate = result["candidate"]
            train = candidate["splits"]["train"]
            validation = candidate["splits"]["validation"]
            folds = candidate["walk_forward"]
            roll_trades = sum(fold["validation"]["trade_count"] for fold in folds)
            worst_dd = min(
                [validation["max_drawdown_pct"]]
                + [fold["validation"]["max_drawdown_pct"] for fold in folds]
            )
            stress = result["stress_validation"]["sharpe_ratio"]
            print(
                f"{threshold:>9.2f} {multiplier:>11.2f} "
                f"{train['sharpe_ratio']:>7.2f} {validation['sharpe_ratio']:>7.2f} "
                f"{stress:>7.2f} {worst_dd:>9.2f} {roll_trades:>7d} "
                f"{folds[1]['validation']['sharpe_ratio']:>7.2f} "
                f"{folds[2]['validation']['sharpe_ratio']:>7.2f} "
                f"{'PASS' if result.get('promoted') else 'fail':>6}"
            )


if __name__ == "__main__":
    main()
