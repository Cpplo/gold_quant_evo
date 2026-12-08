"""Command-line entry point for cache-only, sequential evolver runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from evolver.run_evolution import (
    ARCHIVE_DIR,
    DATA_FILE,
    DEFAULT_LEVERAGE,
    MUTATION_FAMILIES,
    check_ast_safety,
    main as run_one_iteration,
    run_sandbox,
)


def find_cached_parquet() -> Path:
    """Return the fixed development-only cache; never glob the sealed OOS directory."""
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Development Parquet cache is missing: {DATA_FILE}")
    return DATA_FILE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the strategy evolver against the sealed development cache.")
    parser.add_argument("--once", action="store_true", help="Run exactly one iteration (the smoke-test mode).")
    parser.add_argument("--use-cache", action="store_true", help="Require and use the existing development Parquet cache.")
    parser.add_argument("--iterations", type=int, default=1, help="Maximum sequential iterations; defaults to one.")
    parser.add_argument("--sleep-sec", type=float, default=15.0, help="Delay between sequential iterations.")
    parser.add_argument("--leverage", type=float, default=DEFAULT_LEVERAGE, help="Evaluation leverage (maximum 2x).")
    args = parser.parse_args()
    if not args.use_cache:
        parser.error("Only --use-cache is supported; refresh the data separately under the holdout policy.")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if args.sleep_sec < 0:
        parser.error("--sleep-sec cannot be negative")
    if not 0 < args.leverage <= 2.0:
        parser.error("--leverage must be greater than 0 and no more than 2")
    if args.once:
        args.iterations = 1
    if args.iterations > len(MUTATION_FAMILIES):
        parser.error(f"At most {len(MUTATION_FAMILIES)} distinct mutation families may run in one batch")
    return args


def main() -> int:
    args = parse_args()
    if not Path(DATA_FILE).is_file():
        raise FileNotFoundError(f"Development cache is missing: {DATA_FILE}")
    data_hash = "sha256:" + hashlib.sha256(Path(DATA_FILE).read_bytes()).hexdigest()
    registry_path = Path(ARCHIVE_DIR) / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {"runs": []}
    runs = registry.get("runs", []) if isinstance(registry, dict) else []
    configured_family_names = {family["name"] for family in MUTATION_FAMILIES}
    seed_record = next(
        (
            row for row in runs
            if isinstance(row, dict)
            and row.get("data_hash") == data_hash
            and row.get("mutation_family") in configured_family_names
            and isinstance(row.get("mutation_seed_version"), str)
        ),
        None,
    )
    seed_version = (
        seed_record["mutation_seed_version"]
        if seed_record is not None
        else registry.get("champion_version", "v000")
    )
    used_families = {
        row.get("mutation_family")
        for row in runs
        if isinstance(row, dict)
        and row.get("data_hash") == data_hash
        and isinstance(row.get("mutation_family"), str)
        and not (
            "llm_response" in (row.get("failed_gates") or [])
            and row.get("code_hash") is None
        )
    }
    available_families = [family for family in MUTATION_FAMILIES if family["name"] not in used_families]
    if args.iterations > len(available_families):
        raise SystemExit(
            f"Only {len(available_families)} of the five v2a mutation families remain unused; "
            "this cache is capped at one distinct five-family batch."
        )
    for iteration, family in enumerate(available_families[:args.iterations]):
        print(
            f"[evolver] Iteration {iteration + 1}/{args.iterations} "
            f"({family['name']})"
        )
        result = run_one_iteration(
            leverage=args.leverage,
            mutation_family=family,
            seed_version=seed_version,
        )
        if result != 0:
            registry_path = Path(ARCHIVE_DIR) / "registry.json"
            try:
                rows = json.loads(registry_path.read_text(encoding="utf-8")).get("runs", [])
                latest = rows[-1] if rows else {}
            except (OSError, json.JSONDecodeError, AttributeError):
                return result
            if not isinstance(latest, dict):
                return result
            failed_gates = latest.get("failed_gates", [])
            failed = set(failed_gates) if isinstance(failed_gates, list) else set()
            reason = str(latest.get("reason", ""))
            causal_rejection = "CausalityViolation" in reason
            fatal_failure = "llm_response" in failed or (
                "backtest_execution" in failed and not causal_rejection
            )
            if latest.get("status") != "rejected" or fatal_failure:
                return result
            print("[evolver] Candidate rejected by validation gates; continuing batch.")
        if iteration + 1 < args.iterations:
            time.sleep(args.sleep_sec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
