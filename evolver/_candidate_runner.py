"""Trusted child-process entry point for one guarded strategy evaluation."""

from __future__ import annotations

import importlib.util
import contextlib
import io
import json
from pathlib import Path
import sys


def _load_strategy(path: Path, expected_version: str, project_root: Path):
    sys.path.insert(0, str(project_root))
    from core.contract import BaseStrategy

    module_name = f"isolated_candidate_{expected_version}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load strategy module at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    strategies = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and value is not BaseStrategy
        and issubclass(value, BaseStrategy)
        and not getattr(value, "__abstractmethods__", None)
    ]
    if len(strategies) != 1:
        raise ValueError("Candidate must define exactly one concrete BaseStrategy subclass.")
    strategy = strategies[0]()
    if strategy.version != expected_version:
        raise ValueError(f"Candidate version must be {expected_version}.")
    return strategy


def main() -> int:
    if len(sys.argv) != 7:
        raise ValueError("Expected project root, champion, candidate, version, data, leverage.")
    project_root = Path(sys.argv[1]).resolve()
    champion_path = Path(sys.argv[2]).resolve()
    candidate_path = Path(sys.argv[3]).resolve()
    expected_version = sys.argv[4]
    data_path = Path(sys.argv[5]).resolve()
    leverage = float(sys.argv[6])

    sys.path.insert(0, str(project_root))
    import pandas as pd
    from core.backtester import evaluate_promotion_candidate

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        candidate = _load_strategy(candidate_path, expected_version, project_root)
        champion = _load_strategy(champion_path, champion_path.stem.split("_")[0], project_root)
        data = pd.read_parquet(data_path)
        result = evaluate_promotion_candidate(candidate, champion, data, leverage=leverage)
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Candidate runner error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
