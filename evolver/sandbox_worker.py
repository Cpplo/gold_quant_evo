"""Timed child-process strategy evaluator for development-only Parquet data."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from typing import Any


# Set limits before importing numpy, pandas, LightGBM, or any BLAS/OpenMP runtime.
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEVELOPMENT_DIRS = (
    (ROOT_DIR / "data" / "development").resolve(),
    (ROOT_DIR / "data" / "development_v2").resolve(),
)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from core.contract import BaseStrategy


def load_strategy_from_file(
    strategy_path: Path,
    *,
    expected_version: str,
    module_name: str,
    expected_name: str | None = None,
) -> Any:
    """Load exactly one concrete BaseStrategy implementation from a source file."""
    from core.contract import BaseStrategy

    spec = importlib.util.spec_from_file_location(module_name, strategy_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load strategy module from {strategy_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    subclasses = [
        obj for _, obj in inspect.getmembers(module, inspect.isclass)
        if obj is not BaseStrategy
        and issubclass(obj, BaseStrategy)
        and obj.__module__ == module.__name__
        and not getattr(obj, "__abstractmethods__", None)
    ]
    if len(subclasses) != 1:
        raise RuntimeError(f"Expected exactly 1 concrete BaseStrategy subclass, found {len(subclasses)}")
    strategy = subclasses[0]()
    if strategy.version != expected_version:
        raise ValueError(f"Strategy version must be {expected_version}")
    if expected_name is not None and strategy.name != expected_name:
        raise ValueError(f"Strategy name must match strategy_name: {expected_name}")
    return strategy


def _development_data_path(raw_path: str) -> Path:
    path = Path(raw_path).resolve(strict=True)
    if not any(path.is_relative_to(directory) for directory in DEVELOPMENT_DIRS):
        raise RuntimeError("Sandbox worker only accepts Parquet files under versioned development directories")
    if path.suffix.lower() != ".parquet":
        raise RuntimeError("Sandbox worker requires a development Parquet file")
    return path


def _train_signals_only(args: list[str]) -> dict[str, Any]:
    """Generate candidate positions from the 75% development training prefix only."""
    if len(args) != 5:
        raise ValueError(
            "Usage: sandbox_worker.py --train-signals <project_root> <candidate.py> "
            "<candidate_version> <strategy_name> <development_parquet> <result_json_path>"
        )
    project_root = Path(args[0]).resolve(strict=True)
    if project_root != ROOT_DIR:
        raise RuntimeError("Sandbox worker project root does not match this workspace")
    strategy_path = Path(args[1]).resolve(strict=True)
    expected_version, expected_name = args[2], args[3]
    data_path = _development_data_path(args[4])
    if strategy_path.suffix.lower() != ".py":
        raise ValueError("Candidate must be Python source")

    from core.contract import verify_strategy_contract

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        development_df = pd.read_parquet(data_path)
        if (
            development_df.empty
            or not isinstance(development_df.index, pd.DatetimeIndex)
            or development_df.index.tz is None
            or str(development_df.index.tz) != "UTC"
        ):
            raise ValueError("Development Parquet must use a non-empty UTC DatetimeIndex")
        train_end = int(len(development_df) * 0.75)
        train_df = development_df.iloc[:train_end].copy()
        del development_df
        if len(train_df) < 300:
            raise ValueError("Need at least 300 training bars for signal comparison")

        strategy = load_strategy_from_file(
            strategy_path,
            expected_version=expected_version,
            module_name=f"dedupe_{expected_version}",
            expected_name=expected_name,
        )
        verify_strategy_contract(strategy, train_df)
        signal_series = strategy.generate_signals(train_df.copy())
        positions = validate_signal_series(signal_series, train_df.index, "train-only dedupe")
    return {"ok": True, "train_positions": positions.tolist()}


def validate_signal_series(signals: pd.Series, expected_index: pd.Index, label: str) -> np.ndarray:
    if not isinstance(signals, pd.Series):
        raise TypeError(
            f"{label}: generate_signals must return pd.Series, got {type(signals).__name__}"
        )
    if len(signals) != len(expected_index) or not signals.index.equals(expected_index):
        raise ValueError(f"{label}: signal index does not match the input index exactly")
    values = signals.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_count = int((~np.isfinite(values)).sum())
        raise ValueError(f"{label}: signals contain {bad_count} NaN or Inf values")
    if values.min() < -1.0 - 1e-9 or values.max() > 1.0 + 1e-9:
        raise ValueError(
            f"{label}: signals outside [-1, 1] (min={values.min():.6f}, max={values.max():.6f})"
        )
    return values


def _walk_forward_probe_prefix(strategy: BaseStrategy, n: int) -> int | None:
    """Find a small prefix just after a declared refit, where label leakage shows up."""
    try:
        source = textwrap.dedent(inspect.getsource(strategy.generate_signals))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return None

    constants: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value_node = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value_node = node.value
        else:
            continue
        if value_node is None:
            continue
        try:
            value = ast.literal_eval(value_node)
        except (ValueError, TypeError):
            continue
        if not isinstance(value, int) or isinstance(value, bool):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                constants[target.id.lower()] = value

    horizon = constants.get("horizon")
    refit_every = constants.get("refit_every")
    warmup = constants.get("warmup")
    if (
        horizon is None
        or refit_every is None
        or warmup is None
        or horizon < 1
        or not 168 <= refit_every <= 720
        or warmup < 1
    ):
        return None

    # Cut immediately after the first refit. This maximizes the chance that
    # forward labels in the training slice require candles beyond this prefix.
    prefix_n = warmup + 1
    return prefix_n if 300 <= prefix_n < n else None


def verify_and_generate_signals(
    strategy: BaseStrategy,
    dev_df: pd.DataFrame,
) -> tuple[pd.Series, dict[str, float | int]]:
    if not getattr(strategy, "name", None) or not getattr(strategy, "version", None):
        raise ValueError("Strategy must define non-empty name and version attributes")

    started = time.perf_counter()
    full_signals = strategy.generate_signals(dev_df.copy())
    full_run_sec = time.perf_counter() - started
    full_values = validate_signal_series(full_signals, dev_df.index, "full_dev")

    n = len(dev_df)
    active_indices = np.flatnonzero(np.abs(full_values) > 1e-9)
    if len(active_indices) == 0:
        prefix_n = min(int(n * 0.5), 2500)
    else:
        first_active = int(active_indices[0])
        prefix_n = max(first_active + 1000, 2500)
    upper_bound = n - 200 if n > 400 else int(n * 0.75)
    prefix_n = max(100, min(prefix_n, upper_bound))

    truncated_df = dev_df.iloc[:prefix_n].copy()
    started = time.perf_counter()
    truncated_signals = strategy.generate_signals(truncated_df)
    causality_check_sec = time.perf_counter() - started
    truncated_values = validate_signal_series(
        truncated_signals, truncated_df.index, "truncated_dev"
    )

    expected_prefix = full_values[:prefix_n]
    matches = np.isclose(expected_prefix, truncated_values, atol=1e-7, rtol=1e-6)
    if not bool(matches.all()):
        first_bad = int(np.flatnonzero(~matches)[0])
        max_diff = float(np.max(np.abs(expected_prefix - truncated_values)))
        raise ValueError(
            f"CausalityViolation: truncated prefix ({prefix_n} bars) diverged at "
            f"bar {first_bad} ({dev_df.index[first_bad]}), max_abs_diff={max_diff:.8g}"
        )

    # A long prefix can accidentally contain all leaked target candles. For
    # declared periodic ML refits, add one focused probe that ends inside the
    # first forward-label horizon after the initial fit.
    probe_n = _walk_forward_probe_prefix(strategy, n)
    if probe_n is not None and probe_n != prefix_n:
        probe_df = dev_df.iloc[:probe_n].copy()
        probe_started = time.perf_counter()
        probe_signals = strategy.generate_signals(probe_df)
        causality_check_sec += time.perf_counter() - probe_started
        probe_values = validate_signal_series(probe_signals, probe_df.index, "refit_edge_probe")
        probe_matches = np.isclose(full_values[:probe_n], probe_values, atol=1e-7, rtol=1e-6)
        if not bool(probe_matches.all()):
            first_bad = int(np.flatnonzero(~probe_matches)[0])
            max_diff = float(np.max(np.abs(full_values[:probe_n] - probe_values)))
            raise ValueError(
                f"CausalityViolation: refit-edge prefix ({probe_n} bars) diverged at "
                f"bar {first_bad} ({dev_df.index[first_bad]}), max_abs_diff={max_diff:.8g}"
            )

    timing = {
        "full_run_sec": round(full_run_sec, 3),
        "causality_check_sec": round(causality_check_sec, 3),
        "prefix_bars": int(prefix_n),
    }
    return pd.Series(full_values, index=dev_df.index, dtype=float), timing


class CachedVerifiedStrategy(BaseStrategy):
    """Reuse verified signals while preserving the kernel's exact truncation check."""

    def __init__(
        self,
        delegate: BaseStrategy,
        full_index: pd.Index,
        signals: pd.Series,
        dynamic_prefix_signals: pd.Series,
    ) -> None:
        self.name = delegate.name
        self.version = delegate.version
        self._delegate = delegate
        self._full_index = full_index.copy()
        self._signals = signals.copy()
        self._dynamic_prefix = dynamic_prefix_signals.copy()
        self._prefix_cache: list[tuple[pd.Index, pd.Series]] = [
            (self._dynamic_prefix.index.copy(), self._dynamic_prefix)
        ]
        self.core_cutoff_check_sec = 0.0

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        length = len(df)
        if length == len(self._full_index) and self._full_index.equals(df.index):
            return self._signals.iloc[:length].copy()
        for cached_index, cached_signals in self._prefix_cache:
            if cached_index.equals(df.index):
                return cached_signals.copy()

        # The locked kernel's own len(df)-50 prefix check reaches this path once.
        # Actually rerun the strategy there, validate it, and memoize for later
        # evaluator passes instead of masking the kernel's causality check.
        started = time.perf_counter()
        observed = self._delegate.generate_signals(df.copy())
        self.core_cutoff_check_sec += time.perf_counter() - started
        observed_values = validate_signal_series(observed, df.index, "kernel_truncated")
        expected_values = self._signals.iloc[:length].to_numpy(dtype=float)
        matches = np.isclose(expected_values, observed_values, atol=1e-7, rtol=1e-6)
        if not bool(matches.all()):
            first_bad = int(np.flatnonzero(~matches)[0])
            max_diff = float(np.max(np.abs(expected_values - observed_values)))
            raise ValueError(
                f"CausalityViolation: locked-kernel prefix ({length} bars) diverged at "
                f"bar {first_bad} ({df.index[first_bad]}), max_abs_diff={max_diff:.8g}"
            )
        self._prefix_cache.append((df.index.copy(), observed.copy()))
        return observed


def _run(args: list[str]) -> dict[str, Any]:
    if len(args) != 7:
        raise ValueError(
            "Usage: sandbox_worker.py <project_root> <champion.py> <candidate.py> "
            "<candidate_version> <strategy_name> <development_parquet> <leverage> <result_json_path>"
        )

    project_root = Path(args[0]).resolve(strict=True)
    if project_root != ROOT_DIR:
        raise RuntimeError("Sandbox worker project root does not match this workspace")
    champion_path = Path(args[1]).resolve(strict=True)
    candidate_path = Path(args[2]).resolve(strict=True)
    expected_version = args[3]
    expected_name = args[4]
    data_path = _development_data_path(args[5])
    leverage = float(args[6])
    if candidate_path.suffix.lower() != ".py" or champion_path.suffix.lower() != ".py":
        raise ValueError("Champion and candidate must be Python source files")

    # The loader already partitions the sealed holdout into data/sealed_oos.
    # This process reads only the development partition, so there is no second
    # 20% slice that would silently discard part of development history.
    from core.backtester import evaluate_promotion_candidate

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        dev_df = pd.read_parquet(data_path)
        if dev_df.empty or not isinstance(dev_df.index, pd.DatetimeIndex) or dev_df.index.tz is None:
            raise ValueError("Development Parquet must have a non-empty timezone-aware DatetimeIndex")
        if str(dev_df.index.tz) != "UTC":
            raise ValueError("Development Parquet timestamps must use UTC")
        if len(dev_df) < 300:
            raise ValueError("Need at least 300 development bars for strategy verification")

        candidate = load_strategy_from_file(
            candidate_path,
            expected_version=expected_version,
            module_name=f"candidate_{expected_version}",
            expected_name=expected_name,
        )
        candidate_signals, timing = verify_and_generate_signals(candidate, dev_df)
        dynamic_prefix_n = int(timing["prefix_bars"])
        dynamic_prefix_signals = candidate_signals.iloc[:dynamic_prefix_n].copy()
        cached_candidate = CachedVerifiedStrategy(
            candidate, dev_df.index, candidate_signals, dynamic_prefix_signals
        )
        champion_version = "v000" if champion_path.stem == "v000_baseline" else champion_path.stem
        champion = load_strategy_from_file(
            champion_path,
            expected_version=champion_version,
            module_name=f"champion_{champion_version}",
        )
        decision = evaluate_promotion_candidate(cached_candidate, champion, dev_df, leverage=leverage)
        timing["kernel_cutoff_check_sec"] = round(cached_candidate.core_cutoff_check_sec, 3)
        if isinstance(decision.get("candidate"), dict):
            decision["candidate"]["timing_sec"] = timing

    decision["development_last_timestamp_utc"] = dev_df.index[-1].isoformat()
    decision["oos_loaded"] = False
    return decision


def _write_result(result_path: Path, payload: dict[str, Any]) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary_path, result_path)


def main() -> int:
    result_path = Path(sys.argv[-1]).resolve() if len(sys.argv) >= 2 else None
    try:
        if result_path is None:
            raise ValueError("A result JSON file path is required")
        args = sys.argv[1:-1]
        if args and args[0] == "--train-signals":
            result = _train_signals_only(args[1:])
        else:
            result = _run(args)
        _write_result(result_path, result)
        return 0
    except Exception as exc:
        if result_path is not None:
            _write_result(result_path, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
