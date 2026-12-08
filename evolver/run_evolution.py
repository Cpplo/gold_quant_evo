"""Run exactly one guarded evolution attempt with recoverable archive commits."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import LLMResponse, ask_llm, mark_parse_status, validate_credentials

STRATEGIES_DIR = ROOT / "strategies"
ARCHIVE_DIR = ROOT / "archive"
ARCHIVE_FILE = ARCHIVE_DIR / "registry.json"
REJECTED_CANDIDATE_DIR = ARCHIVE_DIR / "rejected_candidates"
TRANSACTION_FILE = ARCHIVE_DIR / "evolution_transaction.json"
LOCK_FILE = ARCHIVE_DIR / "evolver.lock"
DATA_FILE = ROOT / "data" / "development_v2" / "paxgusdt_1h_v3_cross_dev.parquet"
WORKER_FILE = ROOT / "evolver" / "sandbox_worker.py"
DEFAULT_LEVERAGE = 1.0
EVAL_TIMEOUT_SEC = 120
MAX_SIGNAL_DEDUP_REPROMPTS = 2
_TRAIN_SIGNAL_CACHE: dict[tuple[str, str], np.ndarray] = {}
MUTATION_FAMILIES: tuple[dict[str, str], ...] = (
    {
        "name": "breakout_confirmation",
        "instruction": "Change entry confirmation only. Keep the v001 120/48 channels and entry-locked sizing; test a second close confirmation or a causal 0.25*ATR(24) breakout buffer.",
    },
    {
        "name": "dual_window_vol_sizing",
        "instruction": "Change the entry-time volatility estimator only. Keep v001 120/48 entry/exit signals identical; compare max(rvol_24h, rvol_168h) or a causal range-based estimator. Size is fixed until exit.",
    },
    {
        "name": "asymmetric_long_short_windows",
        "instruction": "Change long-versus-short entry or exit channel lengths only. Keep entry-locked sizing and the rest of v001 unchanged; use slower long breakout horizons and/or a somewhat faster short exit.",
    },
    {
        "name": "funding_or_regime_gate",
        "instruction": "Add one causal funding or volatility-regime gate only. Preserve v001's 120/48 channels and entry-locked size; skip or halve entry size only when the gate identifies adverse carry or chop.",
    },
    {
        "name": "non_donchian_slow_primitive",
        "instruction": "Replace the Donchian entry/exit primitive only with a distinct slow breakout/trend rule, such as a wide Keltner channel with a 120h+ center. Preserve entry-locked sizing and the other v001 mechanics.",
    },
)
ALLOWED_ROOT_IMPORTS = {"numpy", "pandas", "math", "core", "sklearn", "lightgbm"}
ALLOWED_PROJECT_IMPORTS = {"core.contract"}
ALLOWED_SKLEARN_SUBMODULES = {
    "linear_model", "ensemble", "tree", "preprocessing", "pipeline",
    "impute", "decomposition", "cluster", "naive_bayes", "neighbors",
    "svm", "feature_selection", "calibration",
}
APPROVED_LIGHTGBM_EXPORTS = {
    "LGBMClassifier", "LGBMRegressor",
}
FORBIDDEN_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
}
FORBIDDEN_ATTRS = {
    "__subclasses__", "__builtins__", "__globals__", "__code__", "__class__",
    "__bases__", "__mro__", "__import__", "Booster",
    "read_csv", "read_fwf", "read_table", "read_parquet", "read_pickle", "read_json",
    "read_excel", "read_feather", "read_hdf", "read_sql", "read_html", "read_xml",
    "read_clipboard", "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel",
    "to_feather", "to_hdf", "to_sql", "fromfile", "load", "save", "savez", "savetxt",
    "memmap", "urlopen", "urlretrieve", "fetch_openml", "fetch_20newsgroups",
    "dump", "HDFStore", "ExcelFile", "open_memmap", "save_model", "load_model",
    "save_binary", "dump_model", "model_to_string", "get_rdataset",
}
SAFE_DUNDERS = {"__init__"}

SYSTEM_PROMPT = """You are a quantitative researcher evolving a 1-hour Gold/USDT perpetual futures strategy using the v3 cross-asset development dataset.
Return ONLY a valid JSON object with exact keys:
{
  "hypothesis": "1-2 sentence rationale for this change",
  "strategy_name": "short_snake_case_name",
  "code": "complete Python module source code"
}

Hard rules for "code":
1. Import ONLY from: numpy, pandas, math, core.contract (BaseStrategy), lightgbm (LGBMClassifier/LGBMRegressor), or sklearn submodules (linear_model, ensemble, tree, preprocessing, pipeline, impute, decomposition, cluster, naive_bayes, neighbors, svm, feature_selection, calibration). Do NOT use bare `import sklearn`, filesystem, network, environment, or operating-system modules.
2. Define exactly ONE class inheriting from BaseStrategy with class attributes `name` and `version`; set `name` to the returned `strategy_name` and `version` to the requested `candidate_version`.
3. Implement `generate_signals(self, df: pd.DataFrame) -> pd.Series` returning finite float values strictly in [-1.0, 1.0], aligned to `df.index`, with zero NaNs (fill warmup with 0.0).
4. Strictly causal: never use negative shifts, centered windows, full-series normalization, or future candles. A signal computed at candle close executes one bar later.
5. Walk-forward ML rules (if using sklearn or lightgbm):
   - NEVER call `.fit()` on the full DataFrame. Use strictly causal expanding or rolling walk-forward refits.
   - Enforce an H-bar label embargo: when refitting at bar `t` for an H-bar forward target, fit ONLY on rows ending at `t - H`, so no target uses prices after bar `t`; fit any scaler or imputer inside the same training slice.
   - Refit periodically every 168 to 720 bars rather than every bar. Keep typical runtime well under 60 seconds; the subprocess has a hard 120-second timeout.
   - Always set `random_state=42` and `n_jobs=1`; for LightGBM set `verbose=-1` and use regularized shallow trees (for example, `max_depth=3..5`, `num_leaves=7..15`, `min_child_samples>=30`).
6. Columns available: ['open', 'high', 'low', 'close', 'volume', 'funding_rate', 'btc_close', 'btc_volume', 'btc_funding_rate', 'eth_close', 'eth_volume', 'paxg_spot_close', 'paxg_spot_volume'].
7. Aim for higher Validation Sharpe, positive Train Sharpe, Validation MaxDD better than -15%, at least 40 validation trades, and positive Sharpe under 2x fees/slippage.
8. Signals are target held positions at every bar, not one-bar entry spikes. Hold positions across bars using causal trend/regime states and explicit entries/exits. Target 15-30 trades on the main validation slice and 40-60 trades summed across rolling validation windows (`validation_window_trade_count >= 40`); keep validation exposure near 40%-70%.
9. The active v2a champion has Validation Sharpe above 0.5, so long/short positions are allowed. Use confirmed medium-slow breakouts in both directions; avoid blind reversals and exit to flat when the channel or regime invalidates the position.
10. Entry-locked sizing is allowed: compute a causal volatility-based size once when entering, clip it to [0.25, 0.80], and keep it fixed until exit. Do not resize positions during a trade. Use discrete {-1, 0, 1} positions otherwise. Every strategy needs explicit exits; never use buy-and-hold.
11. Build around the v002 seed's 120h Donchian entry / 48h exit long-short structure and its entry-locked PAXG-BTC 72h correlation dampener. Keep the 120/48 entry and exit timestamps intact unless the selected mutation family explicitly changes one; target at least 40 rolling trades.
12. If calling `.fit()` inside a loop, use a literal integer refit cadence from 168 to 720 directly in a supported loop header (`for t in range(warmup, n, 168):`) or guard (`if t % 168 == 0:`). Do not store the cadence in a variable for the AST checker.
13. Avoid 3.5*ATR trailing exits: the v2a 120/48 ATR-stop probe produced 58 rolling trades and -0.60 Sharpe under 2x costs. Prefer the tested channel exit with entry-locked sizing.
14. Beat the active v002 seed (Validation Sharpe about 1.56, 2x-cost Sharpe about 1.18, worst rolling-fold drawdown about -9.23%) while keeping worst rolling-fold drawdown above -15% and at least 40 rolling trades. Keep the strategy low-parameter and causal.
15. If the user payload includes a best near-miss candidate, refine its code when available and directly address its failed gates while preserving all contract, causality, and safety rules. If its code is marked unavailable, do not claim to have inspected that source.
16. Static AST constraints: define `name = "..."` and `version = "..."` as plain string-literal class attributes; no `__init__` or `super().__init__` is needed. Do not use `**kwargs` or `*args` unpacking in calls; pass arguments explicitly. Do not access dunder attributes or use dynamic reflection such as `getattr`, `setattr`, `eval`, or `exec`.
17. Follow the single `mutation_family` specified in the user payload. Change only that axis relative to the champion; keep all other champion mechanics fixed. Do not re-tune only the volatility-size constants or repeat a rejected structural signature.
18. External raw series are aligned to the same UTC bar index, but a candle's close is only known at that candle's close. Before using BTC, ETH, spot, funding, basis, ratios, correlations, or volume features in a signal decision, lag them causally (normally with `.shift(1)`); compute rolling comparisons from prior observations. Keep cross-asset effects as entry-locked sizing or confirmation, not standalone high-frequency trades.
"""

FRESH_SEED_SYSTEM_PROMPT = """You are a quantitative researcher creating a fresh 1-hour PAXG/USDT perpetual futures strategy.
Return ONLY a valid JSON object with exactly these keys:
{"hypothesis":"1-2 sentence rationale","strategy_name":"short_snake_case_name","code":"complete Python module source code"}

Rules for code:
1. Import only numpy, pandas, math, core.contract.BaseStrategy, approved LightGBM exports, or approved sklearn submodules. No filesystem, network, environment, process, or operating-system access.
2. Define exactly one BaseStrategy subclass with name matching strategy_name and version matching candidate_version. Its generate_signals(df) returns a finite float Series aligned to df.index, in [-1, 1], with no NaNs.
3. Use only causal features and windows. No negative shifts, centered windows, full-series normalization, or future candles. Decisions execute one bar later.
4. With the current nonpositive champion, use long-only/flat discrete positions. Require a fast 12-72h entry/exit rule that repeatedly returns to 0.0; avoid slow filters that pin exposure at 1.0. Aim for 20-75% validation exposure and 15-50 main-validation trades.
5. Keep the strategy simple (fewer than 6 tuned parameters), reduce churn, and use explicit exit-to-flat logic. Probe results favor testing EMA 24/72 and Donchian 72/24 families, but create a new strategy rather than copying a rejected candidate.
6. Promotion requires positive Train Sharpe, Validation Sharpe above zero and the champion, Validation drawdown better than -15%, at least 40 trades summed across rolling validation windows, and positive return and Sharpe under 2x costs.
7. If using ML, use causal rolling/expanding fits with an H-bar target embargo, fit preprocessing only inside each training fold, refit every 168-720 bars using a literal cadence, and set random_state=42, n_jobs=1 (LightGBM verbose=-1, shallow regularized trees).
8. Static AST constraints: define `name = "..."` and `version = "..."` as plain string-literal class attributes; no `__init__` or `super().__init__` is needed. Do not use `**kwargs` or `*args` unpacking in calls; pass arguments explicitly. Do not access dunder attributes or use dynamic reflection such as `getattr`, `setattr`, `eval`, or `exec`.

Causal Donchian reference (exclude the current bar from the channel):
```python
def generate_signals(self, df: pd.DataFrame) -> pd.Series:
    close = df["close"].astype(float)
    high_prev = df["high"].astype(float).shift(1)
    low_prev = df["low"].astype(float).shift(1)
    upper = high_prev.rolling(72, min_periods=72).max()
    lower = low_prev.rolling(24, min_periods=24).min()
    positions = np.zeros(len(df), dtype=float)
    in_position = 0.0
    for i in range(72, len(df)):
        if in_position == 0.0 and close.iloc[i] > upper.iloc[i]:
            in_position = 1.0
        elif in_position == 1.0 and close.iloc[i] < lower.iloc[i]:
            in_position = 0.0
        positions[i] = in_position
    return pd.Series(positions, index=df.index, dtype=float)
```
"""


class CandidateImportGuard(ast.NodeVisitor):
    """Reject unapproved imports and common file, process, and network access paths."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.loop_depth = 0
        self.periodic_refit_depth = 0

    @staticmethod
    def _is_periodic_refit_guard(test: ast.expr) -> bool:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
            return False
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod):
            interval, zero = left.right, right
        elif isinstance(right, ast.BinOp) and isinstance(right.op, ast.Mod):
            interval, zero = right.right, left
        else:
            return False
        return (
            isinstance(test.ops[0], ast.Eq)
            and isinstance(interval, ast.Constant)
            and isinstance(interval.value, int)
            and 168 <= interval.value <= 720
            and isinstance(zero, ast.Constant)
            and zero.value == 0
        )

    @staticmethod
    def _is_periodic_refit_loop(node: ast.For) -> bool:
        call = node.iter
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "range":
            return False
        if len(call.args) != 3 or call.keywords:
            return False
        interval = call.args[2]
        return (
            isinstance(interval, ast.Constant)
            and isinstance(interval.value, int)
            and 168 <= interval.value <= 720
        )

    def visit_For(self, node: ast.For) -> None:
        guarded = self._is_periodic_refit_loop(node)
        self.loop_depth += 1
        self.visit(node.target)
        self.visit(node.iter)
        if guarded:
            self.periodic_refit_depth += 1
        for statement in node.body:
            self.visit(statement)
        if guarded:
            self.periodic_refit_depth -= 1
        for statement in node.orelse:
            self.visit(statement)
        self.loop_depth -= 1

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_While(self, node: ast.While) -> None:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        guarded = self._is_periodic_refit_guard(node.test)
        if guarded:
            self.periodic_refit_depth += 1
        for statement in node.body:
            self.visit(statement)
        if guarded:
            self.periodic_refit_depth -= 1
        for statement in node.orelse:
            self.visit(statement)

    def _check_module(self, module: str, level: int = 0) -> None:
        if level:
            self.errors.append("Relative imports are not allowed")
            return
        if module in ALLOWED_PROJECT_IMPORTS:
            return
        root = module.split(".", 1)[0]
        if root not in ALLOWED_ROOT_IMPORTS:
            self.errors.append(f"Import is not approved: {module}")
        if root == "core" and module != "core.contract":
            self.errors.append(f"Only core.contract may be imported from core (got {module})")
        sklearn_parts = module.split(".")
        if root == "sklearn" and (
            len(sklearn_parts) < 2 or sklearn_parts[1] not in ALLOWED_SKLEARN_SUBMODULES
        ):
            self.errors.append(f"Forbidden sklearn submodule: {module}")
        if root == "lightgbm" and module != "lightgbm":
            self.errors.append(f"LightGBM submodule is not approved: {module}")
        if module.startswith(("pandas.io", "numpy.lib.npyio", "scipy.io")):
            self.errors.append(f"I/O import is not allowed: {module}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if module == "sklearn":
            self.errors.append("Bare sklearn imports are not allowed; import an approved sklearn submodule")
        else:
            self._check_module(module, node.level)
        root = module.split(".", 1)[0]
        for alias in node.names:
            if module == "core.contract" and alias.name != "BaseStrategy":
                self.errors.append("Only BaseStrategy may be imported from core.contract")
            if module == "lightgbm" and alias.name not in APPROVED_LIGHTGBM_EXPORTS:
                self.errors.append(f"LightGBM export is not approved: {alias.name}")
            if alias.name in {"io", "_io", "os", "sys", "subprocess", "socket", "pathlib", "shutil"}:
                self.errors.append(f"Import is not approved: {module}.{alias.name}")
            if root == "pandas" and alias.name.startswith("read_"):
                self.errors.append(f"I/O import is not allowed: {module}.{alias.name}")
            if (
                root == "sklearn"
                and len(module.split(".")) > 1
                and module.split(".")[1] in ALLOWED_SKLEARN_SUBMODULES
                and alias.name.startswith(("fetch_", "load_"))
            ):
                self.errors.append(f"Dataset I/O import is not allowed: {module}.{alias.name}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            self.errors.append(f"Call is not allowed: {node.func.id}()")
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name in FORBIDDEN_ATTRS or name.startswith(("fetch_", "read_", "load_", "write_", "save", "dump", "open_", "download")):
                self.errors.append(f"I/O or network operation is not allowed: {name}()")
            if name == "fit" and self.loop_depth and not self.periodic_refit_depth:
                self.errors.append("ML fit() inside a loop must be guarded by a 168–720 bar refit interval")
        blocked_path_keywords = {
            "file", "path", "path_or_buf", "filepath_or_buffer", "filename", "fname",
            "model_file", "init_model", "save_path",
        }
        if any(keyword.arg in blocked_path_keywords for keyword in node.keywords):
            self.errors.append("File path arguments are not allowed in candidate calls")
        for keyword in node.keywords:
            if keyword.arg is None:
                self.errors.append("Dynamic keyword expansion is not allowed in candidate calls")
            elif keyword.arg in {"n_jobs", "num_threads", "nthread", "nthreads"}:
                value = keyword.value
                if not isinstance(value, ast.Constant) or value.value not in {1, "1"}:
                    self.errors.append("ML estimators must explicitly use one thread when setting thread parameters")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr.startswith("__") and node.attr not in SAFE_DUNDERS
        ) or node.attr in {"io", "_io"}:
            self.errors.append(f"Runtime introspection or I/O access is not allowed: {node.attr}")
        if node.attr in FORBIDDEN_ATTRS or node.attr.startswith(("fetch_", "read_", "load_", "write_", "save", "dump", "open_", "download")):
            self.errors.append(f"I/O or network attribute is not allowed: {node.attr}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name.startswith("__") and node.name.endswith("__") and node.name not in SAFE_DUNDERS:
            self.errors.append(f"Runtime introspection or I/O access is not allowed: {node.name}")
        if node.name == "__init__":
            positional = [*node.args.posonlyargs, *node.args.args]
            required_positional = len(positional) - len(node.args.defaults)
            required_keyword_only = sum(default is None for default in node.args.kw_defaults)
            # A strategy is instantiated with no arguments (apart from bound self).
            if required_positional > 1 or required_keyword_only:
                self.errors.append("Strategy __init__ must be callable without arguments")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node.name.startswith("__") and node.name.endswith("__") and node.name not in SAFE_DUNDERS:
            self.errors.append(f"Runtime introspection or I/O access is not allowed: {node.name}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if (
            node.id in {"__builtins__", "__loader__", "__spec__"} | FORBIDDEN_CALLS
            or (node.id.startswith("__") and node.id.endswith("__") and node.id not in SAFE_DUNDERS)
        ):
            self.errors.append(f"Runtime introspection is not allowed: {node.id}")
        self.generic_visit(node)


def validate_candidate_source(source: str) -> None:
    if len(source.encode("utf-8")) > 100_000:
        raise ValueError("Candidate source exceeds the 100 KB limit")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"Candidate has invalid Python syntax: {exc}") from exc
    guard = CandidateImportGuard()
    guard.visit(tree)
    if guard.errors:
        raise ValueError("AST safety check failed: " + "; ".join(dict.fromkeys(guard.errors)))


def check_ast_safety(code: str) -> tuple[bool, str]:
    """Return the pasted orchestrator's bool/detail interface for guarded source."""
    try:
        validate_candidate_source(code)
    except (SyntaxError, ValueError) as exc:
        detail = str(exc)
        prefix = "AST safety check failed: "
        if detail.startswith(prefix):
            detail = detail[len(prefix):]
        return False, detail.split("; ", maxsplit=1)[0]
    return True, "ok"


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
        return node.value.strip()
    return None


def extract_class_strategy_name(code: str) -> str | None:
    """Read a literal instance or class name from candidate source without execution."""
    tree = ast.parse(code)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if not classes:
        return None

    target_cls = next(
        (
            cls
            for cls in classes
            if any(
                (isinstance(base, ast.Name) and base.id == "BaseStrategy")
                or (isinstance(base, ast.Attribute) and base.attr == "BaseStrategy")
                for base in cls.bases
            )
        ),
        classes[0],
    )
    class_name: str | None = None
    init_name: str | None = None

    for item in target_cls.body:
        if isinstance(item, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == "name" for target in item.targets):
                class_name = _const_str(item.value) or class_name
        elif isinstance(item, ast.AnnAssign):
            if isinstance(item.target, ast.Name) and item.target.id == "name":
                class_name = _const_str(item.value) or class_name
        elif isinstance(item, ast.FunctionDef) and item.name == "__init__":
            for sub in ast.walk(item):
                if isinstance(sub, ast.Assign):
                    for target in sub.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                            and target.attr == "name"
                        ):
                            init_name = _const_str(sub.value) or init_name
                elif isinstance(sub, ast.AnnAssign):
                    target = sub.target
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and target.attr == "name"
                    ):
                        init_name = _const_str(sub.value) or init_name
    return init_name or class_name


def _utc_run_id() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H-%M-%SZ") + "-" + uuid4().hex[:8], now.isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _exclusive_lock():
    """Cross-platform exclusive lock held for the full single-iteration transaction."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if handle.read(1) == b"":
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return handle
    except Exception:
        handle.close()
        raise


def _release_lock(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _old_metric_view(report: dict[str, Any]) -> dict[str, Any]:
    splits = report.get("splits", {}) if isinstance(report.get("splits"), dict) else {}
    result: dict[str, Any] = {}
    for split in ("train", "validation"):
        metrics = splits.get(split)
        if not isinstance(metrics, dict):
            continue
        result[split] = {
            key: metrics[key]
            for key in (
                "total_return_pct", "sharpe_ratio", "max_drawdown_pct", "profit_factor",
                "trade_count", "liquidated", "long_net_pnl_pct", "short_net_pnl_pct",
                "time_in_market_pct", "top5_trade_pnl_pct", "top5_trade_concentration_pct",
            ) if key in metrics
        }
    folds = []
    for fold in report.get("walk_forward", []) if isinstance(report.get("walk_forward"), list) else []:
        if not isinstance(fold, dict) or not isinstance(fold.get("validation"), dict):
            continue
        item = {"fold": fold.get("fold"), "validation": fold["validation"]}
        if isinstance(fold.get("validation_period"), dict):
            item["validation_period"] = fold["validation_period"]
        folds.append(item)
    if folds:
        result["walk_forward_validation"] = folds
    if isinstance(report.get("leverage"), (int, float)):
        result["leverage"] = report["leverage"]
    return result


_METRIC_KEYS = {
    "total_return_pct", "sharpe_ratio", "max_drawdown_pct", "profit_factor", "trade_count",
    "liquidated", "long_net_pnl_pct", "short_net_pnl_pct", "time_in_market_pct",
    "top5_trade_pnl_pct", "top5_trade_concentration_pct",
}


def _clean_existing_run(row: dict[str, Any]) -> dict[str, Any]:
    """Whitelist registry fields and remove any accidental sealed-holdout material."""
    allowed = {
        "run_id", "timestamp_utc", "status", "version", "parent_version", "code_path",
        "candidate_code_path",
        "code_hash", "hypothesis", "strategy_name", "diagnostics", "passed_gates", "failed_gates", "reason",
        "data_scope", "data_hash", "data_latest_timestamp", "stress_validation",
        "mutation_family", "mutation_seed_version", "structural_signature", "duplicate_attempts",
        "sensitivity_check",
    }
    clean = {key: row[key] for key in allowed if key in row}
    if "failed_gates" not in clean and isinstance(row.get("checks"), dict):
        clean["failed_gates"] = [
            name for name, check in row["checks"].items()
            if isinstance(check, dict) and check.get("passed") is False
        ]
    if "reason" not in clean and isinstance(row.get("rejection_reasons"), list):
        clean["reason"] = "; ".join(str(item) for item in row["rejection_reasons"])[:500]
    diagnostics = row.get("diagnostics")
    if isinstance(diagnostics, dict):
        safe_diag: dict[str, Any] = {}
        if isinstance(diagnostics.get("leverage"), (int, float)):
            safe_diag["leverage"] = diagnostics["leverage"]
        for split in ("train", "validation"):
            metrics = diagnostics.get(split)
            if isinstance(metrics, dict):
                safe_diag[split] = {k: v for k, v in metrics.items() if k in _METRIC_KEYS}
        folds = diagnostics.get("walk_forward_validation", [])
        if isinstance(folds, list):
            safe_diag["walk_forward_validation"] = [
                {
                    "fold": fold.get("fold"),
                    "validation": {
                        k: v for k, v in fold.get("validation", {}).items() if k in _METRIC_KEYS
                    },
                    **({"validation_period": fold.get("validation_period", {})}
                       if row.get("data_scope") == "development_only" else {}),
                }
                for fold in folds if isinstance(fold, dict) and isinstance(fold.get("validation"), dict)
            ]
        clean["diagnostics"] = safe_diag
        timing = diagnostics.get("timing_sec")
        if isinstance(timing, dict):
            safe_diag["timing_sec"] = {
                key: timing[key]
                for key in (
                    "full_run_sec",
                    "causality_check_sec",
                    "prefix_bars",
                    "kernel_cutoff_check_sec",
                )
                if key in timing
            }
    stress = row.get("stress_validation")
    if isinstance(stress, dict) and row.get("data_scope") == "development_only":
        clean["stress_validation"] = {k: v for k, v in stress.items() if k in _METRIC_KEYS | {"split"}}
    if row.get("data_scope") != "development_only":
        clean.pop("data_hash", None)
        clean.pop("data_latest_timestamp", None)
        clean.pop("stress_validation", None)
        clean.pop("candidate_code_path", None)
    elif "candidate_code_path" in clean:
        try:
            candidate_path = (ROOT / clean["candidate_code_path"]).resolve(strict=True)
            candidate_path.relative_to(REJECTED_CANDIDATE_DIR.resolve())
            if not candidate_path.is_file():
                raise ValueError("candidate source is not a file")
            clean["candidate_code_path"] = candidate_path.relative_to(ROOT).as_posix()
        except (OSError, RuntimeError, ValueError, TypeError):
            clean.pop("candidate_code_path", None)
    return clean


def _read_registry() -> dict[str, Any]:
    if not ARCHIVE_FILE.exists():
        return {"champion_version": "v000", "oos_sealed": True, "runs": []}
    payload = json.loads(ARCHIVE_FILE.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if payload.get("oos_sealed") is False:
            raise RuntimeError("Registry marks the OOS holdout as unsealed; evolution is disabled")
        runs = payload.get("runs")
        if not isinstance(runs, list):
            raise ValueError("registry.json must contain a runs list")
        return {
            "champion_version": str(payload.get("champion_version", "v000")),
            "oos_sealed": True,
            "runs": [_clean_existing_run(row) for row in runs if isinstance(row, dict)],
        }
    if isinstance(payload, list):
        # Migrate the Phase 1 list format in memory; persist with the next outcome.
        runs = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            report = item.get("evaluation") if isinstance(item.get("evaluation"), dict) else item
            version = item.get("version", report.get("version", "v000"))
            runs.append({
                "run_id": item.get("run_id", "phase1-baseline"),
                "status": "baseline" if version == "v000" else "promoted",
                "version": version,
                "parent_version": None,
                "code_path": "strategies/v000_baseline.py" if version == "v000" else item.get("candidate_file"),
                "code_hash": item.get("code_hash", item.get("code_sha256")),
                "hypothesis": item.get("hypothesis", "Phase 1 baseline"),
                "diagnostics": _old_metric_view(report),
                "passed_gates": [],
                "failed_gates": [],
                "data_scope": "development_only",
            })
        champion = next((x.get("version") for x in reversed(runs) if x.get("status") == "promoted"), "v000")
        return {"champion_version": champion, "oos_sealed": True, "runs": runs}
    raise ValueError("archive/registry.json must contain a registry object or legacy list")


def _atomic_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(name)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    return temp_path


def _recover_transaction() -> None:
    if not TRANSACTION_FILE.exists():
        return
    journal = json.loads(TRANSACTION_FILE.read_text(encoding="utf-8"))
    candidate_tmp = Path(journal["candidate_tmp"]) if journal.get("candidate_tmp") else None
    candidate_final = Path(journal["candidate_final"]) if journal.get("candidate_final") else None
    rejected_tmp = Path(journal["rejected_tmp"]) if journal.get("rejected_tmp") else None
    rejected_final = Path(journal["rejected_final"]) if journal.get("rejected_final") else None
    registry_tmp = Path(journal["registry_tmp"])
    if candidate_final is not None:
        candidate_final.parent.mkdir(parents=True, exist_ok=True)
        if candidate_tmp is not None and candidate_tmp.exists():
            os.replace(candidate_tmp, candidate_final)
        elif not candidate_final.exists():
            raise RuntimeError("Interrupted promotion cannot be recovered: staged strategy is missing")
    if rejected_final is not None:
        rejected_final.parent.mkdir(parents=True, exist_ok=True)
        if rejected_tmp is not None and rejected_tmp.exists():
            os.replace(rejected_tmp, rejected_final)
        elif not rejected_final.exists():
            raise RuntimeError("Interrupted rejection cannot be recovered: staged candidate source is missing")
    if registry_tmp.exists():
        os.replace(registry_tmp, ARCHIVE_FILE)
    else:
        current = _read_registry()
        if not any(row.get("run_id") == journal.get("run_id") for row in current["runs"]):
            raise RuntimeError("Interrupted archive commit cannot be recovered: staged registry is missing")
    TRANSACTION_FILE.unlink()


def _commit(
    registry: dict[str, Any],
    run_id: str,
    candidate_source: str | None = None,
    version: str | None = None,
    rejected_source: str | None = None,
    rejected_code_hash: str | None = None,
) -> None:
    candidate_tmp: Path | None = None
    candidate_final: Path | None = None
    rejected_tmp: Path | None = None
    rejected_final: Path | None = None
    if candidate_source is not None and version is not None:
        candidate_final = STRATEGIES_DIR / f"{version}.py"
        if candidate_final.exists():
            raise FileExistsError(f"Refusing to overwrite strategy version {version}")
        fd, name = tempfile.mkstemp(prefix=f".{version}.", suffix=".tmp", dir=STRATEGIES_DIR)
        candidate_tmp = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            out.write(candidate_source)
            out.flush()
            os.fsync(out.fileno())
    if rejected_source is not None:
        if rejected_code_hash is None or not re.fullmatch(r"sha256:[0-9a-f]{64}", rejected_code_hash):
            raise ValueError("A valid code hash is required when archiving a rejected candidate")
        REJECTED_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
        rejected_final = REJECTED_CANDIDATE_DIR / f"{rejected_code_hash[7:]}.py"
        if rejected_final.exists():
            existing_hash = "sha256:" + hashlib.sha256(rejected_final.read_bytes()).hexdigest()
            if existing_hash != rejected_code_hash:
                raise RuntimeError("Rejected candidate archive hash collision")
        else:
            fd, name = tempfile.mkstemp(prefix=f".{rejected_final.stem}.", suffix=".tmp", dir=REJECTED_CANDIDATE_DIR)
            rejected_tmp = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
                out.write(rejected_source)
                out.flush()
                os.fsync(out.fileno())
    registry_tmp = _atomic_json(ARCHIVE_FILE, registry)
    journal = {
        "run_id": run_id,
        "candidate_tmp": str(candidate_tmp) if candidate_tmp else None,
        "candidate_final": str(candidate_final) if candidate_final else None,
        "rejected_tmp": str(rejected_tmp) if rejected_tmp else None,
        "rejected_final": str(rejected_final) if rejected_final else None,
        "registry_tmp": str(registry_tmp),
    }
    journal_tmp = _atomic_json(TRANSACTION_FILE, journal)
    os.replace(journal_tmp, TRANSACTION_FILE)
    if candidate_tmp is not None and candidate_final is not None:
        os.replace(candidate_tmp, candidate_final)
    if rejected_tmp is not None and rejected_final is not None:
        os.replace(rejected_tmp, rejected_final)
    os.replace(registry_tmp, ARCHIVE_FILE)
    TRANSACTION_FILE.unlink()


def _development_cache() -> tuple[Any, str, str]:
    if not DATA_FILE.is_file():
        raise FileNotFoundError("Development Parquet cache is missing; run Phase 1 first")
    import pandas as pd
    df = pd.read_parquet(DATA_FILE)
    required = {"open", "high", "low", "close", "volume", "funding_rate"}
    if not required.issubset(df.columns):
        raise ValueError("Development cache is missing required market columns")
    if df.empty or not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Development cache must have a non-empty UTC DatetimeIndex")
    if str(df.index.tz) != "UTC" or not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Development cache timestamps must be unique, ordered UTC timestamps")
    if not df.index.equals(df.index.floor("h")):
        raise ValueError("Development cache timestamps must be aligned to hourly candle boundaries")
    if len(df.index) > 1 and not (df.index.to_series().diff().dropna() <= pd.Timedelta(hours=1)).all():
        raise ValueError("Development cache has timestamp gaps larger than one hour")
    latest = pd.Timestamp(df.index[-1]).isoformat()
    return df, _sha256_file(DATA_FILE), latest


def _champion_path(version: str) -> Path:
    if version != "v000" and not (version.startswith("v") and version[1:].isdigit()):
        raise ValueError("Registry champion_version is not a valid strategy version")
    path = STRATEGIES_DIR / ("v000_baseline.py" if version == "v000" else f"{version}.py")
    if not path.is_file():
        raise FileNotFoundError(f"Champion code file not found for {version}")
    return path


def _report_for(registry: dict[str, Any], version: str) -> dict[str, Any]:
    for run in reversed(registry["runs"]):
        if run.get("version") == version and run.get("status") in {"baseline", "promoted"}:
            diagnostics = run.get("diagnostics")
            if not isinstance(diagnostics, dict) or not diagnostics.get("train") or not diagnostics.get("validation"):
                continue
            required = {"long_net_pnl_pct", "short_net_pnl_pct", "time_in_market_pct", "top5_trade_concentration_pct"}
            folds = diagnostics.get("walk_forward_validation")
            complete = (
                diagnostics.get("leverage") == 1.0
                and required.issubset(diagnostics["validation"])
                and isinstance(folds, list)
                and bool(folds)
            )
            if complete:
                return diagnostics
    raise RuntimeError(
        f"Champion {version} lacks fresh 1x Train/Validation and rolling diagnostics; "
        "run run_phase1.py to refresh the development-only baseline report"
    )


def _structural_signature(source: str) -> str:
    """Summarize common strategy structure without executing candidate code."""
    lowered = source.lower()
    parts: list[str] = []
    if "rolling(" in lowered and ("high" in lowered or "low" in lowered):
        parts.append("donchian/channel")
    elif "keltner" in lowered or ("atr" in lowered and "ewm" in lowered):
        parts.append("keltner/atr")
    elif "zscore" in lowered or "z_score" in lowered:
        parts.append("zscore/mr")
    elif "ewm(" in lowered:
        parts.append("ema/trend")
    if "funding_rate" in lowered:
        parts.append("funding-gated")
    if "rvol" in lowered or "target_vol" in lowered:
        parts.append("entry-volscale" if "target_vol" in lowered else "vol-filter")
    windows = list(dict.fromkeys(re.findall(r"rolling\(\s*(\d+)", source)))
    spans = list(dict.fromkeys(re.findall(r"span\s*=\s*(\d+)", source)))
    if windows:
        parts.append("roll=" + "/".join(windows[:5]))
    if spans:
        parts.append("ema=" + "/".join(spans[:4]))
    target = re.search(r"target_vol\s*=\s*([0-9.]+)", source)
    if target:
        parts.append("target=" + target.group(1))
    return ";".join(parts) or "unclassified"


def _rejections(registry: dict[str, Any]) -> list[str]:
    result: list[str] = []
    recent = [run for run in reversed(registry.get("runs", [])) if run.get("status") == "rejected"][:8]

    def metric(metrics: dict[str, Any], key: str) -> str:
        value = metrics.get(key)
        return f"{float(value):.2f}" if isinstance(value, (int, float)) else "-"

    for run in reversed(recent):
        diagnostics = run.get("diagnostics") if isinstance(run.get("diagnostics"), dict) else {}
        train = diagnostics.get("train") if isinstance(diagnostics.get("train"), dict) else {}
        validation = diagnostics.get("validation") if isinstance(diagnostics.get("validation"), dict) else {}
        failures = run.get("failed_gates") if isinstance(run.get("failed_gates"), list) else []
        hypothesis = " ".join(str(run.get("hypothesis", "")).split())[:180]
        structure = ""
        source_rel = run.get("candidate_code_path")
        if isinstance(source_rel, str):
            source_path = (ROOT / source_rel).resolve()
            if source_path.is_relative_to(ROOT) and source_path.is_file():
                try:
                    structure = _structural_signature(source_path.read_text(encoding="utf-8-sig"))
                except OSError:
                    structure = ""
        duplicate_structures = [
            str(attempt.get("structural_signature"))
            for attempt in run.get("duplicate_attempts", [])
            if isinstance(attempt, dict) and attempt.get("structural_signature")
        ]
        if duplicate_structures:
            structure = ";".join(filter(None, [structure, "dedup=" + "/".join(duplicate_structures[-3:])]))
        result.append(
            f"{hypothesis} | structure={structure or 'unavailable'} | "
            f"TrnShp={metric(train, 'sharpe_ratio')} | "
            f"ValShp={metric(validation, 'sharpe_ratio')} | "
            f"Trades={metric(validation, 'trade_count')} | "
            f"InMkt%={metric(validation, 'time_in_market_pct')} | "
            f"failed_gates={','.join(str(gate) for gate in failures[:6]) or 'none'}"
        )
    return result


def _training_positions_for_source(
    source_path: Path,
    code_hash: str,
    data_hash: str,
    expected_version: str,
    strategy_name: str,
) -> np.ndarray:
    cache_key = (data_hash, code_hash)
    cached = _TRAIN_SIGNAL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    positions = run_train_signal_probe(
        DATA_FILE, source_path,
        expected_version=expected_version,
        strategy_name=strategy_name,
    )
    _TRAIN_SIGNAL_CACHE[cache_key] = positions
    return positions


def _find_training_signal_duplicate(
    positions: np.ndarray,
    registry: dict[str, Any],
    data_hash: str,
) -> dict[str, Any] | None:
    transitions = np.flatnonzero(np.abs(np.diff(positions)) > 1e-9) + 1
    rejected = [
        row for row in reversed(registry.get("runs", []))
        if row.get("status") == "rejected"
        and row.get("data_hash") == data_hash
        and isinstance(row.get("candidate_code_path"), str)
    ][:10]
    for row in rejected:
        relative_path = row["candidate_code_path"]
        prior_path = (ROOT / relative_path).resolve()
        if not prior_path.is_relative_to(ROOT) or not prior_path.is_file():
            continue
        prior_hash = row.get("code_hash")
        if not isinstance(prior_hash, str):
            prior_hash = _sha256_file(prior_path)
        try:
            identity = _strategy_identity_from_source(prior_path.read_text(encoding="utf-8-sig"))
            prior_positions = _training_positions_for_source(
                prior_path,
                prior_hash,
                data_hash,
                identity["version"],
                identity["name"],
            )
        except Exception:
            # A legacy rejected source that no longer runs cannot be used as a comparator.
            continue
        if prior_positions.shape != positions.shape:
            continue
        prior_transitions = np.flatnonzero(np.abs(np.diff(prior_positions)) > 1e-9) + 1
        same_transitions = bool(np.array_equal(transitions, prior_transitions))
        magnitude_distance = float(np.sqrt(np.mean(np.square(positions - prior_positions))))
        if np.array_equal(positions, prior_positions):
            return {
                "duplicate_of": row.get("run_id"),
                "similarity": 1.0,
                "same_entry_exit_indices": same_transitions,
                "position_magnitude_rmse": 0.0,
                "structure": _structural_signature(prior_path.read_text(encoding="utf-8-sig")),
            }
        left_std, right_std = float(positions.std()), float(prior_positions.std())
        correlation = 0.0
        if left_std > 1e-12 and right_std > 1e-12:
            correlation = float(np.corrcoef(positions, prior_positions)[0, 1])
        # Correlation alone treats a pure position rescale as a duplicate (for
        # example, 0.8 * signal versus 0.7 * signal). Require close magnitudes
        # as well, so entry-locked sizing mutations can pass this gate.
        if math.isfinite(correlation) and correlation > 0.95 and magnitude_distance <= 0.02:
            return {
                "duplicate_of": row.get("run_id"),
                "similarity": round(correlation, 6),
                "same_entry_exit_indices": same_transitions,
                "position_magnitude_rmse": round(magnitude_distance, 6),
                "structure": _structural_signature(prior_path.read_text(encoding="utf-8-sig")),
            }
    return None


def _best_near_miss_candidate(
    registry: dict[str, Any], champion_diagnostics: dict[str, Any]
) -> dict[str, Any] | None:
    champion_validation = champion_diagnostics.get("validation", {})
    try:
        champion_sharpe = float(champion_validation["sharpe_ratio"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(champion_sharpe) or champion_sharpe > 0.0:
        return None

    eligible: list[tuple[float, dict[str, Any]]] = []
    for run in registry.get("runs", []):
        if not isinstance(run, dict) or run.get("status") != "rejected":
            continue
        diagnostics = run.get("diagnostics")
        if not isinstance(diagnostics, dict):
            continue
        train = diagnostics.get("train", {})
        validation = diagnostics.get("validation", {})
        if not isinstance(train, dict) or not isinstance(validation, dict):
            continue
        try:
            train_sharpe = float(train["sharpe_ratio"])
            val_sharpe = float(validation["sharpe_ratio"])
            trades = float(validation.get("trade_count", validation.get("num_trades")))
            validation_in_market = float(
                validation.get(
                    "time_in_market_pct",
                    validation.get(
                        "pct_time_in_market",
                        (run.get("val_diagnostics") or {}).get("pct_time_in_market", 100.0),
                    ),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(train_sharpe)
            and math.isfinite(val_sharpe)
            and math.isfinite(validation_in_market)
            and train_sharpe > 0.0
            and val_sharpe > 0.0
            and trades >= 10
            and 15.0 <= validation_in_market <= 80.0
        ):
            continue

        source: str | None = None
        raw_path = run.get("candidate_code_path")
        if isinstance(raw_path, str):
            try:
                code_path = (ROOT / raw_path).resolve(strict=True)
                code_path.relative_to(REJECTED_CANDIDATE_DIR.resolve())
                candidate_source = code_path.read_text(encoding="utf-8")
                candidate_hash = "sha256:" + hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
                if candidate_hash == run.get("code_hash"):
                    source = candidate_source
            except (OSError, RuntimeError, ValueError):
                source = None

        # Never ask the model to refine a near-miss whose source is missing or
        # whose content no longer matches its registered code hash.
        if source is None:
            continue

        stress = run.get("stress_validation")
        stress_sharpe = stress.get("sharpe_ratio") if isinstance(stress, dict) else None
        near_miss = {
            "run_id": run.get("run_id"),
            "strategy_name": run.get("strategy_name"),
            "hypothesis": run.get("hypothesis"),
            "metrics": {
                "train_sharpe": train_sharpe,
                "validation_sharpe": val_sharpe,
                "validation_trade_count": int(trades),
                "validation_max_drawdown_pct": validation.get("max_drawdown_pct"),
                "validation_2x_cost_sharpe": stress_sharpe,
                "train_time_in_market_pct": train.get("time_in_market_pct"),
                "train_top5_trade_concentration_pct": train.get("top5_trade_concentration_pct"),
                "long_net_pnl_pct": validation.get("long_net_pnl_pct"),
                "short_net_pnl_pct": validation.get("short_net_pnl_pct"),
                "time_in_market_pct": validation.get("time_in_market_pct"),
            },
            "failed_gates": run.get("failed_gates", []),
            "code": source,
            "code_available": True,
        }
        eligible.append((val_sharpe, near_miss))

    return max(eligible, key=lambda item: item[0])[1] if eligible else None


def _diagnostics(report: dict[str, Any]) -> dict[str, Any]:
    allowed = _METRIC_KEYS
    cleaned: dict[str, Any] = {"leverage": report.get("leverage", DEFAULT_LEVERAGE)}
    for split, metrics in report.get("splits", {}).items():
        if split in {"train", "validation"} and isinstance(metrics, dict):
            cleaned[split] = {k: v for k, v in metrics.items() if k in allowed}
    cleaned["walk_forward_validation"] = [
        {
            "fold": f.get("fold"),
            "validation": {k: v for k, v in f.get("validation", {}).items() if k in allowed},
            "validation_period": f.get("validation_period", {}),
        }
        for f in report.get("walk_forward", []) if isinstance(f, dict)
    ]
    timing = report.get("timing_sec")
    if isinstance(timing, dict):
        cleaned["timing_sec"] = {
            key: timing[key]
            for key in (
                "full_run_sec",
                "causality_check_sec",
                "prefix_bars",
                "kernel_cutoff_check_sec",
            )
            if key in timing
        }
    return cleaned


def _prompts(
    version: str,
    champion_code: str,
    champion_diagnostics: dict[str, Any],
    rejected: list[dict[str, Any]],
    near_miss: dict[str, Any] | None = None,
    mutation_family: dict[str, str] | None = None,
    duplicate_attempts: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    # Fixed content stays first for provider prompt caching; all run-specific data is below.
    champion_validation = champion_diagnostics.get("validation", {})
    champion_val_sharpe = champion_validation.get("sharpe_ratio")
    fresh_seed = (
        isinstance(champion_val_sharpe, (int, float))
        and math.isfinite(float(champion_val_sharpe))
        and float(champion_val_sharpe) <= 0.0
    )
    user_payload: dict[str, Any] = {
        "candidate_version": version,
        "seed_mode": "fresh_seed" if fresh_seed else "champion_refinement",
        "train_validation_walk_forward_diagnostics": champion_diagnostics,
        "last_5_rejected_run_summaries": rejected,
        "anti_repeat_instruction": (
            "Do NOT repeat the logic or thresholds of recent rejected runs, "
            "especially 1-trade / 99.9% buy-and-hold failures."
        ),
    }
    if mutation_family is not None:
        user_payload["mutation_family"] = mutation_family
        user_payload["mutation_scope"] = (
            "Make exactly one change axis from the selected family; preserve all other champion code and parameters."
        )
    if duplicate_attempts:
        user_payload["rejected_duplicate_attempts"] = duplicate_attempts[-MAX_SIGNAL_DEDUP_REPROMPTS:]
    if fresh_seed:
        user_payload["fresh_seed_instruction"] = (
            "Champion Validation Sharpe is nonpositive. Generate a clean strategy from scratch; "
            "do not use or mutate v000 source code. Preserve the hard contract and promotion gates."
        )
        user_payload["baseline_probe_reference"] = [
            {"family": "ema_24_72", "train_sharpe": 0.63, "validation_sharpe": 0.65, "stress_sharpe": 0.08},
            {"family": "donchian_72_24", "train_sharpe": 1.14, "validation_sharpe": 1.46, "stress_sharpe": 0.92},
        ]
    else:
        user_payload["champion_code"] = champion_code
    if near_miss is not None:
        metrics = near_miss.get("metrics", {})
        concentration = metrics.get("train_top5_trade_concentration_pct")
        validation_market = metrics.get("time_in_market_pct")
        if (
            isinstance(concentration, (int, float)) and concentration >= 95.0
            and isinstance(validation_market, (int, float)) and validation_market >= 99.0
        ):
            near_miss["refinement_warning"] = (
                "Warning: this near-miss stayed 99.9% in-market and relied on 5 trades for 98% of Train gains. "
                "You MUST add an active exit-to-flat (0.0) rule that cuts exposure during Train chop/drawdowns."
            )
        user_payload["best_near_miss_candidate_to_refine"] = near_miss
    prompt = FRESH_SEED_SYSTEM_PROMPT if fresh_seed else SYSTEM_PROMPT
    return prompt, json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))


def parse_llm_candidate(raw_text: str) -> dict[str, Any]:
    """Parse JSON objects from plain/fenced output, or recover a fenced Python module."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM response was empty")
    text = raw_text.strip()
    candidates = [text]
    json_fence = re.search(r"```json\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if json_fence:
        candidates.insert(0, json_fence.group(1).strip())

    decoder = json.JSONDecoder()
    for candidate_text in candidates:
        for start, character in enumerate(candidate_text):
            if character != "{":
                continue
            try:
                data, _ = decoder.raw_decode(candidate_text, start)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("code"):
                return data

    python_block = re.search(r"```python\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if python_block:
        source = python_block.group(1).strip()
        identity = _strategy_identity_from_source(source)
        return {
            "hypothesis": "Recovered from Python code block fallback",
            "strategy_name": identity["name"],
            "code": source,
        }

    raise ValueError("LLM response was not valid JSON and no Python code block could be recovered")


def _call_and_parse(system_prompt: str, user_input: str, run_id: str) -> tuple[str, str, str, LLMResponse]:
    response = ask_llm(system_prompt, user_input, max_tokens=4096, run_id=run_id)
    try:
        parsed = parse_llm_candidate(response.content)
    except (ValueError, json.JSONDecodeError) as exc:
        mark_parse_status(response.usage_id, "json_error", "response could not be parsed or recovered")
        raise ValueError("LLM response was not valid JSON or recoverable Python") from exc
    if not isinstance(parsed, dict) or set(parsed) != {"hypothesis", "strategy_name", "code"}:
        mark_parse_status(response.usage_id, "schema_error", "expected exactly hypothesis, strategy_name, and code strings")
        raise ValueError("LLM response did not match the required JSON schema")
    hypothesis, strategy_name, source = parsed["hypothesis"], parsed["strategy_name"], parsed["code"]
    # The class literal is authoritative. Sync it before validating the JSON
    # copy so a harmless name mismatch does not waste a candidate response.
    if isinstance(source, str) and source.strip():
        try:
            class_identity = _strategy_identity_from_source(source)
        except (SyntaxError, ValueError):
            class_identity = {}
        if isinstance(class_identity.get("name"), str):
            strategy_name = class_identity["name"]
    if (
        not isinstance(hypothesis, str) or not hypothesis.strip()
        or not isinstance(strategy_name, str) or not strategy_name.strip()
        or not isinstance(source, str) or not source.strip()
    ):
        mark_parse_status(response.usage_id, "schema_error", "hypothesis, strategy_name, and code must be non-empty strings")
        raise ValueError("LLM response fields must be non-empty strings")
    mark_parse_status(response.usage_id, "ok")
    return hypothesis.strip()[:1000], strategy_name, source, response


def run_sandbox(
    parquet_path: Path,
    strategy_path: Path,
    leverage: float,
    *,
    champion_path: Path | None = None,
    expected_version: str | None = None,
    strategy_name: str | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate through a timed child and a dedicated JSON result file."""
    parquet_path = Path(parquet_path).resolve(strict=True)
    approved_dev_dirs = (
        (ROOT / "data" / "development").resolve(),
        (ROOT / "data" / "development_v2").resolve(),
    )
    if not any(parquet_path.is_relative_to(directory) for directory in approved_dev_dirs):
        raise ValueError("Sandbox evaluation accepts versioned development data only")
    strategy_path = Path(strategy_path).resolve(strict=True)
    ast_safe, ast_detail = check_ast_safety(strategy_path.read_text(encoding="utf-8-sig"))
    if not ast_safe:
        raise ValueError(f"Candidate rejected by AST guard: {ast_detail}")
    if expected_version is None or strategy_name is None:
        identity = _strategy_identity_from_source(strategy_path.read_text(encoding="utf-8-sig"))
        expected_version = expected_version or identity["version"]
        strategy_name = strategy_name or identity["name"]
    if champion_path is None:
        champion_path = _champion_path(_read_registry()["champion_version"])
    champion_path = Path(champion_path).resolve(strict=True)
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python = Path(sys.executable)
    env = {k: os.environ[k] for k in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP") if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    with tempfile.TemporaryDirectory(prefix="gold_quant_result_") as result_dir:
        result_path = Path(result_dir) / "result.json"
        command = [
            str(python), "-I", str(WORKER_FILE), str(ROOT), str(champion_path),
            str(strategy_path), expected_version, strategy_name, str(parquet_path),
            str(leverage), str(result_path),
        ]
        try:
            proc = subprocess.run(
                command, cwd=tempfile.gettempdir(), env=env, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=EVAL_TIMEOUT_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Candidate evaluation exceeded {EVAL_TIMEOUT_SEC} seconds") from exc
        if not result_path.is_file():
            detail = proc.stderr.strip()[-2000:] or proc.stdout.strip()[-1000:]
            raise RuntimeError(f"Candidate runner did not write its result file: {detail}")
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError("Candidate runner wrote invalid result JSON") from exc
        if not isinstance(result, dict):
            raise RuntimeError("Candidate runner returned an invalid result")
        if proc.returncode != 0 or result.get("ok") is False:
            detail = result.get("error") or proc.stderr.strip()[-2000:]
            raise RuntimeError(f"Candidate runner failed ({proc.returncode}): {detail}")
        return result


def run_train_signal_probe(
    parquet_path: Path,
    strategy_path: Path,
    *,
    expected_version: str,
    strategy_name: str,
) -> np.ndarray:
    """Run a strategy only on the training prefix for the pre-validation dedupe gate."""
    parquet_path = Path(parquet_path).resolve(strict=True)
    approved_dev_dirs = (
        (ROOT / "data" / "development").resolve(),
        (ROOT / "data" / "development_v2").resolve(),
    )
    if not any(parquet_path.is_relative_to(directory) for directory in approved_dev_dirs):
        raise ValueError("Train-only signal probe accepts versioned development data only")
    strategy_path = Path(strategy_path).resolve(strict=True)
    ast_safe, detail = check_ast_safety(strategy_path.read_text(encoding="utf-8-sig"))
    if not ast_safe:
        raise ValueError(f"Candidate rejected by AST guard: {detail}")
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        python = Path(sys.executable)
    env = {
        key: os.environ[key]
        for key in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
        if key in os.environ
    }
    env["PYTHONIOENCODING"] = "utf-8"
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    with tempfile.TemporaryDirectory(prefix="gold_quant_dedupe_") as result_dir:
        result_path = Path(result_dir) / "train_signals.json"
        command = [
            str(python), "-I", str(WORKER_FILE), "--train-signals", str(ROOT),
            str(strategy_path), expected_version, strategy_name, str(parquet_path), str(result_path),
        ]
        try:
            proc = subprocess.run(
                command, cwd=tempfile.gettempdir(), env=env, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=EVAL_TIMEOUT_SEC,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Train-only signal comparison timed out") from exc
        if not result_path.is_file():
            raise RuntimeError("Train-only signal worker did not write its result")
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if proc.returncode != 0 or payload.get("ok") is False:
            raise RuntimeError(f"Train-only signal worker failed: {payload.get('error', 'unknown error')}")
        values = np.asarray(payload.get("train_positions"), dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise RuntimeError("Train-only signal worker returned invalid positions")
        return values


def _strategy_identity_from_source(source: str) -> dict[str, str]:
    """Read literal class metadata without importing or executing candidate code."""
    tree = ast.parse(source)
    strategies = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if any(
            (isinstance(base, ast.Name) and base.id == "BaseStrategy")
            or (isinstance(base, ast.Attribute) and base.attr == "BaseStrategy")
            for base in node.bases
        ):
            strategies.append(node)
    if len(strategies) != 1:
        raise ValueError("Expected exactly one BaseStrategy subclass in candidate source")
    values: dict[str, str] = {}
    for statement in strategies[0].body:
        targets = []
        if isinstance(statement, ast.Assign):
            targets = [target.id for target in statement.targets if isinstance(target, ast.Name)]
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            targets = [statement.target.id]
        else:
            continue
        for field in ("name", "version"):
            if field in targets:
                try:
                    value = ast.literal_eval(statement.value)
                except (ValueError, TypeError):
                    continue
                if isinstance(value, str):
                    values[field] = value
    if not values.get("name") or not values.get("version"):
        raise ValueError("Candidate must declare literal string name and version class attributes")
    return values


def _gate_lists(decision: dict[str, Any]) -> tuple[list[str], list[str]]:
    checks = decision.get("checks", {})
    passed = [name for name, item in checks.items() if isinstance(item, dict) and item.get("passed") is True]
    failed = [name for name, item in checks.items() if isinstance(item, dict) and item.get("passed") is False]
    return passed, failed


def _apply_positive_validation_sharpe_floor(
    decision: dict[str, Any], current_champion_sharpe: float | None = None
) -> None:
    """Require positive Validation Sharpe before a candidate can replace Champion."""
    candidate_report = decision.get("candidate")
    champion_report = decision.get("champion")
    candidate_splits = candidate_report.get("splits", {}) if isinstance(candidate_report, dict) else {}
    candidate_validation = candidate_splits.get("validation", {}) if isinstance(candidate_splits, dict) else {}
    champion_validation = champion_report.get("validation", {}) if isinstance(champion_report, dict) else {}
    try:
        candidate_sharpe = float(candidate_validation["sharpe_ratio"])
        champion_sharpe = float(champion_validation["sharpe_ratio"])
    except (KeyError, TypeError, ValueError):
        candidate_sharpe = champion_sharpe = float("nan")

    values_valid = math.isfinite(candidate_sharpe) and math.isfinite(champion_sharpe)
    comparison_values = [champion_sharpe]
    if current_champion_sharpe is not None and math.isfinite(current_champion_sharpe):
        comparison_values.append(float(current_champion_sharpe))
    min_required = max([0.0, *comparison_values]) if values_valid else 0.0
    passed = values_valid and candidate_sharpe > min_required

    checks = decision.setdefault("checks", {})
    checks["positive_validation_sharpe_floor"] = {
        "passed": bool(passed),
        "candidate_sharpe": candidate_sharpe if math.isfinite(candidate_sharpe) else None,
        "champion_sharpe": champion_sharpe if math.isfinite(champion_sharpe) else None,
        "min_required_val_sharpe": min_required,
    }
    if not passed:
        decision["promoted"] = False
        reasons = decision.setdefault("rejection_reasons", [])
        if "positive_validation_sharpe_floor" not in reasons:
            reasons.append("positive_validation_sharpe_floor")


def main(
    leverage: float = DEFAULT_LEVERAGE,
    mutation_family: dict[str, str] | None = None,
    seed_version: str | None = None,
) -> int:
    if not 0 < leverage <= 2.0:
        raise ValueError("leverage must be greater than 0 and no more than 2")
    lock = _exclusive_lock()
    try:
        _recover_transaction()
        # Credentials are checked before any provider can be contacted.
        validate_credentials()
        registry = _read_registry()
        current_champion_version = registry["champion_version"]
        current_champion_diagnostics = _report_for(registry, current_champion_version)
        current_champion_sharpe = float(current_champion_diagnostics["validation"]["sharpe_ratio"])
        champion_version = seed_version or current_champion_version
        champion_path = _champion_path(champion_version)
        df, data_hash, latest_timestamp = _development_cache()
        print(f"[data] development cache {data_hash}; last candle {latest_timestamp} (sealed holdout excluded)")
        champion_diagnostics = _report_for(registry, champion_version)
        rejected = _rejections(registry)
        near_miss = _best_near_miss_candidate(registry, champion_diagnostics)
        mutation_family = mutation_family or MUTATION_FAMILIES[0]
        mutation_family = {**mutation_family, "seed_version": champion_version}
        versions = [int(p.stem[1:]) for p in STRATEGIES_DIR.glob("v[0-9][0-9][0-9].py")]
        version = f"v{max(versions + [0]) + 1:03d}"
        run_id, timestamp_utc = _utc_run_id()
        champion_code = champion_path.read_text(encoding="utf-8-sig")
        duplicate_attempts: list[dict[str, Any]] = []
        source = hypothesis = strategy_name = ""
        code_hash = ""

        for attempt_index in range(MAX_SIGNAL_DEDUP_REPROMPTS + 1):
            system_prompt, user_input = _prompts(
                version,
                champion_code,
                champion_diagnostics,
                rejected,
                near_miss,
                mutation_family,
                duplicate_attempts,
            )
            try:
                hypothesis, strategy_name, source, response = _call_and_parse(
                    system_prompt, user_input, run_id
                )
            except Exception as exc:
                entry = {
                    "run_id": run_id, "timestamp_utc": timestamp_utc, "status": "rejected",
                    "version": None, "parent_version": champion_version, "code_path": None,
                    "code_hash": None, "hypothesis": "LLM request or response parsing failed",
                    "diagnostics": None, "passed_gates": [], "failed_gates": ["llm_response"],
                    "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "data_hash": data_hash, "data_latest_timestamp": latest_timestamp,
                    "data_scope": "development_only", "mutation_family": mutation_family["name"],
                    "mutation_seed_version": champion_version,
                    "duplicate_attempts": duplicate_attempts,
                }
                registry["runs"].append(entry)
                _commit(registry, run_id)
                print(f"Rejected iteration {run_id}: {entry['reason']}")
                return 1

            code_hash = "sha256:" + hashlib.sha256(source.encode("utf-8")).hexdigest()
            ast_safe, ast_detail = check_ast_safety(source)
            if not ast_safe:
                entry = {
                    "run_id": run_id, "timestamp_utc": timestamp_utc, "status": "rejected",
                    "version": None, "parent_version": champion_version, "code_path": None,
                    "code_hash": code_hash, "hypothesis": hypothesis, "strategy_name": strategy_name,
                    "diagnostics": None, "passed_gates": [], "failed_gates": ["ast_safe"],
                    "reason": ast_detail[:500], "data_hash": data_hash,
                    "data_latest_timestamp": latest_timestamp, "data_scope": "development_only",
                    "mutation_family": mutation_family["name"],
                    "mutation_seed_version": champion_version,
                    "duplicate_attempts": duplicate_attempts,
                }
                registry["runs"].append(entry)
                _commit(registry, run_id)
                print(f"Rejected {run_id}: AST safety gate failed")
                return 1

            class_name_attr = extract_class_strategy_name(source)
            if class_name_attr:
                strategy_name = class_name_attr

            duplicate: dict[str, Any] | None = None
            prior_same_hash = next(
                (row for row in registry["runs"] if row.get("code_hash") == code_hash), None
            )
            if prior_same_hash is not None:
                duplicate = {
                    "duplicate_of": prior_same_hash.get("run_id"),
                    "similarity": 1.0,
                    "same_entry_exit_indices": True,
                    "structure": "identical_code_hash",
                }
            else:
                try:
                    with tempfile.TemporaryDirectory(prefix="gold_quant_train_probe_") as temp_dir:
                        candidate_path = Path(temp_dir) / f"{version}.py"
                        candidate_path.write_text(source, encoding="utf-8")
                        candidate_positions = run_train_signal_probe(
                            DATA_FILE,
                            candidate_path,
                            expected_version=version,
                            strategy_name=strategy_name,
                        )
                    duplicate = _find_training_signal_duplicate(
                        candidate_positions, registry, data_hash
                    )
                except Exception as exc:
                    entry = {
                        "run_id": run_id, "timestamp_utc": timestamp_utc, "status": "rejected",
                        "version": None, "parent_version": champion_version, "code_path": None,
                        "code_hash": code_hash, "hypothesis": hypothesis,
                        "strategy_name": strategy_name, "diagnostics": None,
                        "passed_gates": ["ast_safe"], "failed_gates": ["train_signal_probe"],
                        "reason": f"{type(exc).__name__}: {str(exc)[:400]}",
                        "data_hash": data_hash, "data_latest_timestamp": latest_timestamp,
                        "data_scope": "development_only", "mutation_family": mutation_family["name"],
                        "mutation_seed_version": champion_version,
                        "duplicate_attempts": duplicate_attempts,
                    }
                    registry["runs"].append(entry)
                    _commit(registry, run_id, rejected_source=source, rejected_code_hash=code_hash)
                    print(f"Rejected {run_id}: train-only signal probe failed")
                    return 1

            if duplicate is None:
                break
            duplicate_attempts.append({
                "hypothesis": " ".join(hypothesis.split())[:160],
                "strategy_name": strategy_name,
                "code_hash": code_hash,
                "structural_signature": _structural_signature(source),
                **duplicate,
            })
            if attempt_index < MAX_SIGNAL_DEDUP_REPROMPTS:
                print(f"[dedupe] {mutation_family['name']}: duplicate training signal; re-prompting")
                continue

            entry = {
                "run_id": run_id, "timestamp_utc": timestamp_utc, "status": "rejected",
                "version": None, "parent_version": champion_version, "code_path": None,
                "candidate_code_path": (
                    REJECTED_CANDIDATE_DIR / f"{code_hash.removeprefix('sha256:')}.py"
                ).relative_to(ROOT).as_posix(),
                "code_hash": code_hash, "hypothesis": hypothesis, "strategy_name": strategy_name,
                "diagnostics": None, "passed_gates": ["ast_safe", "train_only_signal_probe"],
                "failed_gates": ["duplicate_train_signal"],
                "reason": "Training position series matched a recent rejection; no validation was run",
                "data_hash": data_hash, "data_latest_timestamp": latest_timestamp,
                "data_scope": "development_only", "mutation_family": mutation_family["name"],
                "mutation_seed_version": champion_version,
                "structural_signature": _structural_signature(source),
                "duplicate_attempts": duplicate_attempts,
            }
            registry["runs"].append(entry)
            _commit(registry, run_id, rejected_source=source, rejected_code_hash=code_hash)
            print(f"Rejected {run_id}: duplicate training signal; validation not run")
            return 1

        entry_base = {
            "run_id": run_id, "timestamp_utc": timestamp_utc, "parent_version": champion_version,
            "hypothesis": hypothesis, "strategy_name": strategy_name,
            "code_hash": code_hash, "data_hash": data_hash,
            "data_latest_timestamp": latest_timestamp, "data_scope": "development_only",
            "mutation_family": mutation_family["name"],
            "mutation_seed_version": champion_version,
            "structural_signature": _structural_signature(source),
            "duplicate_attempts": duplicate_attempts,
        }

        with tempfile.TemporaryDirectory(prefix="gold_quant_candidate_") as temp_dir:
            candidate_path = Path(temp_dir) / f"{version}.py"
            candidate_path.write_text(source, encoding="utf-8")
            try:
                decision = run_sandbox(
                    DATA_FILE,
                    candidate_path,
                    leverage,
                    champion_path=champion_path,
                    expected_version=version,
                    strategy_name=strategy_name,
                )
            except (RuntimeError, TimeoutError) as exc:
                entry = {**entry_base, "status": "rejected", "version": None, "code_path": None,
                         "diagnostics": None, "passed_gates": ["ast_safe"], "failed_gates": ["backtest_execution"],
                         "reason": f"{type(exc).__name__}: {str(exc)[:500]}"}
                registry["runs"].append(entry)
                _commit(registry, run_id)
                print(f"Rejected {run_id}: candidate evaluation failed")
                return 1

        _apply_positive_validation_sharpe_floor(decision, current_champion_sharpe)

        passed, failed = _gate_lists(decision)
        passed = ["ast_safe", *passed]
        candidate_report = decision.get("candidate")
        diagnostics = _diagnostics(candidate_report) if isinstance(candidate_report, dict) else None
        if not decision.get("promoted", False):
            rejected_code_path = (
                REJECTED_CANDIDATE_DIR / f"{code_hash.removeprefix('sha256:')}.py"
            ).relative_to(ROOT).as_posix()
            entry = {**entry_base, "status": "rejected", "version": None, "code_path": None,
                     "candidate_code_path": rejected_code_path,
                     "diagnostics": diagnostics, "passed_gates": passed,
                     "failed_gates": failed or ["promotion_gates"],
                     "stress_validation": decision.get("stress_validation"),
                     "reason": "; ".join(map(str, decision.get("rejection_reasons", [])))[:500]}
            registry["runs"].append(entry)
            _commit(
                registry,
                run_id,
                rejected_source=source,
                rejected_code_hash=code_hash,
            )
            print(f"Rejected {run_id}: {entry['reason'] or ', '.join(entry['failed_gates'])}")
            return 1

        entry = {**entry_base, "status": "promoted", "version": version,
                 "code_path": f"strategies/{version}.py", "diagnostics": diagnostics,
                 "passed_gates": passed, "failed_gates": [],
                 "stress_validation": decision.get("stress_validation")}
        registry["runs"].append(entry)
        registry["champion_version"] = version
        registry["oos_sealed"] = True
        _commit(registry, run_id, source, version)
        print(f"Promoted {version}; archive committed for run {run_id}")
        return 0
    finally:
        _release_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
