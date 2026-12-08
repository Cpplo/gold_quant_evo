"""Local, no-API LightGBM timing benchmark through the production sandbox."""

import json
import tempfile
import time
from pathlib import Path

from run_evolver import ARCHIVE_DIR, check_ast_safety, find_cached_parquet, run_sandbox


BENCH_STRATEGY_CODE = '''
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from core.contract import BaseStrategy


class BenchWalkForwardLGBM(BaseStrategy):
    name = "bench_wf_lgbm"
    version = "test"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"].astype(float)
        ret1 = close.pct_change(1)
        ret6 = close.pct_change(6)
        ret24 = close.pct_change(24)
        vol24 = ret1.rolling(24).std()
        ema_ratio = close.ewm(span=24, adjust=False).mean() / close.ewm(span=96, adjust=False).mean() - 1.0
        fund = df["funding_rate"].astype(float).fillna(0.0) if "funding_rate" in df.columns else 0.0

        X = pd.DataFrame(
            {
                "ret1": ret1,
                "ret6": ret6,
                "ret24": ret24,
                "vol24": vol24,
                "ema_ratio": ema_ratio,
                "fund": fund,
            },
            index=df.index,
        ).replace([np.inf, -np.inf], np.nan)

        horizon = 24
        # Label at bar i compares close[i + horizon] vs close[i].
        y = (close.shift(-horizon) > close).astype(float)

        n = len(df)
        signals = np.zeros(n, dtype=float)
        warmup = 1008
        refit_every = 168
        rolling_window = 4000
        X_vals = X.to_numpy(dtype=float)
        y_vals = y.to_numpy(dtype=float)

        for t in range(warmup, n, refit_every):
            # Literal guard is checked by the AST safety gate. The range step is weekly too.
            if t % 168 == 0:
                fit_end = t - horizon
                fit_start = max(100, fit_end - rolling_window)
                if fit_end - fit_start < 300:
                    continue

                X_tr = X_vals[fit_start:fit_end]
                y_tr = y_vals[fit_start:fit_end]
                valid = ~np.isnan(X_tr).any(axis=1) & ~np.isnan(y_tr)
                X_tr, y_tr = X_tr[valid], y_tr[valid]
                if len(y_tr) < 200 or len(np.unique(y_tr)) < 2:
                    continue

                model = LGBMClassifier(
                    n_estimators=80,
                    max_depth=4,
                    num_leaves=15,
                    min_child_samples=40,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                )
                model.fit(X_tr, y_tr)

                pred_end = min(n, t + refit_every)
                X_pred = X_vals[t:pred_end]
                ok = ~np.isnan(X_pred).any(axis=1)
                if ok.any():
                    probs = model.predict_proba(X_pred[ok])[:, 1]
                    raw_sig = np.clip((probs - 0.5) * 4.0, -1.0, 1.0)
                    raw_sig[np.abs(raw_sig) < 0.2] = 0.0
                    block = np.zeros(pred_end - t, dtype=float)
                    block[ok] = raw_sig
                    signals[t:pred_end] = block

        return pd.Series(signals, index=df.index, dtype=float)
'''


def main() -> None:
    ast_ok, ast_msg = check_ast_safety(BENCH_STRATEGY_CODE)
    print(f"AST check: {ast_ok} ({ast_msg})")
    if not ast_ok:
        raise RuntimeError(f"Benchmark strategy failed AST safety: {ast_msg}")

    parquet_path = find_cached_parquet()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".py", dir=ARCHIVE_DIR, delete=False
    ) as temporary:
        temporary.write(BENCH_STRATEGY_CODE)
        strategy_path = Path(temporary.name)

    try:
        started = time.perf_counter()
        result = run_sandbox(parquet_path, strategy_path, leverage=1.0)
        elapsed = time.perf_counter() - started
    finally:
        strategy_path.unlink(missing_ok=True)

    print(f"Total sandbox wall-clock time: {elapsed:.2f}s (hard limit: 120s)")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
