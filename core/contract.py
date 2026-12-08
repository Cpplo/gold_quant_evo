from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class BaseStrategy(ABC):
    """Strict interface that every AI-rewritten strategy must implement."""

    name: str = "unnamed_strategy"
    version: str = "v000"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Input: DataFrame indexed by UTC timestamp with columns:
               ['open', 'high', 'low', 'close', 'volume', 'funding_rate']
        Output: pd.Series aligned to df.index with values in [-1.0, 1.0].
                +1.0 = full long, -1.0 = full short, 0.0 = flat.
                Fractional values (e.g., 0.5) scale position size.
        """
        raise NotImplementedError


def verify_strategy_contract(strategy: BaseStrategy, df: pd.DataFrame) -> None:
    """Validates output format and detects lookahead bias."""
    if len(df) < 300:
        raise ValueError("Need at least 300 bars to run contract verification.")

    full_sig = strategy.generate_signals(df.copy())

    if not isinstance(full_sig, pd.Series) or not full_sig.index.equals(df.index):
        raise TypeError("generate_signals() must return a pd.Series aligned to df.index.")

    if full_sig.isna().any():
        raise ValueError("Signals contain NaN values. Fill warmup bars with 0.0.")

    if ((full_sig < -1.0) | (full_sig > 1.0)).any():
        raise ValueError("Signals must stay strictly within [-1.0, 1.0].")

    # Lookahead bias test: truncate future data and compare historical signals
    cutoff = len(df) - 50
    trunc_sig = strategy.generate_signals(df.iloc[:cutoff].copy())

    # Compare the last 20 bars before cutoff
    diff = (full_sig.iloc[cutoff - 20 : cutoff] - trunc_sig.iloc[cutoff - 20 : cutoff]).abs()
    if float(diff.max()) > 1e-9:
        raise RuntimeError(
            f"LOOKAHEAD BIAS DETECTED in {strategy.version}: "
            "Signals changed when future candles were removed."
        )
