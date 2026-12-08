import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_atr_hysteresis_longonly_v1(BaseStrategy):
    name = "ema_funding_atr_hysteresis_longonly_v1"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Fixed causal parameters (all integers, no optimisation)
        # ------------------------------------------------------------------
        fast_span = 24          # short EMA (≈24 h)
        slow_span = 96          # medium EMA (≈96 h)
        macro_span = 384        # macro EMA (≈384 h)
        atr_period = 24         # ATR look‑back (≈24 h)
        hysteresis_bars = 3     # hold previous signal for 3 bars
        warmup = max(macro_span, atr_period) + hysteresis_bars
        # Discrete position levels
        pos_levels = np.array([0.0, 0.5, 1.0])

        # ------------------------------------------------------------------
        # Indicator calculations – strictly causal
        # ------------------------------------------------------------------
        close = df['close']
        high = df['high']
        low = df['low']
        funding = df['funding_rate']

        ema_fast = close.ewm(span=fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=slow_span, adjust=False).mean()
        ema_macro = close.ewm(span=macro_span, adjust=False).mean()

        # True range & ATR (causal)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
        atr = atr.replace(0, np.nan)

        # ------------------------------------------------------------------
        # Raw long‑only directional signal
        # ------------------------------------------------------------------
        long_cond = (ema_fast > ema_slow) & (ema_fast > ema_macro) & (funding > 0)
        raw_signal = pd.Series(0.0, index=df.index)
        raw_signal[long_cond] = 1.0

        # ------------------------------------------------------------------
        # Volatility‑scaled sizing to discrete levels
        # ------------------------------------------------------------------
        # Use median ATR of warm‑up as reference; higher ATR → lower size
        median_atr = atr.iloc[:warmup].median()
        size_factor = median_atr / atr
        size_factor = size_factor.clip(upper=1.0).fillna(0.0)
        # Map continuous size_factor to discrete levels
        def discretise(x):
            if x >= 0.66:
                return 1.0
            elif x >= 0.33:
                return 0.5
            else:
                return 0.0
        discrete_signal = raw_signal * size_factor.apply(discretise)

        # ------------------------------------------------------------------
        # Exit‑to‑flat rule
        # ------------------------------------------------------------------
        # Flatten when macro EMA turns bearish or funding <= 0
        exit_cond = (ema_fast <= ema_macro) | (funding <= 0)
        discrete_signal[exit_cond] = 0.0

        # ------------------------------------------------------------------
        # Hysteresis – keep previous non‑zero position for a few bars
        # ------------------------------------------------------------------
        final_signal = discrete_signal.copy()
        for i in range(warmup, len(df)):
            if final_signal.iloc[i] == 0.0:
                recent = final_signal.iloc[max(i - hysteresis_bars, 0):i]
                if recent.abs().max() > 0.0:
                    # retain the most recent non‑zero position
                    final_signal.iloc[i] = recent.iloc[-1]
        # ------------------------------------------------------------------
        # Final clean‑up: enforce bounds, warm‑up, and ensure no NaNs
        # ------------------------------------------------------------------
        final_signal = final_signal.clip(0.0, 1.0)
        final_signal.iloc[:warmup] = 0.0
        return final_signal.fillna(0.0)
