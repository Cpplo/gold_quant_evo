import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_atr_hysteresis_v4(BaseStrategy):
    name = "ema_funding_atr_hysteresis_v4"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Fixed causal parameters (no optimisation)
        # ------------------------------------------------------------------
        fast_span = 24          # short EMA (≈24 h)
        slow_span = 96          # medium EMA (≈96 h)
        macro_span = 384        # macro EMA (≈384 h)
        atr_period = 24         # ATR look‑back for volatility scaling
        hysteresis_bars = 3     # keep position for at least 3 bars before flip
        exit_atr_multiplier = 2.0  # exit when ATR > 2× median ATR
        warmup = max(macro_span, atr_period) + hysteresis_bars

        # ------------------------------------------------------------------
        # Indicator construction (causal only)
        # ------------------------------------------------------------------
        close = df['close']
        high = df['high']
        low = df['low']
        funding = df['funding_rate']

        ema_fast = close.ewm(span=fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=slow_span, adjust=False).mean()
        ema_macro = close.ewm(span=macro_span, adjust=False).mean()

        # True range and ATR (causal)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
        atr = atr.replace(0, np.nan)

        # ------------------------------------------------------------------
        # Long‑only entry logic
        # ------------------------------------------------------------------
        # Conditions: fast EMA > slow EMA, fast EMA > macro EMA, funding > 0
        entry_cond = (ema_fast > ema_slow) & (ema_fast > ema_macro) & (funding > 0)
        signal = pd.Series(0.0, index=df.index)
        signal[entry_cond] = 1.0

        # ------------------------------------------------------------------
        # Volatility‑scaled sizing to discrete levels {0.0,0.5,1.0}
        # ------------------------------------------------------------------
        median_atr = atr.iloc[:warmup].median()
        size_factor = median_atr / atr
        size_factor = size_factor.clip(upper=1.0)
        # Map to discrete levels
        discrete_factor = pd.Series(0.0, index=df.index)
        discrete_factor[size_factor >= 0.66] = 1.0
        discrete_factor[(size_factor >= 0.33) & (size_factor < 0.66)] = 0.5
        # Apply to signal (still long‑only)
        signal = signal * discrete_factor

        # ------------------------------------------------------------------
        # Exit‑to‑flat rule (active exit)
        # ------------------------------------------------------------------
        # Exit when any of the following becomes true:
        #   • ATR spikes above exit_atr_multiplier * median_atr
        #   • Macro EMA turns bearish (close below ema_macro)
        #   • Funding flips non‑positive
        exit_cond = (
            (atr > exit_atr_multiplier * median_atr) |
            (close < ema_macro) |
            (funding <= 0)
        )
        signal[exit_cond] = 0.0

        # ------------------------------------------------------------------
        # Hysteresis: prevent rapid flips (keep last non‑zero for hysteresis_bars)
        # ------------------------------------------------------------------
        final_signal = signal.copy()
        for i in range(warmup, len(df)):
            if final_signal.iloc[i] == 0.0:
                recent = final_signal.iloc[max(i - hysteresis_bars, 0):i]
                if recent.abs().max() > 0.0:
                    # keep previous position during hysteresis window
                    final_signal.iloc[i] = recent.iloc[-1]
        # ------------------------------------------------------------------
        # Warm‑up handling and final safety
        # ------------------------------------------------------------------
        final_signal.iloc[:warmup] = 0.0
        final_signal = final_signal.clip(-1.0, 1.0)
        return final_signal.fillna(0.0)
