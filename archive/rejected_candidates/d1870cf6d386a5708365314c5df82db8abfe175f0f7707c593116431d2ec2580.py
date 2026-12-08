import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_atr_hysteresis_v3(BaseStrategy):
    name = "ema_funding_atr_hysteresis_v3"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Parameters (causal, fixed values)
        # ------------------------------------------------------------------
        fast_span = 24          # 24‑hour EMA (short trend)
        slow_span = 96          # 96‑hour EMA (entry filter)
        macro_span = 384        # 384‑hour EMA (macro trend)
        atr_period = 24         # ATR look‑back for volatility scaling
        hysteresis_bars = 3     # minimum bars to hold a position before flip
        min_signal = 0.2        # below this magnitude we flatten to 0
        warmup = max(macro_span, atr_period) + hysteresis_bars

        # ------------------------------------------------------------------
        # Core indicators (all causal)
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
        # Avoid division by zero
        atr = atr.replace(0, np.nan)

        # ------------------------------------------------------------------
        # Raw directional signal
        # ------------------------------------------------------------------
        # Long when fast EMA > slow EMA AND macro EMA also bullish
        # Short when fast EMA < slow EMA AND macro EMA bearish
        long_cond = (ema_fast > ema_slow) & (ema_fast > ema_macro) & (funding > 0)
        short_cond = (ema_fast < ema_slow) & (ema_fast < ema_macro) & (funding < 0)
        raw_signal = pd.Series(0.0, index=df.index)
        raw_signal[long_cond] = 1.0
        raw_signal[short_cond] = -1.0

        # ------------------------------------------------------------------
        # Volatility‑scaled position sizing
        # ------------------------------------------------------------------
        # Scale magnitude by inverse of recent ATR (more volatile => smaller size)
        # Normalize by median ATR of the warm‑up period to keep values ~[0,1]
        median_atr = atr.iloc[:warmup].median()
        size_factor = median_atr / atr
        size_factor = size_factor.clip(upper=1.0)  # cap at 1
        scaled_signal = raw_signal * size_factor

        # ------------------------------------------------------------------
        # Hysteresis: keep previous non‑zero position for a few bars
        # ------------------------------------------------------------------
        final_signal = scaled_signal.copy()
        for i in range(warmup, len(df)):
            if abs(final_signal.iloc[i]) < min_signal:
                # potential flip, check hysteresis buffer
                recent = final_signal.iloc[max(i - hysteresis_bars, 0):i]
                if recent.abs().max() >= min_signal:
                    # keep previous strong signal
                    final_signal.iloc[i] = recent.iloc[-1]
        # ------------------------------------------------------------------
        # Clean up: enforce bounds, warm‑up, and flatten tiny values
        # ------------------------------------------------------------------
        final_signal = final_signal.clip(-1.0, 1.0)
        final_signal.iloc[:warmup] = 0.0
        final_signal = final_signal.where(final_signal.abs() >= min_signal, 0.0)
        return final_signal.fillna(0.0)
