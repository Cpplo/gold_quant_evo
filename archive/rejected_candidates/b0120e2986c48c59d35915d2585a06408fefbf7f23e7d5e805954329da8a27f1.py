import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_atr_hysteresis_long_v1(BaseStrategy):
    name = "ema_funding_atr_hysteresis_long_v1"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Fixed causal parameters
        # ------------------------------------------------------------------
        fast_span = 24          # short EMA (24h)
        slow_span = 96          # medium EMA (96h)
        macro_span = 384        # macro EMA (384h)
        atr_period = 24         # ATR look‑back (24h)
        hysteresis_bars = 3     # hold position for at least 3 bars before flip
        deadband = 0.2          # flatten small signals
        warmup = max(macro_span, atr_period) + hysteresis_bars

        # ------------------------------------------------------------------
        # Indicator calculations (causal)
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
        # Raw long signal (shorts disabled until validation Sharpe >0.5)
        # ------------------------------------------------------------------
        long_cond = (ema_fast > ema_slow) & (ema_fast > ema_macro) & (funding > 0)
        raw_signal = pd.Series(0.0, index=df.index)
        raw_signal[long_cond] = 1.0

        # ------------------------------------------------------------------
        # ATR‑scaled sizing (inverse volatility)
        # ------------------------------------------------------------------
        median_atr = atr.iloc[:warmup].median()
        size_factor = median_atr / atr
        size_factor = size_factor.clip(upper=1.0).fillna(0.0)
        scaled_signal = raw_signal * size_factor

        # ------------------------------------------------------------------
        # Discretize to 0.0, 0.5, 1.0 levels
        # ------------------------------------------------------------------
        discretized = scaled_signal.copy()
        discretized[discretized >= 0.75] = 1.0
        discretized[(discretized > deadband) & (discretized < 0.75)] = 0.5
        discretized[discretized <= deadband] = 0.0

        # ------------------------------------------------------------------
        # Hysteresis: keep previous non‑zero level for hysteresis_bars bars
        # ------------------------------------------------------------------
        final_signal = discretized.copy()
        for i in range(warmup, len(df)):
            if final_signal.iloc[i] == 0.0:
                # look back to see if a strong level existed within hysteresis window
                recent = final_signal.iloc[max(i - hysteresis_bars, 0):i]
                if recent.max() > 0.0:
                    final_signal.iloc[i] = recent.iloc[-1]
        # ------------------------------------------------------------------
        # Warm‑up handling and final bounds
        # ------------------------------------------------------------------
        final_signal.iloc[:warmup] = 0.0
        final_signal = final_signal.clip(0.0, 1.0)
        return final_signal.fillna(0.0)
