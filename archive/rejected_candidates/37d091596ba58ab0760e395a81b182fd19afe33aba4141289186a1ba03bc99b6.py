import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_atr_exit_hysteresis_v4(BaseStrategy):
    name = "ema_funding_atr_exit_hysteresis_v4"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ----------------------------
        # Fixed causal parameters
        # ----------------------------
        fast_span = 24          # short EMA (hours)
        slow_span = 96          # medium EMA (hours)
        macro_span = 384        # macro trend EMA (hours)
        atr_period = 24         # ATR look‑back (hours)
        hysteresis_bars = 3     # bars to hold position before flip
        warmup = max(macro_span, atr_period) + hysteresis_bars

        # ----------------------------
        # Indicator calculations (causal)
        # ----------------------------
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

        # ----------------------------
        # Entry signal (long‑only)
        # ----------------------------
        entry_cond = (
            (ema_fast > ema_slow) &
            (ema_fast > ema_macro) &
            (funding > 0)
        )
        raw_signal = pd.Series(0.0, index=df.index)
        raw_signal[entry_cond] = 1.0

        # ----------------------------
        # ATR‑scaled sizing (discrete 0/1)
        # ----------------------------
        # Use median ATR of warm‑up period to decide if market is too volatile
        median_atr = atr.iloc[:warmup].median()
        size_ok = atr <= median_atr  # less volatile => allow entry
        scaled_signal = raw_signal.where(size_ok, 0.0)

        # ----------------------------
        # Exit rule: price below macro EMA minus ATR
        # ----------------------------
        exit_cond = close < (ema_macro - atr)
        scaled_signal[exit_cond] = 0.0

        # ----------------------------
        # Hysteresis: keep previous non‑zero position for a few bars
        # ----------------------------
        final_signal = scaled_signal.copy()
        for i in range(warmup, len(df)):
            if final_signal.iloc[i] == 0.0:
                # check recent bars for a held position
                recent = final_signal.iloc[max(i - hysteresis_bars, 0):i]
                if recent.abs().max() == 1.0:
                    # maintain the last strong signal to avoid flip‑churn
                    final_signal.iloc[i] = recent.iloc[-1]
        # ----------------------------
        # Final clean‑up
        # ----------------------------
        final_signal = final_signal.clip(0.0, 1.0)
        final_signal.iloc[:warmup] = 0.0
        return final_signal.fillna(0.0)
