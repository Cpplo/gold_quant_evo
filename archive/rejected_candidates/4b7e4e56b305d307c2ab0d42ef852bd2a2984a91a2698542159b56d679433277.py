import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class macro_ema_funding_atr_exit_v1(BaseStrategy):
    name = "macro_ema_funding_atr_exit_v1"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Fixed causal parameters (all integers, no tuning loops)
        # ------------------------------------------------------------------
        fast_span = 24          # short EMA (trend detector)
        slow_span = 96          # entry EMA
        macro_span = 384        # macro trend EMA
        atr_period = 24         # ATR look‑back for exit
        hysteresis = 3          # bars to hold position before flip
        atr_exit_mult = 2.0     # exit when ATR > multiplier * median ATR
        warmup = macro_span + hysteresis

        # ------------------------------------------------------------------
        # Indicator calculations (causal only)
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
        # Entry logic – long only
        # ------------------------------------------------------------------
        entry_cond = (
            (ema_fast > ema_slow) &               # short‑term uptrend
            (close > ema_macro) &                 # macro bullish
            (funding > 0)                         # positive carry bias
        )
        signal = pd.Series(0.0, index=df.index)
        signal[entry_cond] = 1.0

        # ------------------------------------------------------------------
        # Exit logic – ATR breakout or macro reversal
        # ------------------------------------------------------------------
        median_atr = atr.iloc[:warmup].median()
        atr_exit_thresh = median_atr * atr_exit_mult
        exit_cond = (
            (atr > atr_exit_thresh) |            # volatility spikes
            (close < ema_macro)                  # macro turns bearish
        )
        signal[exit_cond] = 0.0

        # ------------------------------------------------------------------
        # Hysteresis – keep previous non‑zero position for a few bars
        # ------------------------------------------------------------------
        final_signal = signal.copy()
        for i in range(warmup, len(df)):
            if final_signal.iloc[i] == 0.0:
                # look back to see if we just exited; enforce minimum hold
                recent = final_signal.iloc[max(i - hysteresis, 0):i]
                if recent.eq(1.0).any():
                    # still within hysteresis window, keep long
                    final_signal.iloc[i] = 1.0
        # ------------------------------------------------------------------
        # Warm‑up handling and final clean‑up
        # ------------------------------------------------------------------
        final_signal.iloc[:warmup] = 0.0
        final_signal = final_signal.clip(0.0, 1.0)
        return final_signal.fillna(0.0)
