import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_trend_hysteresis_v3(BaseStrategy):
    name = "ema_funding_trend_hysteresis_v3"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Parameters (hard‑coded, <6 total as required)
        # ------------------------------------------------------------------
        fast_span = 24          # short EMA (1 day)
        slow_span = 96          # medium EMA (4 days)
        macro_span = 384        # long EMA (16 days) for macro trend
        atr_period = 24         # ATR look‑back (1 day)
        hysteresis_bars = 3     # minimum bars to hold a position after a flip
        min_signal = 0.2        # below this magnitude we flatten to 0
        warmup = max(macro_span, atr_period) + hysteresis_bars

        # ------------------------------------------------------------------
        # Basic price series
        # ------------------------------------------------------------------
        close = df["close"]
        high = df["high"]
        low = df["low"]
        funding = df["funding_rate"]

        # ------------------------------------------------------------------
        # Trend filters
        # ------------------------------------------------------------------
        ema_fast = close.ewm(span=fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=slow_span, adjust=False).mean()
        ema_macro = close.ewm(span=macro_span, adjust=False).mean()
        trend_signal = np.where((ema_fast > ema_slow) & (close > ema_macro), 1.0, -1.0)

        # ------------------------------------------------------------------
        # Funding bias (Gold/USDT typically long‑biased, but we respect funding)
        # ------------------------------------------------------------------
        funding_bias = np.where(funding > 0, 1.0, -1.0)
        trend_signal = trend_signal * funding_bias

        # ------------------------------------------------------------------
        # Volatility‑scaled position sizing using ATR
        # ------------------------------------------------------------------
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(atr_period, min_periods=atr_period).mean()
        # Scale to target volatility of 1% per day (roughly)
        vol_target = 0.01
        position_size = vol_target / (atr / close)
        position_size = position_size.clip(0.0, 1.0)  # cap at full exposure
        raw_signal = trend_signal * position_size

        # ------------------------------------------------------------------
        # Hysteresis: keep previous non‑zero position for at least N bars
        # ------------------------------------------------------------------
        signal = pd.Series(0.0, index=df.index, dtype=float)
        last_nonzero = 0.0
        hold_counter = 0
        for i in range(warmup, len(df)):
            cur = raw_signal.iloc[i]
            if abs(cur) < min_signal:
                cur = 0.0
            if cur != 0.0:
                # new directional signal
                last_nonzero = cur
                hold_counter = hysteresis_bars
            else:
                if hold_counter > 0:
                    hold_counter -= 1
                    cur = last_nonzero
                else:
                    last_nonzero = 0.0
            signal.iloc[i] = np.clip(cur, -1.0, 1.0)

        # ------------------------------------------------------------------
        # Warm‑up handling
        # ------------------------------------------------------------------
        signal.iloc[:warmup] = 0.0
        return signal.fillna(0.0)
