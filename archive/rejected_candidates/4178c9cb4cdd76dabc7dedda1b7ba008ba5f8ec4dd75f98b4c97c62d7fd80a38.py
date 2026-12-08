import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_vol_hysteresis_v3(BaseStrategy):
    name = "ema_funding_vol_hysteresis_v3"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Parameters (hard‑coded, <6 total as required)
        # ------------------------------------------------------------------
        fast_span = 24          # 24‑hour EMA (short term)
        slow_span = 96          # 96‑hour EMA (mid term)
        macro_span = 384        # 384‑hour EMA (macro trend)
        atr_period = 24         # ATR look‑back for volatility scaling
        hysteresis_bars = 3     # minimum consecutive confirming bars before flip
        min_signal = 0.2        # suppress micro‑flicker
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
        trend_up = ema_fast > ema_slow
        trend_down = ema_fast < ema_slow
        macro_up = close > ema_macro
        macro_down = close < ema_macro

        # ------------------------------------------------------------------
        # Funding bias (Gold/USDT typically long‑biased, but we respect rate)
        # ------------------------------------------------------------------
        funding_long = funding > 0
        funding_short = funding < 0

        # ------------------------------------------------------------------
        # Volatility scaling via ATR (causal)
        # ------------------------------------------------------------------
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(atr_period, min_periods=1).mean()
        # Normalize ATR to a 0‑1 range using a rolling max over a long window
        atr_max = atr.rolling(168, min_periods=1).max()
        vol_factor = 1.0 - (atr / atr_max).fillna(0.0)  # lower size when volatility high
        vol_factor = vol_factor.clip(0.0, 1.0)

        # ------------------------------------------------------------------
        # Raw directional signal before hysteresis
        # ------------------------------------------------------------------
        raw_signal = pd.Series(0.0, index=df.index)
        raw_signal[trend_up & macro_up & funding_long] = 1.0
        raw_signal[trend_down & macro_down & funding_short] = -1.0

        # ------------------------------------------------------------------
        # Apply 3‑bar hysteresis: a change is only allowed after 3 consecutive
        # bars of the new direction.
        # ------------------------------------------------------------------
        direction = raw_signal.replace(0.0, np.nan).ffill()
        # Identify points where direction would change
        change = direction != direction.shift(1)
        # Count consecutive bars of the new direction
        consec = change.cumsum()
        run_lengths = direction.groupby(consec).transform('size')
        hysteresis_ok = run_lengths >= hysteresis_bars
        hysteresis_signal = direction.where(hysteresis_ok, direction.shift(1)).fillna(0.0)

        # ------------------------------------------------------------------
        # Apply volatility scaling and suppress tiny signals
        # ------------------------------------------------------------------
        scaled_signal = hysteresis_signal * vol_factor
        scaled_signal = scaled_signal.where(scaled_signal.abs() >= min_signal, 0.0)

        # ------------------------------------------------------------------
        # Warm‑up handling
        # ------------------------------------------------------------------
        scaled_signal.iloc[:warmup] = 0.0
        # Ensure finite values and correct range
        final_signal = scaled_signal.clip(-1.0, 1.0).fillna(0.0)
        return final_signal
