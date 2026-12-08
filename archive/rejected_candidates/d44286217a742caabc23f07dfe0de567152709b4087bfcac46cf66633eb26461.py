import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_funding_trend_hysteresis_v1(BaseStrategy):
    name = "ema_funding_trend_hysteresis_v1"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Parameters (causal, fixed values)
        # ------------------------------------------------------------------
        fast_span = 24          # 24‑hour EMA (fast)
        slow_span = 96          # 96‑hour EMA (slow)
        long_span = 384         # 384‑hour EMA for macro trend
        atr_window = 24         # ATR look‑back for volatility scaling
        hysteresis_bars = 3     # minimum bars a new direction must persist
        min_signal = 0.2        # dead‑zone to kill micro‑flicker
        eps = 1e-8
        # ------------------------------------------------------------------
        # Causal indicators
        # ------------------------------------------------------------------
        close = df["close"]
        high = df["high"]
        low = df["low"]
        funding = df["funding_rate"]

        ema_fast = close.ewm(span=fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=slow_span, adjust=False).mean()
        ema_long = close.ewm(span=long_span, adjust=False).mean()

        # ATR as a proxy for volatility (high‑low range)
        tr = high - low
        atr = tr.rolling(window=atr_window, min_periods=1).mean()
        # Scale position inversely to volatility, cap at 1.0
        vol_scale = 1.0 / (atr / atr.mean() + eps)
        vol_scale = np.clip(vol_scale, 0.0, 1.0)

        # Funding bias: go long only when funding > 0, short when < 0
        funding_bias = np.sign(funding)
        # If funding == 0 treat as neutral (no bias)
        funding_bias = funding_bias.replace(0, np.nan)

        # Raw directional signal from EMA crossover
        raw_dir = np.where(ema_fast > ema_slow, 1.0, -1.0)
        raw_dir = pd.Series(raw_dir, index=df.index)

        # Apply macro trend filter (only follow long‑term EMA direction)
        trend_dir = np.where(ema_long > ema_long.shift(1), 1.0, -1.0)
        trend_dir = pd.Series(trend_dir, index=df.index)

        # Combine filters
        combined = raw_dir * trend_dir * funding_bias
        combined = combined * vol_scale
        combined = combined.fillna(0.0)

        # Dead‑zone: suppress weak signals
        combined = combined.where(combined.abs() >= min_signal, 0.0)

        # ------------------------------------------------------------------
        # Hysteresis: require a new direction to appear for `hysteresis_bars`
        # consecutive bars before flipping the position.
        # ------------------------------------------------------------------
        signal = combined.copy()
        # Identify where a non‑zero signal starts
        change = signal != signal.shift(1)
        # Count consecutive bars of the same non‑zero value
        group = (change & (signal != 0)).cumsum()
        streak = signal.groupby(group).cumcount() + 1
        # Keep the new direction only after it has persisted long enough
        signal = signal.where(~((signal != 0) & (streak < hysteresis_bars)), signal.shift(1))
        # Forward‑fill flat periods (position holds) but keep 0 when no signal yet
        signal = signal.replace(0, np.nan).ffill().fillna(0.0)

        # Warm‑up: ensure no look‑ahead artefacts before the longest window
        warmup = max(slow_span, long_span, atr_window) + hysteresis_bars
        signal.iloc[:warmup] = 0.0
        # Clip to required range
        signal = signal.clip(-1.0, 1.0)
        return signal.astype(float)
