import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class short_ema12_donchian48_long(BaseStrategy):
    name = "short_ema12_donchian48_long"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ensure numeric dtype
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # EMA windows (causal, exclude current bar by using shift after calculation)
        ema_short = close.ewm(span=12, adjust=False).mean().shift(1)
        ema_long = close.ewm(span=48, adjust=False).mean().shift(1)

        # Donchian channel: previous 48‑bar high and previous 12‑bar low (causal)
        high_prev = high.shift(1)
        low_prev = low.shift(1)
        donchian_upper = high_prev.rolling(window=48, min_periods=48).max()
        donchian_lower = low_prev.rolling(window=12, min_periods=12).min()

        positions = np.zeros(len(df), dtype=float)
        in_position = 0.0
        for i in range(48, len(df)):
            # entry condition: bullish EMA crossover and price above recent high channel
            if in_position == 0.0 and ema_short.iloc[i] > ema_long.iloc[i] and close.iloc[i] > donchian_upper.iloc[i]:
                in_position = 1.0
            # exit conditions: price falls below short EMA OR drops under recent low channel
            elif in_position == 1.0 and (close.iloc[i] < ema_short.iloc[i] or close.iloc[i] < donchian_lower.iloc[i]):
                in_position = 0.0
            positions[i] = in_position
        return pd.Series(positions, index=df.index, dtype=float)
