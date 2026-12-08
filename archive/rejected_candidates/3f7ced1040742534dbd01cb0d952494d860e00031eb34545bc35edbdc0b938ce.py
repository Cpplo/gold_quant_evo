import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class ema_donchian_spike_long(BaseStrategy):
    name = "ema_donchian_spike_long"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Expected columns: 'close', optionally 'funding_rate'
        close = df['close']
        # EMA windows (causal)
        ema_short = close.ewm(span=20, adjust=False).mean()
        ema_long = close.ewm(span=55, adjust=False).mean()
        # Donchian channel (causal high/low over past 48 bars)
        donchian_high = close.rolling(window=48, min_periods=1).max()
        donchian_low = close.rolling(window=48, min_periods=1).min()
        # Funding rate bias – treat missing as neutral (0)
        funding = df.get('funding_rate', pd.Series(0, index=df.index))
        funding_positive = funding > 0

        # Entry condition: bullish EMA cross, price above recent high, positive funding
        entry = (ema_short > ema_long) & (close > donchian_high) & funding_positive
        # Exit condition: price drops below short EMA or below recent low
        exit = (close < ema_short) | (close < donchian_low)

        # Build position series that updates one bar after signal
        position = pd.Series(0.0, index=df.index)
        for i in range(1, len(df)):
            if exit.iloc[i-1]:
                position.iloc[i] = 0.0
            elif entry.iloc[i-1]:
                position.iloc[i] = 1.0
            else:
                position.iloc[i] = position.iloc[i-1]
        # Ensure no NaNs
        position.fillna(0.0, inplace=True)
        # Clip to [-1,1] (long‑only already within range)
        return position.clip(-1.0, 1.0)
