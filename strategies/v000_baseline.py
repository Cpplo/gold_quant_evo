import numpy as np
import pandas as pd

from core.contract import BaseStrategy


class BaselineStrategy(BaseStrategy):
    name = "ema_atr_trend_baseline"
    version = "v000"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        ema_fast = close.ewm(span=24, adjust=False).mean()
        ema_slow = close.ewm(span=96, adjust=False).mean()

        # Simple volatility filter: avoid trading during extreme spikes
        returns = close.pct_change()
        vol_short = returns.rolling(24).std()
        vol_long = returns.rolling(168).std()
        calm_regime = vol_short <= (vol_long * 2.0)

        raw_signal = np.where(ema_fast > ema_slow, 1.0, -1.0)
        signal = pd.Series(raw_signal, index=df.index, dtype=float)
        signal = signal.where(calm_regime, 0.0)

        # Zero out initial warmup window
        signal.iloc[:168] = 0.0
        return signal.fillna(0.0)
