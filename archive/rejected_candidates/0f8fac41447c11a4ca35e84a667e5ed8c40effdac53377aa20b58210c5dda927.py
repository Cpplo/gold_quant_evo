import numpy as np, pandas as pd
from core.contract import BaseStrategy
class donchian_120_36_ema_trend_vol12_cap70(BaseStrategy):
    name = "donchian_120_36_ema_trend_vol12_cap70"
    version = "v002"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        # EMA12 (12‑hour) as trend filter, causal
        ema12 = close.ewm(span=12, adjust=False).mean().shift(1)
        # Donchian channels
        entry_hi = high.shift(1).rolling(120).max()
        entry_lo = low.shift(1).rolling(120).min()
        exit_hi = high.shift(1).rolling(36).max()
        exit_lo = low.shift(1).rolling(36).min()
        # Realized volatility (annualized) on 72‑hour window
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.12
        min_sz = 0.28
        max_sz = 0.70
        pos = np.zeros(len(df), dtype=float)
        current = 0.0
        for i in range(120, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0:
                continue
            # Trend filter: only take long if price above EMA12, short if below
            if current == 0.0:
                sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > ema12.iloc[i] and close.iloc[i] > entry_hi.iloc[i]:
                    current = sz
                elif close.iloc[i] < ema12.iloc[i] and close.iloc[i] < entry_lo.iloc[i]:
                    current = -sz
            else:
                # Exit conditions
                if current > 0.0 and close.iloc[i] < exit_lo.iloc[i]:
                    current = 0.0
                elif current < 0.0 and close.iloc[i] > exit_hi.iloc[i]:
                    current = 0.0
            pos[i] = current
        return pd.Series(pos, index=df.index, dtype=float)
