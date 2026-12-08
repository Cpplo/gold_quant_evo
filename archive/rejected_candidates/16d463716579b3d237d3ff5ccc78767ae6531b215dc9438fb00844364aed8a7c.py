import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class Donchian_96_36_VolScale_Tv18_Cap75(BaseStrategy):
    name = "donchian_96_36_volscale_tv18_cap75"
    version = "v002"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Ensure numeric types
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # Donchian breakout windows (causal: shift by 1)
        entry_hi = high.shift(1).rolling(96).max()
        entry_lo = low.shift(1).rolling(96).min()
        # Exit channel windows
        exit_hi = high.shift(1).rolling(36).max()
        exit_lo = low.shift(1).rolling(36).min()

        # Realised volatility (annualised) – causal
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)

        target_vol = 0.18
        min_sz = 0.30
        max_sz = 0.75

        pos = np.zeros(len(df), dtype=float)
        current = 0.0
        entry_sz = 0.0  # size locked at entry

        for i in range(96, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0:
                pos[i] = current
                continue

            # Entry logic when flat
            if current == 0.0:
                entry_sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > entry_hi.iloc[i]:
                    current = entry_sz
                elif close.iloc[i] < entry_lo.iloc[i]:
                    current = -entry_sz
            else:
                # Exit logic – keep size fixed until exit condition met
                if current > 0.0 and close.iloc[i] < exit_lo.iloc[i]:
                    current = 0.0
                elif current < 0.0 and close.iloc[i] > exit_hi.iloc[i]:
                    current = 0.0
            pos[i] = current

        # Warm‑up period: already zero-filled
        return pd.Series(pos, index=df.index, dtype=float)
