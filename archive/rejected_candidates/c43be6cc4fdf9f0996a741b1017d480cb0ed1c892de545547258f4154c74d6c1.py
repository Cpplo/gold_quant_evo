import numpy as np, pandas as pd
from core.contract import BaseStrategy

class Donchian_96_36_volscaled(BaseStrategy):
    name = "donchian_96_36_volscaled"
    version = "v002"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Causal series
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # Entry Donchian channel (96h look‑back, shifted to avoid look‑ahead)
        entry_hi = high.shift(1).rolling(96).max()
        entry_lo = low.shift(1).rolling(96).min()

        # Exit Donchian channel (36h look‑back, shifted)
        exit_hi = high.shift(1).rolling(36).max()
        exit_lo = low.shift(1).rolling(36).min()

        # Realized volatility (annualized) using 72h window, shifted for causality
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.16  # target annualized volatility
        min_sz = 0.25
        max_sz = 0.80

        pos = np.zeros(len(df), dtype=float)
        current_pos = 0.0
        entry_sz = 0.0  # size locked at entry

        for i in range(96, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0:
                # insufficient data, stay flat
                pos[i] = current_pos
                continue

            # If flat, evaluate entry conditions
            if current_pos == 0.0:
                # compute size once per entry
                entry_sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > entry_hi.iloc[i]:
                    current_pos = entry_sz  # long
                elif close.iloc[i] < entry_lo.iloc[i]:
                    current_pos = -entry_sz  # short
            else:
                # Manage existing position with exit channel
                if current_pos > 0.0 and close.iloc[i] < exit_lo.iloc[i]:
                    current_pos = 0.0
                elif current_pos < 0.0 and close.iloc[i] > exit_hi.iloc[i]:
                    current_pos = 0.0
            pos[i] = current_pos

        # Fill warm‑up period with zeros (already zero) and ensure dtype
        return pd.Series(pos, index=df.index, dtype=float)
