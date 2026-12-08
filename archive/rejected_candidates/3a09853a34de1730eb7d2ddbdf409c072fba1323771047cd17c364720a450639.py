import numpy as np, pandas as pd
from core.contract import BaseStrategy

class Donchian_96_36_volscale_tv14_cap75(BaseStrategy):
    name = "donchian_96_36_volscale_tv14_cap75"
    version = "v002"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Causal preparation
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        # Entry channel (96‑hour Donchian) – use prior bar values only
        entry_high = high.shift(1).rolling(96).max()
        entry_low = low.shift(1).rolling(96).min()
        # Exit channel (36‑hour Donchian) – also causal
        exit_high = high.shift(1).rolling(36).max()
        exit_low = low.shift(1).rolling(36).min()
        # Realised volatility (annualised) – 72‑hour window, causal
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.14
        min_sz = 0.30
        max_sz = 0.75
        pos = np.zeros(len(df), dtype=float)
        current_pos = 0.0
        entry_size = 0.0
        for i in range(96, len(df)):
            # skip until volatility estimate available
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0:
                pos[i] = current_pos
                continue
            # If flat, consider new entry
            if current_pos == 0.0:
                # compute size once per entry
                entry_size = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > entry_high.iloc[i]:
                    current_pos = entry_size
                elif close.iloc[i] < entry_low.iloc[i]:
                    current_pos = -entry_size
            else:
                # Exit conditions: price breaks opposite side of exit channel
                if current_pos > 0.0 and close.iloc[i] < exit_low.iloc[i]:
                    current_pos = 0.0
                elif current_pos < 0.0 and close.iloc[i] > exit_high.iloc[i]:
                    current_pos = 0.0
            pos[i] = current_pos
        # Fill warm‑up period with zeros (already zero) and ensure dtype
        return pd.Series(pos, index=df.index, dtype=float)
