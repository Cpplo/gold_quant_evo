import numpy as np, pandas as pd
from core.contract import BaseStrategy

class Donchian_96_36_volscale(BaseStrategy):
    name = "donchian_96_36_volscale"
    version = "v002"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Causal rolling calculations (shifted by 1 to avoid look‑ahead)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # Entry channel: 96‑hour Donchian high/low
        entry_hi = high.shift(1).rolling(96).max()
        entry_lo = low.shift(1).rolling(96).min()
        # Exit channel: 36‑hour Donchian high/low
        exit_hi = high.shift(1).rolling(36).max()
        exit_lo = low.shift(1).rolling(36).min()

        # Realised volatility (annualised) based on 72‑hour returns
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.16
        min_sz = 0.25
        max_sz = 0.80

        pos = np.zeros(len(df), dtype=float)
        current_pos = 0.0
        entry_size = 0.0  # size locked at entry
        warmup = max(96, 72)  # ensure all windows are populated
        for i in range(warmup, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0:
                # keep flat until volatility is available
                pos[i] = 0.0
                continue
            if current_pos == 0.0:
                # compute size once per entry
                entry_size = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > entry_hi.iloc[i]:
                    current_pos = entry_size
                elif close.iloc[i] < entry_lo.iloc[i]:
                    current_pos = -entry_size
            else:
                # exit conditions – opposite channel breach
                if current_pos > 0.0 and close.iloc[i] < exit_lo.iloc[i]:
                    current_pos = 0.0
                elif current_pos < 0.0 and close.iloc[i] > exit_hi.iloc[i]:
                    current_pos = 0.0
            pos[i] = current_pos
        # Fill any leading NaNs with 0.0 to satisfy contract
        return pd.Series(pos, index=df.index, dtype=float)
