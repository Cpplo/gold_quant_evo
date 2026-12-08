import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian_144_48_ls_volscale_tv16_cap80(BaseStrategy):
    name = "donchian_144_48_ls_volscale_tv16_cap80"
    version = "v002"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        # long entry uses 144‑hour Donchian channel (shifted 1 to avoid look‑ahead)
        hi_long = df["high"].astype(float).shift(1).rolling(144).max()
        lo_long = df["low"].astype(float).shift(1).rolling(144).min()
        # short exit uses faster 36‑hour channel
        ex_lo_short = df["low"].astype(float).shift(1).rolling(36).min()
        ex_hi_short = df["high"].astype(float).shift(1).rolling(36).max()
        # volatility estimate (72‑hour realized vol annualised)
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.16
        min_sz = 0.25
        max_sz = 0.80
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        # start after the longest look‑back (144)
        for i in range(144, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if c.iloc[i] > hi_long.iloc[i]:
                    p = sz  # long entry
                elif c.iloc[i] < lo_long.iloc[i]:
                    p = -sz  # short entry
            elif p > 0.0 and c.iloc[i] < ex_lo_short.iloc[i]:
                p = 0.0  # exit long on short‑side channel breach
            elif p < 0.0 and c.iloc[i] > ex_hi_short.iloc[i]:
                p = 0.0  # exit short on long‑side channel breach
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
