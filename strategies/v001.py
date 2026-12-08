
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian120_48LS48Tv16Cap80(BaseStrategy):
    name = "donchian_120_48_ls_volscale_tv16_cap80"
    version = "v001"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.16
        min_sz = 0.25
        max_sz = 0.80
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(120, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if c.iloc[i] > hi.iloc[i]:
                    p = sz
                elif c.iloc[i] < lo.iloc[i]:
                    p = -sz
            elif p > 0.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p < 0.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
