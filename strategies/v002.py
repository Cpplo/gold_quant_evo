
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class V3ProbeCorrDampen(BaseStrategy):
    name = "v3_probe_corr_dampen"
    version = "v002"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        paxg_ret = c.pct_change()
        btc_ret = df["btc_close"].astype(float).pct_change()
        corr72 = paxg_ret.rolling(72).corr(btc_ret).shift(1)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(120, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(0.16 / rvol.iloc[i], 0.25, 0.80))
                if not np.isnan(corr72.iloc[i]) and corr72.iloc[i] > 0.35:
                    sz *= 0.55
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
