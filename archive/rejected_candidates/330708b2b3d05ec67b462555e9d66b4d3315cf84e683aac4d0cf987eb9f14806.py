import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian_120_48_volscale_entrybuffer(BaseStrategy):
    name = "donchian_120_48_volscale_entrybuffer"
    version = "v002"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        # ATR 24 (high-low) with causal shift
        atr24 = (df["high"] - df["low"]).astype(float).rolling(24).mean().shift(1)
        buffer = 0.25 * atr24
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
                # long entry: price breaks above hi plus buffer and closes higher than previous close
                if c.iloc[i] > hi.iloc[i] + buffer.iloc[i] and c.iloc[i] > c.iloc[i-1]:
                    p = sz
                # short entry: price breaks below lo minus buffer and closes lower than previous close
                elif c.iloc[i] < lo.iloc[i] - buffer.iloc[i] and c.iloc[i] < c.iloc[i-1]:
                    p = -sz
            elif p > 0.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p < 0.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
