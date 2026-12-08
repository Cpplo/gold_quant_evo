import numpy as np, pandas as pd
from core.contract import BaseStrategy

class keltner_120_48_ls_volscale_tv16_cap80(BaseStrategy):
    name = "keltner_120_48_ls_volscale_tv16_cap80"
    version = "v002"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Causal price series
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # 120‑hour EMA as Keltner center (causal)
        ema_center = close.ewm(span=120, adjust=False).mean().shift(1)

        # 24‑hour ATR for channel width (causal)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_24 = tr.rolling(24).mean().shift(1)
        mult = 2.0  # width multiplier
        upper = ema_center + mult * atr_24
        lower = ema_center - mult * atr_24

        # 48‑hour exit channel (same as champion)
        exit_low = low.shift(1).rolling(48).min()
        exit_high = high.shift(1).rolling(48).max()

        # Realised volatility for sizing (72‑hour window, annualised)
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.16
        min_sz = 0.25
        max_sz = 0.80

        pos = np.zeros(len(df), dtype=float)
        current = 0.0
        for i in range(120, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if current == 0.0:
                # entry sizing locked at first breakout
                sz = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > upper.iloc[i]:
                    current = sz
                elif close.iloc[i] < lower.iloc[i]:
                    current = -sz
            else:
                # exit when price re‑enters the 48‑hour channel opposite side
                if current > 0.0 and close.iloc[i] < exit_low.iloc[i]:
                    current = 0.0
                elif current < 0.0 and close.iloc[i] > exit_high.iloc[i]:
                    current = 0.0
            pos[i] = current
        return pd.Series(pos, index=df.index, dtype=float)
