import numpy as np, pandas as pd
from core.contract import BaseStrategy

class Donchian_144_60_volscale(BaseStrategy):
    name = "donchian_144_60_volscale"
    version = "v002"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Causal preparation – shift everything by one bar so decisions use only closed candles
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        # Donchian channel for entry (144‑hour high/low)
        entry_hi = high.shift(1).rolling(144).max()
        entry_lo = low.shift(1).rolling(144).min()

        # Channel for exit (60‑hour high/low)
        exit_hi = high.shift(1).rolling(60).max()
        exit_lo = low.shift(1).rolling(60).min()

        # Realised volatility (annualised) – 72‑hour window, shifted for causality
        rvol = close.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)

        # Volatility‑scaled sizing parameters
        target_vol = 0.12          # target annualised volatility per trade
        min_sz = 0.30              # minimum position size
        max_sz = 0.75              # maximum position size

        pos = np.zeros(len(df), dtype=float)
        current = 0.0  # current position size (signed)
        entry_price = np.nan

        for i in range(144, len(df)):
            # Skip if volatility estimate is not available
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                pos[i] = current
                continue

            # ENTRY LOGIC – only when flat
            if current == 0.0:
                # compute size once per entry based on volatility at that bar
                size = float(np.clip(target_vol / rvol.iloc[i], min_sz, max_sz))
                if close.iloc[i] > entry_hi.iloc[i]:
                    current = size          # long
                    entry_price = close.iloc[i]
                elif close.iloc[i] < entry_lo.iloc[i]:
                    current = -size         # short
                    entry_price = close.iloc[i]
            else:
                # EXIT LOGIC – keep the same size until exit condition met
                if current > 0.0 and close.iloc[i] < exit_lo.iloc[i]:
                    current = 0.0
                elif current < 0.0 and close.iloc[i] > exit_hi.iloc[i]:
                    current = 0.0

            pos[i] = current

        # Fill warm‑up period with zeros (already zero) and ensure dtype/finite range
        series = pd.Series(pos, index=df.index, dtype=float)
        series = series.clip(-1.0, 1.0).fillna(0.0)
        return series