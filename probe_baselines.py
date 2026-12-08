import argparse
import tempfile
from pathlib import Path

from run_evolver import ARCHIVE_DIR, find_cached_parquet, run_sandbox

BASELINES = {
    "ema_12_48": """
import pandas as pd
from core.contract import BaseStrategy

class Ema12_48(BaseStrategy):
    name = "ema_12_48"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        sig = (c.ewm(span=12, adjust=False).mean() > c.ewm(span=48, adjust=False).mean()).astype(float)
        sig.iloc[:48] = 0.0
        return sig
""",
    "ema_24_72": """
import pandas as pd
from core.contract import BaseStrategy

class Ema24_72(BaseStrategy):
    name = "ema_24_72"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        sig = (c.ewm(span=24, adjust=False).mean() > c.ewm(span=72, adjust=False).mean()).astype(float)
        sig.iloc[:72] = 0.0
        return sig
""",
    "donchian_48_24": """
import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class Donchian48_24(BaseStrategy):
    name = "donchian_48_24"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hi = df["high"].astype(float).shift(1).rolling(48).max()
        lo = df["low"].astype(float).shift(1).rolling(24).min()
        c = df["close"].astype(float)
        pos = np.zeros(len(df), dtype=float)
        in_pos = 0.0
        for i in range(48, len(df)):
            if in_pos == 0.0 and c.iloc[i] > hi.iloc[i]:
                in_pos = 1.0
            elif in_pos == 1.0 and c.iloc[i] < lo.iloc[i]:
                in_pos = 0.0
            pos[i] = in_pos
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "donchian_72_24": """
import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class Donchian72_24(BaseStrategy):
    name = "donchian_72_24"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hi = df["high"].astype(float).shift(1).rolling(72).max()
        lo = df["low"].astype(float).shift(1).rolling(24).min()
        c = df["close"].astype(float)
        pos = np.zeros(len(df), dtype=float)
        in_pos = 0.0
        for i in range(72, len(df)):
            if in_pos == 0.0 and c.iloc[i] > hi.iloc[i]:
                in_pos = 1.0
            elif in_pos == 1.0 and c.iloc[i] < lo.iloc[i]:
                in_pos = 0.0
            pos[i] = in_pos
        return pd.Series(pos, index=df.index, dtype=float)
""",
}

EXTRA_BASELINES = {
    "donchian_36_18_long": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian36_18(BaseStrategy):
    name = "donchian_36_18_long"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hi = df["high"].astype(float).shift(1).rolling(36).max()
        lo = df["low"].astype(float).shift(1).rolling(18).min()
        c = df["close"].astype(float)
        pos = np.zeros(len(df), dtype=float)
        in_pos = 0.0
        for i in range(36, len(df)):
            if in_pos == 0.0 and c.iloc[i] > hi.iloc[i]: in_pos = 1.0
            elif in_pos == 1.0 and c.iloc[i] < lo.iloc[i]: in_pos = 0.0
            pos[i] = in_pos
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "donchian_48_24_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian48_24LS(BaseStrategy):
    name = "donchian_48_24_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hi = df["high"].astype(float).shift(1).rolling(48).max()
        lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(24).max()
        c = df["close"].astype(float)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(48, len(df)):
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i]: p = 1.0
                elif c.iloc[i] < lo.iloc[i]: p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]: p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "donchian_72_24_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian72_24LS(BaseStrategy):
    name = "donchian_72_24_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        hi = df["high"].astype(float).shift(1).rolling(72).max()
        lo = df["low"].astype(float).shift(1).rolling(72).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(24).max()
        c = df["close"].astype(float)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(72, len(df)):
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i]: p = 1.0
                elif c.iloc[i] < lo.iloc[i]: p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]: p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "zscore_mr_48": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class ZScoreMR48(BaseStrategy):
    name = "zscore_mr_48"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        mu = c.shift(1).rolling(48).mean()
        sd = c.shift(1).rolling(48).std().replace(0.0, np.nan)
        z = (c - mu) / sd
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(48, len(df)):
            if np.isnan(z.iloc[i]): continue
            if p == 0.0 and z.iloc[i] < -1.5: p = 1.0
            elif p == 1.0 and z.iloc[i] > 0.0: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(EXTRA_BASELINES)

REGIME_BASELINES = {
    "uptrend_zscore_mr": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class UptrendZScoreMR(BaseStrategy):
    name = "uptrend_zscore_mr"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        ema_fast = c.ewm(span=24, adjust=False).mean()
        ema_slow = c.ewm(span=96, adjust=False).mean()
        mu = c.shift(1).rolling(48).mean()
        sd = c.shift(1).rolling(48).std().replace(0.0, np.nan)
        z = (c - mu) / sd
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(96, len(df)):
            if np.isnan(z.iloc[i]): continue
            uptrend = ema_fast.iloc[i] > ema_slow.iloc[i]
            if p == 0.0 and uptrend and z.iloc[i] < -1.0:
                p = 1.0
            elif p == 1.0 and (z.iloc[i] > 0.75 or not uptrend):
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "uptrend_rsi_pullback": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class UptrendRSIPullback(BaseStrategy):
    name = "uptrend_rsi_pullback"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1/14, adjust=False).mean().replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + gain / loss))
        ema_trend = c.ewm(span=96, adjust=False).mean()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(96, len(df)):
            if np.isnan(rsi.iloc[i]): continue
            if p == 0.0 and c.iloc[i] > ema_trend.iloc[i] and rsi.iloc[i] < 40.0:
                p = 1.0
            elif p == 1.0 and (rsi.iloc[i] > 65.0 or c.iloc[i] < ema_trend.iloc[i] * 0.992):
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "regime_donchian_72_24_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class RegimeDonchian72_24LS(BaseStrategy):
    name = "regime_donchian_72_24_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        ema_macro = c.ewm(span=168, adjust=False).mean()
        hi = df["high"].astype(float).shift(1).rolling(72).max()
        lo = df["low"].astype(float).shift(1).rolling(72).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(24).max()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(168, len(df)):
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i] and c.iloc[i] > ema_macro.iloc[i]:
                    p = 1.0
                elif c.iloc[i] < lo.iloc[i] and c.iloc[i] < ema_macro.iloc[i]:
                    p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "donchian_plus_pullback": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class DonchianPlusPullback(BaseStrategy):
    name = "donchian_plus_pullback"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(72).max()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ema_fast = c.ewm(span=24, adjust=False).mean()
        ema_slow = c.ewm(span=96, adjust=False).mean()
        mu = c.shift(1).rolling(36).mean()
        sd = c.shift(1).rolling(36).std().replace(0.0, np.nan)
        z = (c - mu) / sd
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(96, len(df)):
            if np.isnan(z.iloc[i]): continue
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i] or (ema_fast.iloc[i] > ema_slow.iloc[i] and z.iloc[i] < -1.2):
                    p = 1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(REGIME_BASELINES)

FEATURE_BASELINES = {
    "funding_crowding_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class FundingCrowdingLS(BaseStrategy):
    name = "funding_crowding_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        f24 = df["funding_rate"].astype(float).shift(1).rolling(24).sum()
        mu = f24.rolling(168).mean()
        sd = f24.rolling(168).std().replace(0.0, np.nan)
        fz = (f24 - mu) / sd
        c = df["close"].astype(float)
        ema48 = c.ewm(span=48, adjust=False).mean()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(192, len(df)):
            if np.isnan(fz.iloc[i]): continue
            if p == 0.0:
                if fz.iloc[i] < -1.0 and c.iloc[i] > ema48.iloc[i]:
                    p = 1.0
                elif fz.iloc[i] > 1.5 and c.iloc[i] < ema48.iloc[i]:
                    p = -1.0
            elif p == 1.0 and (fz.iloc[i] > 0.5 or c.iloc[i] < ema48.iloc[i]):
                p = 0.0
            elif p == -1.0 and (fz.iloc[i] < -0.5 or c.iloc[i] > ema48.iloc[i]):
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "funding_gated_donchian_48_24": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class FundingGatedDonchian(BaseStrategy):
    name = "funding_gated_donchian_48_24"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(48).max()
        lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(24).max()
        f24 = df["funding_rate"].astype(float).shift(1).rolling(24).sum()
        f_med = f24.rolling(168).median()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(192, len(df)):
            if np.isnan(f_med.iloc[i]): continue
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i] and f24.iloc[i] <= f_med.iloc[i]:
                    p = 1.0
                elif c.iloc[i] < lo.iloc[i] and f24.iloc[i] > f_med.iloc[i]:
                    p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "funding_carry_ema_24_72": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class FundingCarryEma(BaseStrategy):
    name = "funding_carry_ema_24_72"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        ef = c.ewm(span=24, adjust=False).mean()
        es = c.ewm(span=72, adjust=False).mean()
        f24 = df["funding_rate"].astype(float).shift(1).rolling(24).sum()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(72, len(df)):
            if np.isnan(f24.iloc[i]): continue
            if p == 0.0:
                if ef.iloc[i] > es.iloc[i] and f24.iloc[i] <= 0.0003:
                    p = 1.0
                elif ef.iloc[i] < es.iloc[i] and f24.iloc[i] > 0.0003:
                    p = -1.0
            elif p == 1.0 and ef.iloc[i] < es.iloc[i]:
                p = 0.0
            elif p == -1.0 and ef.iloc[i] > es.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "vol_breakout_36_18": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class VolBreakout36_18(BaseStrategy):
    name = "vol_breakout_36_18"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        v = df["volume"].astype(float)
        v_ma = v.shift(1).rolling(48).mean()
        hi = df["high"].astype(float).shift(1).rolling(36).max()
        ex_lo = df["low"].astype(float).shift(1).rolling(18).min()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(48, len(df)):
            if np.isnan(v_ma.iloc[i]): continue
            if p == 0.0 and c.iloc[i] > hi.iloc[i] and v.iloc[i] > 1.2 * v_ma.iloc[i]:
                p = 1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(FEATURE_BASELINES)

LS_FILTERED_BASELINES = {
    "donchian_120_48_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian120_48LS(BaseStrategy):
    name = "donchian_120_48_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(120, len(df)):
            if p == 0.0:
                if c.iloc[i] > hi.iloc[i]: p = 1.0
                elif c.iloc[i] < lo.iloc[i]: p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]: p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "er_gated_donchian_72_24_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class ERGatedDonchian72_24LS(BaseStrategy):
    name = "er_gated_donchian_72_24_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(72).max()
        lo = df["low"].astype(float).shift(1).rolling(72).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(24).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(24).max()
        net = (c - c.shift(48)).abs()
        path = c.diff().abs().rolling(48).sum().replace(0.0, np.nan)
        er = (net / path).shift(1)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(72, len(df)):
            if np.isnan(er.iloc[i]): continue
            if p == 0.0 and er.iloc[i] > 0.25:
                if c.iloc[i] > hi.iloc[i]: p = 1.0
                elif c.iloc[i] < lo.iloc[i]: p = -1.0
            elif p == 1.0 and c.iloc[i] < ex_lo.iloc[i]: p = 0.0
            elif p == -1.0 and c.iloc[i] > ex_hi.iloc[i]: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "ema_48_144_deadband_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Ema48_144DeadbandLS(BaseStrategy):
    name = "ema_48_144_deadband_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        ef = c.ewm(span=48, adjust=False).mean()
        es = c.ewm(span=144, adjust=False).mean()
        spread = (ef - es) / es
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(144, len(df)):
            s = spread.iloc[i]
            if p == 0.0:
                if s > 0.004: p = 1.0
                elif s < -0.004: p = -1.0
            elif p == 1.0 and s < 0.0: p = 0.0
            elif p == -1.0 and s > 0.0: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "keltner_72_atr_ls": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Keltner72AtrLS(BaseStrategy):
    name = "keltner_72_atr_ls"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(24).mean().shift(1)
        mid = c.ewm(span=72, adjust=False).mean().shift(1)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(72, len(df)):
            if np.isnan(atr.iloc[i]): continue
            if p == 0.0:
                if c.iloc[i] > mid.iloc[i] + 2.0 * atr.iloc[i]: p = 1.0
                elif c.iloc[i] < mid.iloc[i] - 2.0 * atr.iloc[i]: p = -1.0
            elif p == 1.0 and c.iloc[i] < mid.iloc[i]: p = 0.0
            elif p == -1.0 and c.iloc[i] > mid.iloc[i]: p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(LS_FILTERED_BASELINES)

DD_CONTROL_BASELINES = {
    "donchian_120_48_ls_volscale": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian120_48LSVolScale(BaseStrategy):
    name = "donchian_120_48_ls_volscale"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        target_vol = 0.20
        min_sz = 0.35
        max_sz = 1.0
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
""",
    "donchian_120_48_ls_atrstop": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian120_48LSAtrStop(BaseStrategy):
    name = "donchian_120_48_ls_atrstop"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        h, l, c = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
        tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(24).mean().shift(1)
        hi = h.shift(1).rolling(120).max()
        lo = l.shift(1).rolling(120).min()
        ex_lo = l.shift(1).rolling(48).min()
        ex_hi = h.shift(1).rolling(48).max()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        peak = 0.0
        trough = 0.0
        for i in range(120, len(df)):
            if np.isnan(atr.iloc[i]):
                continue
            ci, ai = c.iloc[i], atr.iloc[i]
            if p == 0.0:
                if ci > hi.iloc[i]:
                    p, peak = 1.0, ci
                elif ci < lo.iloc[i]:
                    p, trough = -1.0, ci
            elif p == 1.0:
                peak = max(peak, ci)
                if ci < ex_lo.iloc[i] or ci < peak - 3.5 * ai:
                    p = 0.0
            elif p == -1.0:
                trough = min(trough, ci)
                if ci > ex_hi.iloc[i] or ci > trough + 3.5 * ai:
                    p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "donchian_96_36_ls_atrstop": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy
class Donchian96_36LSAtrStop(BaseStrategy):
    name = "donchian_96_36_ls_atrstop"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        h, l, c = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
        tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(24).mean().shift(1)
        hi = h.shift(1).rolling(96).max()
        lo = l.shift(1).rolling(96).min()
        ex_lo = l.shift(1).rolling(36).min()
        ex_hi = h.shift(1).rolling(36).max()
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        peak = 0.0
        trough = 0.0
        for i in range(96, len(df)):
            if np.isnan(atr.iloc[i]):
                continue
            ci, ai = c.iloc[i], atr.iloc[i]
            if p == 0.0:
                if ci > hi.iloc[i]:
                    p, peak = 1.0, ci
                elif ci < lo.iloc[i]:
                    p, trough = -1.0, ci
            elif p == 1.0:
                peak = max(peak, ci)
                if ci < ex_lo.iloc[i] or ci < peak - 3.5 * ai:
                    p = 0.0
            elif p == -1.0:
                trough = min(trough, ci)
                if ci > ex_hi.iloc[i] or ci > trough + 3.5 * ai:
                    p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(DD_CONTROL_BASELINES)

VOLSCALE_NEIGHBORHOOD = {
    "dc120_48_tv18_cap90": (0.18, 0.30, 0.90),
    "dc120_48_tv17_cap85": (0.17, 0.30, 0.85),
    "dc120_48_tv16_cap80": (0.16, 0.25, 0.80),
}


def _volscale_neighborhood_code(name: str, params: tuple[float, float, float]) -> str:
    target_vol, min_size, max_size = params
    source = DD_CONTROL_BASELINES["donchian_120_48_ls_volscale"]
    source = source.replace(
        "donchian_120_48_ls_volscale", name
    ).replace(
        "Donchian120_48LSVolScale", "Donchian120_48LS" + "".join(part.title() for part in name.split("_")[-3:])
    ).replace(
        "target_vol = 0.20", f"target_vol = {target_vol:.2f}"
    ).replace(
        "min_sz = 0.35", f"min_sz = {min_size:.2f}"
    ).replace(
        "max_sz = 1.0", f"max_sz = {max_size:.2f}"
    )
    return source


for _name, _params in VOLSCALE_NEIGHBORHOOD.items():
    BASELINES[_name] = _volscale_neighborhood_code(_name, _params)


V3_CROSS_PROBES = {
    "v3_probe_corr_dampen": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class V3ProbeCorrDampen(BaseStrategy):
    name = "v3_probe_corr_dampen"
    version = "probe"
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
""",
    "v3_probe_basis_dampen": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class V3ProbeBasisDampen(BaseStrategy):
    name = "v3_probe_basis_dampen"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        spot_c = df["paxg_spot_close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(120).max()
        lo = df["low"].astype(float).shift(1).rolling(120).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        basis24 = ((c / spot_c) - 1.0).rolling(24).mean().shift(1)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(120, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(0.16 / rvol.iloc[i], 0.25, 0.80))
                b = basis24.iloc[i]
                if c.iloc[i] > hi.iloc[i]:
                    if not np.isnan(b) and b > 0.0015:
                        sz *= 0.55
                    p = sz
                elif c.iloc[i] < lo.iloc[i]:
                    if not np.isnan(b) and b < -0.0015:
                        sz *= 0.55
                    p = -sz
            elif p > 0.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p < 0.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "v3_probe_paxg_btc_rel_108_48": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class V3ProbePaxgBtcRel108_48(BaseStrategy):
    name = "v3_probe_paxg_btc_rel_108_48"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(108).max()
        lo = df["low"].astype(float).shift(1).rolling(108).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rel = (c / df["btc_close"].astype(float)).shift(1)
        rel_hi = rel.shift(1).rolling(72).max()
        rel_lo = rel.shift(1).rolling(72).min()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(108, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(0.16 / rvol.iloc[i], 0.25, 0.80))
                if c.iloc[i] > hi.iloc[i] and rel.iloc[i] > rel_hi.iloc[i]:
                    p = sz
                elif c.iloc[i] < lo.iloc[i] and rel.iloc[i] < rel_lo.iloc[i]:
                    p = -sz
            elif p > 0.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p < 0.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
    "v3_probe_spot_lead_108_48": """
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class V3ProbeSpotLead108_48(BaseStrategy):
    name = "v3_probe_spot_lead_108_48"
    version = "probe"
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        c = df["close"].astype(float)
        spot_c = df["paxg_spot_close"].astype(float)
        hi = df["high"].astype(float).shift(1).rolling(108).max()
        lo = df["low"].astype(float).shift(1).rolling(108).min()
        spot_hi = spot_c.shift(2).rolling(108).max()
        spot_lo = spot_c.shift(2).rolling(108).min()
        ex_lo = df["low"].astype(float).shift(1).rolling(48).min()
        ex_hi = df["high"].astype(float).shift(1).rolling(48).max()
        rvol = c.pct_change().rolling(72).std().shift(1) * np.sqrt(8760)
        pos = np.zeros(len(df), dtype=float)
        p = 0.0
        for i in range(110, len(df)):
            if np.isnan(rvol.iloc[i]) or rvol.iloc[i] <= 0.0:
                continue
            if p == 0.0:
                sz = float(np.clip(0.16 / rvol.iloc[i], 0.25, 0.80))
                if c.iloc[i] > hi.iloc[i] and spot_c.iloc[i - 1] > spot_hi.iloc[i]:
                    p = sz
                elif c.iloc[i] < lo.iloc[i] and spot_c.iloc[i - 1] < spot_lo.iloc[i]:
                    p = -sz
            elif p > 0.0 and c.iloc[i] < ex_lo.iloc[i]:
                p = 0.0
            elif p < 0.0 and c.iloc[i] > ex_hi.iloc[i]:
                p = 0.0
            pos[i] = p
        return pd.Series(pos, index=df.index, dtype=float)
""",
}
BASELINES.update(V3_CROSS_PROBES)


def _make_corr_dampen_code(name: str, corr_thresh: float, mult: float) -> str:
    class_name = name.title().replace("_", "")
    return f''' 
import numpy as np, pandas as pd
from core.contract import BaseStrategy

class {class_name}(BaseStrategy):
    name = "{name}"
    version = "probe"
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
                if not np.isnan(corr72.iloc[i]) and corr72.iloc[i] > {corr_thresh:.2f}:
                    sz *= {mult:.2f}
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
'''.lstrip()


V3_CORR_SENSITIVITY_PROBES = {
    "v3_corr_t30_m50": _make_corr_dampen_code("v3_corr_t30_m50", 0.30, 0.50),
    "v3_corr_t35_m55": _make_corr_dampen_code("v3_corr_t35_m55", 0.35, 0.55),
    "v3_corr_t40_m60": _make_corr_dampen_code("v3_corr_t40_m60", 0.40, 0.60),
}
BASELINES.update(V3_CORR_SENSITIVITY_PROBES)
V2A_PATH = Path(__file__).resolve().parent / "data" / "development_v2" / "paxgusdt_1h_v2a_perp_dev.parquet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=find_cached_parquet())
    parser.add_argument("--names", nargs="+", help="Run selected probe names, v000_champion, or v001")
    args = parser.parse_args()
    parquet_path = args.parquet.resolve(strict=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'Name':<31} {'TrnShp':>7} {'ValShp':>7} {'2xCost':>7} {'MaxDD':>8} {'WorstFoldDD':>11} {'Trades':>7} {'RollTrades':>10} {'InMkt%':>7} {'Pass':>6}")
    print("-" * 111)

    selected_names = args.names or list(BASELINES)
    unknown = set(selected_names) - set(BASELINES) - {"v000_champion", "v001"}
    if unknown:
        parser.error(f"Unknown baseline name(s): {', '.join(sorted(unknown))}")

    for name in selected_names:
        tmp_path: Path | None = None
        try:
            if name in {"v000_champion", "v001"}:
                strategy_file = "v000_baseline.py" if name == "v000_champion" else "v001.py"
                tmp_path = Path(__file__).resolve().parent / "strategies" / strategy_file
            else:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", suffix=".py", dir=ARCHIVE_DIR, delete=False
                ) as tmp:
                    tmp.write(BASELINES[name])
                    tmp_path = Path(tmp.name)
            baseline_champion = (
                Path(__file__).resolve().parent / "strategies" / "v001.py"
                if name == "v001" or name in V3_CORR_SENSITIVITY_PROBES
                else None
            )
            result = run_sandbox(
                parquet_path, tmp_path, leverage=1.0, champion_path=baseline_champion
            )
        finally:
            if tmp_path is not None and name not in {"v000_champion", "v001"}:
                tmp_path.unlink(missing_ok=True)

        if result.get("error"):
            print(f"{name:<16} ERROR: {result.get('error')}")
            continue

        candidate = result["candidate"]
        train = candidate["splits"]["train"]
        validation = candidate["splits"]["validation"]
        max_dd = validation["max_drawdown_pct"]
        worst_fold_dd = min(
            [max_dd, *[fold["validation"]["max_drawdown_pct"] for fold in candidate["walk_forward"]]]
        )
        trades = validation["trade_count"]
        in_market = validation["time_in_market_pct"]
        rolling_trade_sum = sum(
            fold["validation"]["trade_count"] for fold in candidate["walk_forward"]
        )
        stress_sharpe = result["stress_validation"]["sharpe_ratio"]
        gate_status = "REF" if name in {"v000_champion", "v001"} else ("YES" if result.get("promoted") else "no")
        print(
            f"{name:<31} {train['sharpe_ratio']:>7.2f} {validation['sharpe_ratio']:>7.2f} "
            f"{stress_sharpe:>7.2f} {max_dd:>8.2f} {worst_fold_dd:>11.2f} "
            f"{trades:>7.0f} {rolling_trade_sum:>10.0f} {in_market:>7.1f} {gate_status:>6}"
        )

        if name == "v001":
            v2a_path = V2A_PATH.resolve(strict=True)
            if parquet_path != v2a_path:
                reference = run_sandbox(
                    v2a_path,
                    tmp_path,
                    leverage=1.0,
                    champion_path=Path(__file__).resolve().parent / "strategies" / "v001.py",
                )

                def metric_signature(payload: dict) -> dict:
                    candidate_report = payload["candidate"]
                    return {
                        "train": candidate_report["splits"]["train"],
                        "validation": candidate_report["splits"]["validation"],
                        "walk_forward_validation": [
                            fold["validation"] for fold in candidate_report["walk_forward"]
                        ],
                        "stress_validation": payload["stress_validation"],
                    }

                if metric_signature(result) != metric_signature(reference):
                    raise AssertionError("v001 metrics changed between v2a and the selected Parquet")
                print("v001 exact metric comparison against v2a: PASS")
            else:
                print("v001 invariance comparison skipped: selected Parquet is the v2a reference")

        if name in V3_CROSS_PROBES or name in V3_CORR_SENSITIVITY_PROBES:
            fold_summary = [
                (
                    fold["fold"],
                    round(fold["validation"]["sharpe_ratio"], 3),
                    round(fold["validation"]["max_drawdown_pct"], 2),
                    fold["validation"]["trade_count"],
                )
                for fold in candidate["walk_forward"]
            ]
            print(f"  Folds (id, Sharpe, MaxDD%, trades): {fold_summary}")


if __name__ == "__main__":
    main()
