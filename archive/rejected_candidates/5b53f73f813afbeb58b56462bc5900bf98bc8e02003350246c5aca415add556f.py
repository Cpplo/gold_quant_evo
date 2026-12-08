import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class LongMacroEmaAtrFunding(BaseStrategy):
    name = "long_macro_ema_atr_funding"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Parameters (causal, fixed, no tuning beyond what is required)
        # ------------------------------------------------------------------
        ema_fast_span = 24          # 24‑hour EMA for entry
        ema_slow_span = 72          # 72‑hour EMA for entry confirmation
        macro_ema_span = 384        # 384‑hour EMA for macro trend filter
        atr_period = 14             # ATR look‑back for exit
        atr_mult = 2.0              # multiplier for trailing stop
        hysteresis_bars = 3         # require 3 consecutive bars before flip
        warmup = max(ema_slow_span, macro_ema_span, atr_period) + hysteresis_bars
        # ------------------------------------------------------------------
        # Compute indicators (all causal)
        # ------------------------------------------------------------------
        close = df['close']
        high = df['high']
        low = df['low']
        funding = df['funding_rate']

        ema_fast = close.ewm(span=ema_fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=ema_slow_span, adjust=False).mean()
        macro_ema = close.ewm(span=macro_ema_span, adjust=False).mean()

        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(atr_period, min_periods=atr_period).mean()

        # Entry condition: fast EMA above slow EMA, macro bullish, funding > 0
        entry_cond = (ema_fast > ema_slow) & (close > macro_ema) & (funding > 0)

        # Initialize signal series
        signal = pd.Series(0.0, index=df.index)
        position = 0  # 0 = flat, 1 = long
        entry_price = np.nan
        stop_price = np.nan
        bullish_counter = 0
        bearish_counter = 0

        for i in range(warmup, len(df)):
            idx = df.index[i]
            # Update counters for hysteresis on entry/exit decisions
            if entry_cond.iloc[i]:
                bullish_counter += 1
                bearish_counter = 0
            else:
                bearish_counter += 1
                bullish_counter = 0

            # Entry logic (only when flat)
            if position == 0 and bullish_counter >= hysteresis_bars:
                position = 1
                entry_price = close.iloc[i]
                stop_price = entry_price - atr_mult * atr.iloc[i]
                bullish_counter = 0

            # Exit logic (only when long)
            if position == 1:
                # Update trailing stop if price moves up
                if close.iloc[i] > entry_price:
                    stop_price = max(stop_price, close.iloc[i] - atr_mult * atr.iloc[i])
                # Exit if price breaches stop or macro turns bearish or funding <=0
                macro_bear = close.iloc[i] < macro_ema.iloc[i]
                funding_bad = funding.iloc[i] <= 0
                if close.iloc[i] <= stop_price or macro_bear or funding_bad:
                    bearish_counter += 1
                    if bearish_counter >= hysteresis_bars:
                        position = 0
                        entry_price = np.nan
                        stop_price = np.nan
                        bearish_counter = 0
                else:
                    bearish_counter = 0

            signal.iloc[i] = float(position)

        # Warm‑up period flat
        signal.iloc[:warmup] = 0.0
        return signal.fillna(0.0)
