import numpy as np
import pandas as pd
from core.contract import BaseStrategy

class donchian_ema_funding_atr_hysteresis_v1(BaseStrategy):
    name = "donchian_ema_funding_atr_hysteresis_v1"
    version = "v001"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # ------------------------------------------------------------------
        # Fixed causal parameters
        # ------------------------------------------------------------------
        macro_span = 384          # macro EMA (bullish trend)
        fast_span = 24            # short EMA for entry confirmation
        donchian_len = 168        # 7‑day Donchian window for breakout
        atr_period = 24           # ATR look‑back for volatility exit
        hysteresis = 3            # bars to hold position before flip
        vol_spike_factor = 1.5    # exit when ATR > median*factor
        warmup = max(macro_span, donchian_len, atr_period) + hysteresis

        # ------------------------------------------------------------------
        # Indicator calculations (causal)
        # ------------------------------------------------------------------
        close = df['close']
        high = df['high']
        low = df['low']
        funding = df['funding_rate']

        ema_macro = close.ewm(span=macro_span, adjust=False).mean()
        ema_fast = close.ewm(span=fast_span, adjust=False).mean()

        # Donchian channel
        donchian_high = high.rolling(donchian_len, min_periods=donchian_len).max()
        donchian_low = low.rolling(donchian_len, min_periods=donchian_len).min()

        # True range and ATR
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(atr_period, min_periods=atr_period).mean()
        median_atr = atr.iloc[:warmup].median()

        # ------------------------------------------------------------------
        # Entry logic (long only)
        # ------------------------------------------------------------------
        bullish_trend = (ema_macro > ema_macro.shift(1)) & (ema_macro > close.shift(1))
        funding_ok = funding > 0
        breakout = close > donchian_high.shift(1)
        entry_signal = bullish_trend & funding_ok & breakout & (ema_fast > ema_macro)

        # ------------------------------------------------------------------
        # Exit logic
        # ------------------------------------------------------------------
        # 1) Price falls below Donchian low
        exit_price = close < donchian_low.shift(1)
        # 2) Volatility spikes (ATR exceeds factor * median)
        vol_spike = atr > median_atr * vol_spike_factor
        # 3) Macro EMA turns bearish
        macro_bear = ema_macro < ema_macro.shift(1)
        exit_signal = exit_price | vol_spike | macro_bear

        # ------------------------------------------------------------------
        # Build raw discrete position series
        # ------------------------------------------------------------------
        raw_pos = pd.Series(0.0, index=df.index)
        raw_pos[entry_signal] = 1.0
        raw_pos[exit_signal] = 0.0
        # forward‑fill positions to hold until an exit occurs
        raw_pos = raw_pos.ffill().fillna(0.0)

        # ------------------------------------------------------------------
        # Hysteresis: enforce minimum holding period before a flip to flat
        # ------------------------------------------------------------------
        final_pos = raw_pos.copy()
        for i in range(warmup, len(df)):
            if final_pos.iloc[i] == 0.0 and final_pos.iloc[i-1] == 1.0:
                # potential exit, check if we have held at least `hysteresis` bars
                hold_len = 1
                j = i - 1
                while j >= 0 and final_pos.iloc[j] == 1.0:
                    hold_len += 1
                    j -= 1
                if hold_len < hysteresis:
                    final_pos.iloc[i] = 1.0
        # ------------------------------------------------------------------
        # Apply volatility scaling to create intermediate level 0.5
        # ------------------------------------------------------------------
        scaled = final_pos.copy()
        # when ATR is above median, reduce to half size
        scaled[atr > median_atr] = 0.5 * scaled[atr > median_atr]
        # enforce bounds and warm‑up
        scaled = scaled.clip(0.0, 1.0)
        scaled.iloc[:warmup] = 0.0
        return scaled.fillna(0.0)
