from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from core.contract import BaseStrategy, verify_strategy_contract


MAX_LEVERAGE = 2.0
DEFAULT_LEVERAGE = 1.0
PROMOTION_MAX_VALIDATION_DRAWDOWN_PCT = -15.0
PROMOTION_MIN_VALIDATION_WINDOW_TRADES = 40
STRESS_COST_MULTIPLIER = 2.0
DEFAULT_TAKER_FEE = 0.0005
DEFAULT_SLIPPAGE = 0.0002


@dataclass
class BacktestMetrics:
    split: str
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    profit_factor: float
    trade_count: int
    liquidated: bool
    long_net_pnl_pct: float
    short_net_pnl_pct: float
    time_in_market_pct: float
    top5_trade_pnl_pct: float
    top5_trade_concentration_pct: float


def _validate_leverage(leverage: float) -> None:
    if not 0.0 < leverage <= MAX_LEVERAGE:
        raise ValueError(f"Leverage must be greater than 0 and at most {MAX_LEVERAGE:.1f}x.")


def _episode_pnls(side_position: pd.Series, side_net_pnl: pd.Series) -> list[float]:
    """Return net PnL contributions for contiguous same-side exposure episodes."""
    active = side_position > 1e-12
    # Include the exit bar so its closing turnover cost belongs to the trade.
    episode_bars = active | active.shift(1, fill_value=False)
    if not episode_bars.any():
        return []
    episode_ids = episode_bars.ne(episode_bars.shift(1, fill_value=False)).cumsum()
    return [
        float(value)
        for value in side_net_pnl.loc[episode_bars]
        .groupby(episode_ids.loc[episode_bars])
        .sum()
        .tolist()
    ]


def simulate_slice(
    df: pd.DataFrame,
    signals: pd.Series,
    split_name: str,
    leverage: float = DEFAULT_LEVERAGE,
    taker_fee: float = DEFAULT_TAKER_FEE,
    slippage: float = DEFAULT_SLIPPAGE,
) -> BacktestMetrics:
    """Backtest one chronological slice; PnL diagnostics are additive % of initial equity."""
    _validate_leverage(leverage)
    if len(df) == 0:
        raise ValueError("Cannot simulate an empty data slice.")
    if not signals.index.equals(df.index):
        raise ValueError("Signals must be aligned to the data slice index.")
    if "close" not in df or "funding_rate" not in df:
        raise ValueError("Data slice must include close and funding_rate columns.")

    # Shift by 1 bar: decision at bar t close executes for bar t+1 return.
    pos = (signals.shift(1).fillna(0.0) * leverage).clip(-leverage, leverage)
    bar_ret = df["close"].pct_change().fillna(0.0)
    previous_pos = pos.shift(1).fillna(0.0)

    long_pos = pos.clip(lower=0.0)
    short_pos = -pos.clip(upper=0.0)
    previous_long = previous_pos.clip(lower=0.0)
    previous_short = -previous_pos.clip(upper=0.0)

    # Splitting absolute exposure changes by side attributes entry, exit and reversal
    # costs to the trade direction that incurred them.
    long_turnover = (long_pos - previous_long).abs()
    short_turnover = (short_pos - previous_short).abs()
    cost_per_turnover = taker_fee + slippage
    long_trading_cost = long_turnover * cost_per_turnover
    short_trading_cost = short_turnover * cost_per_turnover

    funding_rate = df["funding_rate"].fillna(0.0)
    long_gross_pnl = long_pos * bar_ret
    short_gross_pnl = -short_pos * bar_ret
    long_funding_cost = long_pos * funding_rate
    short_funding_cost = -short_pos * funding_rate
    long_net_pnl = long_gross_pnl - long_trading_cost - long_funding_cost
    short_net_pnl = short_gross_pnl - short_trading_cost - short_funding_cost
    net_ret = long_net_pnl + short_net_pnl

    # Equity curve with liquidation kill-switch.
    equity = np.ones(len(net_ret), dtype=float)
    liquidated = False
    for i in range(1, len(net_ret)):
        if liquidated:
            equity[i] = 0.0
            continue
        equity[i] = equity[i - 1] * (1.0 + net_ret.iloc[i])
        if equity[i] <= 0.10:  # 90% drawdown = forced perp liquidation
            equity[i] = 0.0
            liquidated = True

    eq_series = pd.Series(equity, index=df.index)
    running_max = eq_series.cummax().replace(0.0, np.nan)
    drawdown = (eq_series - running_max) / running_max
    max_dd = float(drawdown.min() * 100.0) if not drawdown.isna().all() else -100.0
    total_ret = float((eq_series.iloc[-1] - 1.0) * 100.0)

    # Annualized Sharpe for 1h crypto bars (8760 hours/year).
    std = float(net_ret.std())
    sharpe = float((net_ret.mean() / std) * np.sqrt(8760)) if std > 1e-12 else 0.0

    gains = float(net_ret[net_ret > 0].sum())
    losses = float(abs(net_ret[net_ret < 0].sum()))
    profit_factor = gains / losses if losses > 1e-12 else (99.0 if gains > 0 else 0.0)

    long_trades = _episode_pnls(long_pos, long_net_pnl)
    short_trades = _episode_pnls(short_pos, short_net_pnl)
    trade_pnls = long_trades + short_trades
    winning_trade_pnls = sorted((pnl for pnl in trade_pnls if pnl > 0.0), reverse=True)
    total_winning_trade_pnl = sum(winning_trade_pnls)
    top5_trade_pnl = sum(winning_trade_pnls[:5])
    top5_concentration = (
        100.0 * top5_trade_pnl / total_winning_trade_pnl
        if total_winning_trade_pnl > 1e-12
        else 0.0
    )

    return BacktestMetrics(
        split=split_name,
        total_return_pct=total_ret,
        sharpe_ratio=sharpe,
        max_drawdown_pct=max_dd,
        profit_factor=profit_factor,
        trade_count=len(trade_pnls),
        liquidated=liquidated,
        long_net_pnl_pct=float(long_net_pnl.sum() * 100.0),
        short_net_pnl_pct=float(short_net_pnl.sum() * 100.0),
        time_in_market_pct=float((pos.abs() > 1e-12).mean() * 100.0),
        top5_trade_pnl_pct=float(top5_trade_pnl * 100.0),
        top5_trade_concentration_pct=float(top5_concentration),
    )


def _walk_forward_windows(n: int) -> list[tuple[int, int, int, int]]:
    """Build four disjoint rolling validation windows over development data only."""
    development_end = n
    train_size = int(n * 0.50)
    validation_size = int(n * 0.125)
    step = int(n * 0.125)
    if min(train_size, validation_size, step) <= 0:
        return []

    windows = []
    max_start = development_end - train_size - validation_size
    for train_start in range(0, max_start + 1, step):
        train_end = train_start + train_size
        validation_end = train_end + validation_size
        windows.append((train_start, train_end, train_end, validation_end))
    return windows


def _period(df: pd.DataFrame, start: int, end: int) -> dict[str, str]:
    return {
        "start": pd.Timestamp(df.index[start]).isoformat(),
        "end": pd.Timestamp(df.index[end - 1]).isoformat(),
    }


def evaluate_strategy(
    strategy: BaseStrategy,
    df: pd.DataFrame,
    leverage: float = DEFAULT_LEVERAGE,
) -> dict:
    """Verify a strategy against a development-only DataFrame from the sealed loader."""
    _validate_leverage(leverage)
    verify_strategy_contract(strategy, df)
    signals = strategy.generate_signals(df.copy())

    n = len(df)
    # The loader removes the sealed 20% first. 75/25 of development data maps
    # to the original 60/20 proportions of the complete historical dataset.
    i_train = int(n * 0.75)
    i_val = n

    # Keep the development Train/Validation split and use its unleveraged Sharpe as
    # the gate for any request above 1x (2x remains the hard maximum).
    unleveraged_val_m = simulate_slice(
        df.iloc[i_train:i_val],
        signals.iloc[i_train:i_val],
        "validation",
        leverage=1.0,
    )
    if leverage > 1.0 and unleveraged_val_m.sharpe_ratio <= 0.0:
        raise ValueError(
            "Leverage above 1x is locked until unleveraged validation Sharpe is positive."
        )

    train_m = simulate_slice(df.iloc[:i_train], signals.iloc[:i_train], "train", leverage)
    val_m = (
        unleveraged_val_m
        if leverage == 1.0
        else simulate_slice(df.iloc[i_train:i_val], signals.iloc[i_train:i_val], "validation", leverage)
    )

    walk_forward = []
    for fold_number, (train_start, train_end, val_start, val_end) in enumerate(
        _walk_forward_windows(n), start=1
    ):
        fold_train = simulate_slice(
            df.iloc[train_start:train_end],
            signals.iloc[train_start:train_end],
            "train",
            leverage,
        )
        fold_val = simulate_slice(
            df.iloc[val_start:val_end],
            signals.iloc[val_start:val_end],
            "validation",
            leverage,
        )
        walk_forward.append(
            {
                "fold": fold_number,
                "train_period": _period(df, train_start, train_end),
                "validation_period": _period(df, val_start, val_end),
                "train": asdict(fold_train),
                "validation": asdict(fold_val),
            }
        )

    return {
        "strategy": strategy.name,
        "version": strategy.version,
        "leverage": leverage,
        "leverage_gate": {
            "unleveraged_validation_sharpe": unleveraged_val_m.sharpe_ratio,
            "max_leverage": MAX_LEVERAGE,
        },
        "splits": {
            "train": asdict(train_m),
            "validation": asdict(val_m),
        },
        "walk_forward": walk_forward,
    }


def evaluate_promotion_candidate(
    candidate: BaseStrategy,
    champion: BaseStrategy,
    df: pd.DataFrame,
    leverage: float = DEFAULT_LEVERAGE,
) -> dict:
    """Apply all locked promotion gates using development data only."""
    _validate_leverage(leverage)

    try:
        verify_strategy_contract(candidate, df)
    except Exception as exc:
        return {
            "promoted": False,
            "checks": {
                "strategy_contract": {"passed": False, "detail": str(exc)},
            },
            "rejection_reasons": [f"Strategy contract failed: {exc}"],
        }

    candidate_report = evaluate_strategy(candidate, df, leverage)
    champion_report = evaluate_strategy(champion, df, leverage)
    candidate_signals = candidate.generate_signals(df.copy())

    candidate_train = candidate_report["splits"]["train"]
    candidate_val = candidate_report["splits"]["validation"]
    champion_val = champion_report["splits"]["validation"]

    validation_window_trades = sum(
        fold["validation"]["trade_count"] for fold in candidate_report["walk_forward"]
    )
    fold_drawdowns = [
        fold["validation"]["max_drawdown_pct"] for fold in candidate_report["walk_forward"]
    ]
    worst_validation_drawdown = min(
        [candidate_val["max_drawdown_pct"], *fold_drawdowns]
    )

    n = len(df)
    i_train = int(n * 0.75)
    i_val = n
    stress_validation = simulate_slice(
        df.iloc[i_train:i_val],
        candidate_signals.iloc[i_train:i_val],
        "validation_2x_cost_stress",
        leverage=leverage,
        taker_fee=DEFAULT_TAKER_FEE * STRESS_COST_MULTIPLIER,
        slippage=DEFAULT_SLIPPAGE * STRESS_COST_MULTIPLIER,
    )

    checks = {
        "strategy_contract": {"passed": True},
        "beats_champion_validation_sharpe": {
            "passed": candidate_val["sharpe_ratio"] > champion_val["sharpe_ratio"],
            "candidate": candidate_val["sharpe_ratio"],
            "champion": champion_val["sharpe_ratio"],
        },
        "positive_train_sharpe": {
            "passed": candidate_train["sharpe_ratio"] > 0.0,
            "train_sharpe": candidate_train["sharpe_ratio"],
        },
        "validation_max_drawdown": {
            "passed": worst_validation_drawdown > PROMOTION_MAX_VALIDATION_DRAWDOWN_PCT,
            "worst_validation_max_drawdown_pct": worst_validation_drawdown,
            "must_be_greater_than_pct": PROMOTION_MAX_VALIDATION_DRAWDOWN_PCT,
        },
        "validation_window_trade_count": {
            "passed": validation_window_trades >= PROMOTION_MIN_VALIDATION_WINDOW_TRADES,
            "trade_count": validation_window_trades,
            "minimum": PROMOTION_MIN_VALIDATION_WINDOW_TRADES,
        },
        "2x_fee_slippage_stress": {
            "passed": (
                stress_validation.sharpe_ratio > 0.0
                and stress_validation.total_return_pct > 0.0
            ),
            "fee_multiplier": STRESS_COST_MULTIPLIER,
            "validation_sharpe": stress_validation.sharpe_ratio,
            "validation_return_pct": stress_validation.total_return_pct,
        },
    }
    rejection_reasons = [
        name for name, result in checks.items() if not result["passed"]
    ]

    return {
        "promoted": not rejection_reasons,
        "candidate": candidate_report,
        "champion": {
            "strategy": champion_report["strategy"],
            "version": champion_report["version"],
            "validation": champion_val,
        },
        "checks": checks,
        "stress_validation": asdict(stress_validation),
        "rejection_reasons": rejection_reasons,
    }
