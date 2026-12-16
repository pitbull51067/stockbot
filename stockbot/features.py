"""Technical and event features with point-in-time, sector-relative training labels."""
import numpy as np
import pandas as pd

BASE_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "rsi_14",
    "dist_ma50", "dist_ma200", "drawdown_60d", "range_5d",
    "rel_ret_5d", "rel_ret_20d", "market_rel_ret_5d", "market_rel_ret_20d",
    "rel_volume", "rel_volume_5d", "dollar_vol_log", "move_x_volume",
    "big_move_big_volume", "big_move_thin_volume",
    "cs_rank_ret_20d", "cs_rank_rel_volume", "cs_rank_vol_20d",
]
EVENT_FEATURES = [
    "sec_any_3d", "sec_earnings_5d", "sec_neg_10d", "sec_offering_20d", "sec_activist_30d",
    "sec_exec_change_10d", "days_since_earnings", "news_n_7d", "news_tone_3d", "news_tone_7d",
    "news_neg_share_7d", "news_downgrade_5d", "news_upgrade_5d", "news_legal_5d",
]
FEATURES = BASE_FEATURES + EVENT_FEATURES


def _pct(df, n):
    return df / df.shift(n) - 1


def _stack(df, name):
    try:
        series = df.stack(future_stack=True)
    except TypeError:
        series = df.stack(dropna=False)
    series.name = name
    return series


def _rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rsi = 100 - 100 / (1 + up / down.replace(0, np.nan))
    return rsi.where(down != 0, 100.0)


def _benchmark_returns(close, stock_columns, sector_map, market, horizon):
    """Return a stock-column frame of its sector ETF return, falling back to SPY."""
    market_returns = _pct(close[market], horizon) if market in close.columns else pd.Series(0.0, index=close.index)
    output = pd.DataFrame(index=close.index, columns=stock_columns, dtype=float)
    lookup = {}
    for ticker in stock_columns:
        etf = sector_map.get(ticker, market)
        if etf not in close.columns:
            etf = market
        lookup[ticker] = etf
    for etf in sorted(set(lookup.values())):
        subset = [ticker for ticker, benchmark in lookup.items() if benchmark == etf]
        returns = _pct(close[etf], horizon) if etf in close.columns else market_returns
        output.loc[:, subset] = returns.to_numpy()[:, None]
    return output, lookup


def _forward_benchmark_returns(close, stock_columns, sector_map, market, horizon):
    """Return future sector ETF returns aligned to each stock's prediction date."""
    market_returns = close[market].shift(-horizon) / close[market] - 1 if market in close.columns else pd.Series(0.0, index=close.index)
    output = pd.DataFrame(index=close.index, columns=stock_columns, dtype=float)
    for ticker in stock_columns:
        benchmark = sector_map.get(ticker, market)
        if benchmark not in close.columns:
            benchmark = market
        returns = (
            close[benchmark].shift(-horizon) / close[benchmark] - 1
            if benchmark in close.columns else market_returns
        )
        output[ticker] = returns
    return output


def build(prices, horizon, long_horizon=60, extras=None, market="SPY", sectors=None, pit_membership=None):
    close_all = prices["close"]
    stock_columns = [c for c in close_all.columns if c != market and not str(c).startswith("XL")]
    close = close_all[stock_columns]
    volume = prices["volume"].reindex(index=close.index, columns=close.columns)
    high = prices["high"].reindex(index=close.index, columns=close.columns)
    low = prices["low"].reindex(index=close.index, columns=close.columns)
    if pit_membership is None:
        raise ValueError("Point-in-time S&P membership is required; refusing to train on today's list as historical data.")
    members = pit_membership.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    spy = close_all[market] if market in close_all.columns else close_all.mean(axis=1)

    ret1 = _pct(close, 1)
    vol20 = ret1.rolling(20).std()
    relative_volume = volume / volume.rolling(20).mean().replace(0, np.nan)
    ret5, ret20 = _pct(close, 5), _pct(close, 20)
    ret60 = _pct(close, 60)
    spy5, spy20 = _pct(spy, 5), _pct(spy, 20)
    spy_vol = _pct(spy, 1).rolling(20).std()
    big = ret1.abs() > 2 * vol20

    sector_map = sectors or {}
    bench5, benchmark_by_ticker = _benchmark_returns(close_all, stock_columns, sector_map, market, 5)
    bench20, _ = _benchmark_returns(close_all, stock_columns, sector_map, market, 20)
    stock_fwd = close.shift(-horizon) / close - 1
    bench_fwd = _forward_benchmark_returns(close_all, stock_columns, sector_map, market, horizon)
    stock_fwd_long = close.shift(-long_horizon) / close - 1
    bench_fwd_long = _forward_benchmark_returns(close_all, stock_columns, sector_map, market, long_horizon)
    target = stock_fwd - bench_fwd
    target_long = stock_fwd_long - bench_fwd_long

    # All cross-sectional features/labels use only companies actually in the index
    # on that date, not the current survivors projected backwards.
    cross_rank = lambda frame: frame.where(members).rank(axis=1, pct=True)
    features = {
        "ret_1d": ret1,
        "ret_5d": ret5,
        "ret_20d": ret20,
        "ret_60d": ret60,
        "vol_20d": vol20,
        "rsi_14": _rsi(close),
        "dist_ma50": close / close.rolling(50).mean() - 1,
        "dist_ma200": close / close.rolling(200, min_periods=150).mean() - 1,
        "drawdown_60d": close / close.rolling(60).max() - 1,
        "range_5d": ((high - low) / close).rolling(5).mean(),
        "rel_ret_5d": ret5 - bench5,
        "rel_ret_20d": ret20 - bench20,
        "market_rel_ret_5d": ret5.sub(spy5, axis=0),
        "market_rel_ret_20d": ret20.sub(spy20, axis=0),
        "rel_volume": relative_volume,
        "rel_volume_5d": relative_volume.rolling(5).mean(),
        "dollar_vol_log": np.log1p((close * volume).rolling(20).mean()),
        "move_x_volume": ret1 * relative_volume,
        "big_move_big_volume": (big & (relative_volume > 1.5)).astype(float),
        "big_move_thin_volume": (big & (relative_volume < 0.8)).astype(float),
        "cs_rank_ret_20d": cross_rank(ret20),
        "cs_rank_rel_volume": cross_rank(relative_volume),
        "cs_rank_vol_20d": cross_rank(vol20),
    }
    columns = {name: _stack(frame, name) for name, frame in features.items()}
    for name in EVENT_FEATURES:
        frame = (extras or {}).get(name)
        if frame is None:
            frame = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        columns[name] = _stack(frame.reindex(index=close.index, columns=close.columns), name)

    target_rank = target.where(members).rank(axis=1, pct=True)
    target_long_rank = target_long.where(members).rank(axis=1, pct=True)
    columns["target"] = _stack(target, "target")
    columns["target_abs"] = _stack(target, "target_abs")  # legacy alias; now sector-relative risk
    columns["target_long"] = _stack(target_long, "target_long")
    columns["target_rank"] = _stack(target_rank, "target_rank")
    columns["target_long_rank"] = _stack(target_long_rank, "target_long_rank")

    out = pd.concat(list(columns.values()), axis=1)
    out.index.names = ["date", "ticker"]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["ret_20d", "vol_20d"])
    return out
