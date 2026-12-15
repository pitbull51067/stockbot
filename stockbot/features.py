"""Turns prices/volume into model features, including 'who was trading' proxies
(relative volume, dollar volume, big-move-on-big-volume vs big-move-on-thin-volume)."""
import numpy as np
import pandas as pd

BASE_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "rsi_14",
    "dist_ma50", "dist_ma200", "drawdown_60d", "range_5d",
    "rel_ret_5d", "rel_ret_20d",
    "rel_volume", "rel_volume_5d", "dollar_vol_log", "move_x_volume",
    "big_move_big_volume", "big_move_thin_volume",
    "cs_rank_ret_20d", "cs_rank_rel_volume", "cs_rank_vol_20d",
]
EVENT_FEATURES = [
    "sec_any_3d", "sec_earnings_5d", "sec_neg_10d", "sec_offering_20d", "sec_activist_30d",
    "sec_exec_change_10d", "days_since_earnings", "news_n_7d", "news_tone_3d", "news_tone_7d",
    "news_neg_share_7d", "news_downgrade_5d", "news_upgrade_5d", "news_legal_5d",
    "social_mentions_3d", "social_tone_3d",
]
FEATURES = BASE_FEATURES + EVENT_FEATURES


def _pct(df, n):
    return df / df.shift(n) - 1


def _stack(df, name):
    try:
        s = df.stack(future_stack=True)
    except TypeError:
        s = df.stack(dropna=False)
    s.name = name
    return s


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return rsi.where(dn != 0, 100.0)


def build(prices, horizon, long_horizon=20, extras=None, market="SPY"):
    close = prices["close"]
    spy = close[market] if market in close.columns else close.mean(axis=1)
    c = close.drop(columns=[market], errors="ignore")
    v = prices["volume"].reindex_like(c)
    h = prices["high"].reindex_like(c)
    lo = prices["low"].reindex_like(c)

    ret1 = _pct(c, 1)
    vol20 = ret1.rolling(20).std()
    rel_vol = v / v.rolling(20).mean().replace(0, np.nan)
    ret5, ret20 = _pct(c, 5), _pct(c, 20)
    spy5, spy20 = _pct(spy, 5), _pct(spy, 20)
    spy_vol = _pct(spy, 1).rolling(20).std()
    big = ret1.abs() > 2 * vol20

    F = {
        "ret_1d": ret1, "ret_5d": ret5, "ret_20d": ret20, "ret_60d": _pct(c, 60),
        "vol_20d": vol20, "rsi_14": _rsi(c),
        "dist_ma50": c / c.rolling(50).mean() - 1,
        "dist_ma200": c / c.rolling(200, min_periods=150).mean() - 1,
        "drawdown_60d": c / c.rolling(60).max() - 1,
        "range_5d": ((h - lo) / c).rolling(5).mean(),
        "rel_ret_5d": ret5.sub(spy5, axis=0), "rel_ret_20d": ret20.sub(spy20, axis=0),
        "rel_volume": rel_vol, "rel_volume_5d": rel_vol.rolling(5).mean(),
        "dollar_vol_log": np.log1p((c * v).rolling(20).mean()),
        "move_x_volume": ret1 * rel_vol,
        "big_move_big_volume": (big & (rel_vol > 1.5)).astype(float),
        "big_move_thin_volume": (big & (rel_vol < 0.8)).astype(float),
        "cs_rank_ret_20d": ret20.rank(axis=1, pct=True),
        "cs_rank_rel_volume": rel_vol.rank(axis=1, pct=True),
        "cs_rank_vol_20d": vol20.rank(axis=1, pct=True),
    }
    cols = {}
    for k, df in F.items():
        cols[k] = _stack(df, k)
    for name in EVENT_FEATURES:  # news/filing features (NaN where we have no coverage)
        df = (extras or {}).get(name)
        df = df.reindex(index=c.index, columns=c.columns) if df is not None else pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        cols[name] = _stack(df, name)
    fwd = c.shift(-horizon) / c - 1
    cols["target_abs"] = _stack(fwd, "target_abs")
    # What we try to predict: return RELATIVE TO THE MARKET (so "everything bounces after a dip" can't fool it)
    cols["target"] = _stack(fwd.sub(spy.shift(-horizon) / spy - 1, axis=0), "target")
    cols["target_long"] = _stack((c.shift(-long_horizon) / c - 1).sub(spy.shift(-long_horizon) / spy - 1, axis=0), "target_long")

    out = pd.concat(cols.values(), axis=1)
    out.index.names = ["date", "ticker"]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["ret_20d", "vol_20d"])
    return out
