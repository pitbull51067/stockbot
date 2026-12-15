"""Free price/volume data from Yahoo Finance via yfinance."""
import datetime as dt
import time

import pandas as pd
import yfinance as yf

FIELDS = ["Close", "Volume", "High", "Low"]


def _extract(df, field, part):
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = df.columns.get_level_values(0)
        if field in lvl0:
            return df[field]
        return pd.DataFrame()
    if field in df.columns:  # flat columns = single ticker
        return df[[field]].rename(columns={field: part[0]})
    return pd.DataFrame()


def download(tickers, period="3y", chunk=100, retries=3, min_rows=60):
    tickers = sorted(set(tickers))
    frames = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        df = None
        for attempt in range(retries):
            try:
                df = yf.download(part, period=period, interval="1d", auto_adjust=True,
                                 progress=False, threads=True, group_by="column")
                if df is not None and not df.empty:
                    break
            except Exception as e:  # network hiccup / rate limit
                print(f"  download retry {attempt + 1} for chunk {i // chunk}: {e}")
            time.sleep(3 * (attempt + 1))
        if df is None or df.empty:
            print(f"  WARNING: no data for chunk starting at {part[0]}")
            continue
        for f in FIELDS:
            x = _extract(df, f, part)
            if not x.empty:
                frames[f].append(x)
    if not frames["Close"]:
        raise RuntimeError("Could not download any price data (Yahoo may be rate limiting).")
    out = {}
    for f in FIELDS:
        out[f.lower()] = pd.concat(frames[f], axis=1) if frames[f] else pd.DataFrame()
    close = out["close"]
    close = close.loc[:, ~close.columns.duplicated()]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.sort_index()
    close = close.dropna(axis=1, thresh=min_rows).dropna(how="all")
    # Drop a partial "today" bar if the market is not closed yet (before ~21:30 UTC).
    now = dt.datetime.now(dt.timezone.utc)
    if now.hour * 60 + now.minute < 21 * 60 + 30:
        close = close[close.index.date < now.date()]
    result = {"close": close}
    for f in ("volume", "high", "low"):
        d = out[f]
        d = d.loc[:, ~d.columns.duplicated()]
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        result[f] = d.reindex(index=close.index, columns=close.columns)
    skipped = sorted(set(tickers) - set(close.columns))
    if skipped:
        print(f"  skipped {len(skipped)} tickers with too little data: {skipped[:15]}{'...' if len(skipped) > 15 else ''}")
    return result
