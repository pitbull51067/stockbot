"""Yahoo Finance daily prices plus explicit freshness/coverage checks."""
import datetime as dt
import time

import numpy as np
import pandas as pd

FIELDS = ["Close", "Volume", "High", "Low"]


class PriceDataError(RuntimeError):
    """The price feed is unusable or is missing the latest completed exchange session."""


def last_completed_session(now=None):
    """Return the most recent fully closed NYSE session, in naive date form."""
    import exchange_calendars as xcals

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    local_today = now.tz_convert("America/New_York").date()
    start = pd.Timestamp(local_today - dt.timedelta(days=20))
    end = pd.Timestamp(local_today)
    cal = xcals.get_calendar("XNYS")
    sessions = cal.sessions_in_range(start, end)
    completed = [s for s in sessions if cal.session_close(s) <= now]
    if not completed:
        raise PriceDataError("Could not determine the last completed NYSE trading session.")
    return pd.Timestamp(completed[-1]).tz_localize(None).normalize()


def _extract(df, field, part):
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = df.columns.get_level_values(0)
        if field in lvl0:
            return df[field]
        # yfinance has changed its column-level ordering in some releases.
        lvl1 = df.columns.get_level_values(1)
        if field in lvl1:
            return df.xs(field, axis=1, level=1)
        return pd.DataFrame()
    if field in df.columns:
        if len(part) == 1:
            return df[[field]].rename(columns={field: part[0]})
    return pd.DataFrame()


def download(tickers, period="5y", chunk=100, retries=3, min_rows=60,
             min_latest_coverage=0.90, expected_session=None, required_tickers=None):
    """Download prices and fail closed when SPY/current-universe data are stale.

    Returns close/volume/high/low plus a `meta` diagnostics dictionary.
    """
    import yfinance as yf

    tickers = sorted({str(t).upper() for t in tickers if t})
    if not tickers:
        raise PriceDataError("No tickers were provided for the price download.")
    expected = pd.Timestamp(expected_session).normalize() if expected_session is not None else last_completed_session()
    frames = {field: [] for field in FIELDS}
    failed_chunks = []
    successful_chunks = 0
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        df = None
        last_error = None
        for attempt in range(retries):
            try:
                df = yf.download(part, period=period, interval="1d", auto_adjust=True,
                                 progress=False, threads=True, group_by="column")
                if df is not None and not df.empty:
                    break
                last_error = "empty response"
            except Exception as exc:  # network hiccup / rate limit
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
        if df is None or df.empty:
            failed_chunks.append({"first_ticker": part[0], "count": len(part), "error": last_error or "empty response"})
            continue
        successful_chunks += 1
        for field in FIELDS:
            extracted = _extract(df, field, part)
            if not extracted.empty:
                frames[field].append(extracted)

    if not frames["Close"]:
        details = "; ".join(f"{x['first_ticker']} ({x['error']})" for x in failed_chunks[:5])
        raise PriceDataError(f"Yahoo returned no usable price data. Failed chunks: {details or 'unknown'}")

    raw = {}
    for field in FIELDS:
        raw[field] = pd.concat(frames[field], axis=1) if frames[field] else pd.DataFrame()
    close = raw["Close"].loc[:, lambda x: ~x.columns.duplicated()].copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close.sort_index()
    close = close.dropna(axis=1, thresh=min_rows).dropna(how="all")

    expected = pd.Timestamp(expected).tz_localize(None).normalize()
    close = close.loc[close.index <= expected]
    if close.empty or "SPY" not in close.columns:
        raise PriceDataError("Yahoo price response did not contain SPY. Skipping this run; no reliable market-data date is available.")

    def normalize_frame(frame):
        if frame.empty:
            return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        frame = frame.loc[:, lambda x: ~x.columns.duplicated()].copy()
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        frame = frame.sort_index()
        frame = frame.loc[frame.index <= expected]
        return frame.reindex(index=close.index, columns=close.columns)

    result = {
        "close": close,
        "volume": normalize_frame(raw["Volume"]),
        "high": normalize_frame(raw["High"]),
        "low": normalize_frame(raw["Low"]),
    }

    latest_spy = close["SPY"].dropna().index.max()
    if pd.isna(latest_spy) or pd.Timestamp(latest_spy).normalize() != expected:
        newest = "no valid SPY close" if pd.isna(latest_spy) else pd.Timestamp(latest_spy).date().isoformat()
        raise PriceDataError(
            f"Price data is stale: Yahoo's newest SPY close is {newest}, but the last completed NYSE session is "
            f"{expected.date().isoformat()}. Predictions were skipped."
        )

    required = sorted({str(t).upper() for t in (required_tickers or tickers) if t != "SPY"})
    up_to_date = [t for t in required if t in close.columns and close[t].dropna().index.max() == expected]
    stale = [t for t in required if t not in up_to_date]
    coverage = len(up_to_date) / max(len(required), 1)
    missing_entirely = sorted(set(tickers) - set(close.columns))
    meta = {
        "expected_session": expected.date().isoformat(),
        "latest_price_date": close.index.max().date().isoformat(),
        "requested_tickers": len(tickers),
        "downloaded_tickers": len(close.columns),
        "current_ticker_count": len(required),
        "current_ticker_fresh_count": len(up_to_date),
        "current_ticker_coverage": float(coverage),
        "stale_tickers": stale,
        "missing_tickers": missing_entirely,
        "failed_chunks": failed_chunks,
        "successful_chunks": successful_chunks,
        "warnings": [],
    }
    if coverage < min_latest_coverage:
        sample = ", ".join(stale[:12])
        raise PriceDataError(
            f"Price coverage is too low: only {coverage:.1%} of downloaded stock tickers have a close on "
            f"{expected.date().isoformat()} (required {min_latest_coverage:.0%}). Stale/missing examples: {sample}. "
            "Predictions were skipped."
        )
    if stale:
        meta["warnings"].append(
            f"{len(stale)} of {len(required)} current stock tickers lack a {expected.date().isoformat()} close; "
            f"examples: {', '.join(stale[:12])}."
        )
    if missing_entirely:
        meta["warnings"].append(
            f"{len(missing_entirely)} requested tickers had no usable price history; examples: "
            f"{', '.join(missing_entirely[:12])}."
        )
    if failed_chunks:
        meta["warnings"].append(
            f"{len(failed_chunks)} Yahoo download chunk(s) failed after retries; examples: "
            + "; ".join(x["first_ticker"] for x in failed_chunks[:8])
        )
    result["meta"] = meta
    return result
