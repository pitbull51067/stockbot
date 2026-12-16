"""Current universe plus historical point-in-time S&P 500 constituents."""
import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as cfgmod
from . import prices as prices_mod

WIKI = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
HISTORICAL_SP500_URL = (
    "https://raw.githubusercontent.com/thuningxu/sp500nq100/main/sp500_components_history.csv"
)
HISTORICAL_DATA_SOURCE = "https://github.com/thuningxu/sp500nq100"
HEADERS = {"User-Agent": "stockbot/1.0 (personal research project)"}

SECTOR_ETFS = {
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Information Technology": "XLK",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}
ALL_SECTOR_ETFS = sorted(set(SECTOR_ETFS.values()))


def normalize_symbol(value):
    return str(value).strip().upper().replace(".", "-")


def _wiki_components(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    for table in pd.read_html(io.StringIO(response.text)):
        columns = {str(c).strip().lower(): c for c in table.columns}
        ticker_col = next((columns[x] for x in ("symbol", "ticker symbol", "ticker") if x in columns), None)
        if ticker_col is None:
            continue
        symbols = table[ticker_col].astype(str).map(normalize_symbol)
        symbols = [s for s in symbols if s and s != "NAN"]
        if len(symbols) <= 50:
            continue
        sector_col = next((columns[x] for x in ("gics sector", "sector") if x in columns), None)
        sectors = {}
        if sector_col is not None:
            sectors = {
                normalize_symbol(row[ticker_col]): str(row[sector_col]).strip()
                for _, row in table.iterrows()
                if pd.notna(row[sector_col]) and str(row[sector_col]).strip() in SECTOR_ETFS
            }
        return sorted(set(symbols)), sectors
    raise ValueError(f"No S&P component table was found at {url}")


def _wiki_symbols(url):
    return _wiki_components(url)[0]


def _load_snapshot(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def load_membership_history(path, refresh=True, diagnostics=None):
    """Load a dated `date,tickers` snapshot file, downloading it on first use.

    The upstream dataset starts in 1996 and changes only when membership changes.
    A stale cached copy is still preferable to silently using today's constituents
    for every historical date.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached_ok = False
    if path.exists():
        try:
            cached = pd.read_csv(path)
            cached_ok = {c.lower() for c in cached.columns} >= {"date", "tickers"} and len(cached) > 10
        except Exception:
            cached_ok = False

    if refresh:
        try:
            response = requests.get(HISTORICAL_SP500_URL, headers=HEADERS, timeout=45)
            response.raise_for_status()
            candidate = pd.read_csv(io.BytesIO(response.content))
            if not {"date", "tickers"}.issubset({c.lower() for c in candidate.columns}) or len(candidate) < 10:
                raise ValueError("historical membership file has an unexpected format")
            date_col = next(c for c in candidate.columns if c.lower() == "date")
            tickers_col = next(c for c in candidate.columns if c.lower() == "tickers")
            candidate[date_col] = pd.to_datetime(candidate[date_col], errors="coerce")
            candidate = candidate.dropna(subset=[date_col]).sort_values(date_col)
            if not candidate[tickers_col].astype(str).str.contains(",").any():
                raise ValueError("historical membership rows do not contain ticker lists")
            response_content = response.content
            path.write_bytes(response_content)
            cached = candidate
            cached_ok = True
        except Exception as exc:
            if diagnostics is not None:
                diagnostics.append(f"Could not refresh historical S&P 500 membership ({exc}); using cached copy.")
            if not cached_ok:
                raise RuntimeError(
                    "Historical S&P 500 membership could not be downloaded and no valid cache exists. "
                    f"The bot will not run a survivorship-biased backtest. Source: {HISTORICAL_DATA_SOURCE}"
                ) from exc

    if not cached_ok:
        cached = pd.read_csv(path)
    date_col = next(c for c in cached.columns if c.lower() == "date")
    tickers_col = next(c for c in cached.columns if c.lower() == "tickers")
    cached[date_col] = pd.to_datetime(cached[date_col], errors="coerce").dt.normalize()
    cached = cached.dropna(subset=[date_col]).sort_values(date_col)
    snapshots = []
    for row in cached.itertuples(index=False, name=None):
        raw_date = row[list(cached.columns).index(date_col)]
        raw_tickers = row[list(cached.columns).index(tickers_col)]
        members = {normalize_symbol(x) for x in str(raw_tickers).split(",") if str(x).strip()}
        if 400 <= len(members) <= 550:
            snapshots.append((pd.Timestamp(raw_date), members))
    if len(snapshots) < 10:
        raise RuntimeError("Historical S&P 500 file did not contain enough valid membership snapshots.")
    # Collapse duplicate effective dates, keeping the final revision for that date.
    by_date = {}
    for date, members in snapshots:
        by_date[date] = members
    return [(date, by_date[date]) for date in sorted(by_date)]


def membership_frame(index, tickers, snapshots, current_members=None):
    """Build date x ticker membership booleans without future constituent leakage."""
    index = pd.DatetimeIndex(index).tz_localize(None).normalize()
    tickers = list(tickers)
    members = pd.DataFrame(False, index=index, columns=tickers, dtype=bool)
    dates = np.array([pd.Timestamp(d).to_datetime64() for d, _ in snapshots])
    member_sets = [m for _, m in snapshots]
    positions = np.searchsorted(dates, index.values, side="right") - 1
    for p in np.unique(positions):
        if p < 0:
            continue
        row_dates = index[positions == p]
        present = list(set(tickers).intersection(member_sets[int(p)]))
        if present:
            members.loc[row_dates, present] = True
    if current_members and len(index):
        # The latest Wikipedia constituent list is used only for the live row. All
        # earlier labels/ranks continue to use dated historical snapshots.
        live = list(set(tickers).intersection({normalize_symbol(x) for x in current_members}))
        members.loc[index[-1], :] = False
        if live:
            members.loc[index[-1], live] = True
    return members


def _run_screener(sc, exclude):
    pool = []
    for name in sc.get("pools", ["sp400", "sp600"]):
        try:
            pool += _wiki_symbols(WIKI[name])
        except Exception as exc:
            print(f"  could not load {name}: {exc}")
    pool = sorted(set(pool) - exclude)
    if not pool:
        raise RuntimeError("empty candidate pool")
    px = prices_mod.download(pool + ["SPY"], period="6mo", min_rows=40, min_latest_coverage=0.5)
    close, volume = px["close"].drop(columns=["SPY"], errors="ignore"), px["volume"].drop(columns=["SPY"], errors="ignore")
    dollar = (close * volume).tail(60).mean()
    last = close.ffill().iloc[-1]
    ok = (last >= sc.get("min_price", 5)) & (dollar >= sc.get("min_avg_dollar_volume", 2e7))
    ranked = dollar[ok].sort_values(ascending=False)
    return list(ranked.head(sc.get("pick_count", 60)).index)


def build(cfg, diagnostics=None):
    diagnostics = diagnostics if diagnostics is not None else []
    ucfg = cfg["universe"]
    snap_path = cfgmod.path(cfg, "universe")
    snap = _load_snapshot(snap_path)
    changed = False

    # Obtain a current ticker+sector list. The cached list is only a fallback for live picks.
    sp500, sectors = [], {}
    if ucfg.get("include_sp500", True):
        try:
            sp500, sectors = _wiki_components(WIKI["sp500"])
            snap["sp500"] = sp500
            snap["sectors"] = sectors
            changed = True
        except Exception as exc:
            diagnostics.append(f"Could not refresh current S&P 500 list ({exc}); using cached list.")
            sp500 = [normalize_symbol(t) for t in snap.get("sp500", [])]
            sectors = snap.get("sectors", {})
            if not sp500:
                raise RuntimeError("Could not load the current S&P 500 list and no cached list exists.") from exc

    extras = [normalize_symbol(t) for t in ucfg.get("extras", [])]
    screened = snap.get("screened", [])
    sc = ucfg.get("screener", {})
    if sc.get("enabled", True):
        created = snap.get("screened_on")
        stale = True
        if created and screened:
            age = (dt.date.today() - dt.date.fromisoformat(created)).days
            stale = age >= sc.get("refresh_days", 90)
        if stale:
            try:
                screened = _run_screener(sc, set(sp500) | set(extras))
                snap["screened"] = screened
                snap["screened_on"] = dt.date.today().isoformat()
                changed = True
                print(f"  screener picked {len(screened)} lesser-known active stocks (list frozen until refresh)")
            except Exception as exc:
                diagnostics.append(f"Screener refresh failed ({exc}); retaining {len(screened)} previous names.")
    else:
        screened = []

    if changed:
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text(json.dumps(snap, indent=1), encoding="utf-8")

    all_current = sorted(set(sp500) | set(extras) | set(screened))
    history_path = cfgmod.path(cfg, "sp500_membership")
    snapshots = load_membership_history(history_path, refresh=True, diagnostics=diagnostics)
    start_date = pd.Timestamp.today().normalize() - pd.Timedelta(days=365.25 * (cfg.get("history_years", 5) + 1))
    historical_names = set()
    state_before_window = [members for date, members in snapshots if date <= start_date]
    if state_before_window:
        historical_names.update(state_before_window[-1])
    for date, members in snapshots:
        if date >= start_date:
            historical_names.update(members)
    price_tickers = sorted(historical_names | set(all_current))

    latest_members = snapshots[-1][1]
    difference = latest_members.symmetric_difference(set(sp500))
    year, week, _ = dt.date.today().isocalendar()
    week_key = f"{year}-W{week:02d}"
    # a large gap is always reported; a small, expected one only once a week
    if difference and (len(difference) > 40 or snap.get("mismatch_warned_week") != week_key):
        diagnostics.append(
            f"Historical membership feed and current Wikipedia list differ by {len(difference)} symbols; "
            f"examples: {', '.join(sorted(difference)[:8])}. Live membership uses Wikipedia; past dates use the feed."
        )
        snap["mismatch_warned_week"] = week_key
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    return {
        "sp500": sp500,
        "extras": extras,
        "screened": screened,
        "all": all_current,
        "price_tickers": price_tickers,
        # main.py and features.py need the benchmark ETF ("XLF"), not the sector name ("Financials")
        "sectors": {normalize_symbol(k): SECTOR_ETFS[v] for k, v in sectors.items() if v in SECTOR_ETFS},
        "membership_snapshots": snapshots,
        "membership_path": str(history_path),
    }
