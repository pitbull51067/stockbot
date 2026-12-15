"""Builds the list of stocks: S&P 500 + your extras + a FROZEN screener list of
lesser-known, frequently traded mid/small caps."""
import datetime as dt
import io
import json

import pandas as pd
import requests

from . import config as cfgmod
from . import prices as prices_mod

WIKI = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
HEADERS = {"User-Agent": "stockbot/1.0 (personal research project)"}


def _wiki_symbols(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    for t in pd.read_html(io.StringIO(r.text)):
        for col in t.columns:
            if str(col).strip().lower() in ("symbol", "ticker symbol", "ticker"):
                syms = t[col].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
                syms = [s for s in syms if s and s != "NAN"]
                if len(syms) > 50:
                    return sorted(set(syms))
    raise ValueError(f"no symbol column found at {url}")


def _load_snapshot(path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {}


def build(cfg):
    ucfg = cfg["universe"]
    snap_path = cfgmod.path(cfg, "universe")
    snap = _load_snapshot(snap_path)
    changed = False

    # --- S&P 500 (refresh from Wikipedia, fall back to cached copy) ---
    sp500 = []
    if ucfg.get("include_sp500", True):
        try:
            sp500 = _wiki_symbols(WIKI["sp500"])
            snap["sp500"] = sp500
            changed = True
        except Exception as e:
            print(f"  could not refresh S&P 500 list ({e}); using cached copy")
            sp500 = snap.get("sp500") or list(ucfg["fallback_tickers"])

    extras = [t.upper() for t in ucfg.get("extras", [])]

    # --- Screener (frozen until refresh_days) ---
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
                print(f"  screener picked {len(screened)} lesser-known active stocks (list is now frozen)")
            except Exception as e:
                print(f"  screener failed ({e}); keeping previous list of {len(screened)}")
    else:
        screened = []

    if changed:
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text(json.dumps(snap, indent=1))

    allt = sorted(set(sp500) | set(extras) | set(screened))
    return {"sp500": sp500, "extras": extras, "screened": screened, "all": allt}


def _run_screener(sc, exclude):
    pool = []
    for name in sc.get("pools", ["sp400", "sp600"]):
        try:
            pool += _wiki_symbols(WIKI[name])
        except Exception as e:
            print(f"  could not load {name}: {e}")
    pool = sorted(set(pool) - exclude)
    if not pool:
        raise RuntimeError("empty candidate pool")
    px = prices_mod.download(pool, period="6mo", min_rows=40)
    close, vol = px["close"], px["volume"]
    dollar = (close * vol).tail(60).mean()
    last = close.ffill().iloc[-1]
    ok = (last >= sc.get("min_price", 5)) & (dollar >= sc.get("min_avg_dollar_volume", 2e7))
    ranked = dollar[ok].sort_values(ascending=False)
    return list(ranked.head(sc.get("pick_count", 60)).index)
