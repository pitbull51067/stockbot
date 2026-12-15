"""Free headlines: Yahoo Finance RSS (no key) + Finnhub free tier (optional key)."""
import datetime as dt
import hashlib
import time

import feedparser
import requests

from . import sentiment

HEADERS = {"User-Agent": "Mozilla/5.0 (stockbot personal project)"}


def _yahoo(ticker):
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    items = []
    for e in feedparser.parse(r.content).entries:
        d = dt.date(*e.published_parsed[:3]) if getattr(e, "published_parsed", None) else dt.date.today()
        items.append({"headline": e.get("title", ""), "published": d, "source": "Yahoo"})
    return items


def _finnhub(ticker, key, start, end):
    r = requests.get("https://finnhub.io/api/v1/company-news",
                     params={"symbol": ticker, "from": start.isoformat(), "to": end.isoformat(), "token": key},
                     timeout=20)
    r.raise_for_status()
    return [{"headline": x.get("headline", ""),
             "published": dt.date.fromtimestamp(x.get("datetime", time.time())),
             "source": x.get("source", "Finnhub")} for x in r.json()]


def collect(tickers, cfg, use_finnhub=False, per_ticker_cb=None):
    """Returns {ticker: [items]} with VADER tone on each. Yahoo for everyone;
    Finnhub too when use_finnhub=True and a key is set."""
    ecfg = cfg["events"]
    key = cfg["secrets"].get("FINNHUB_API_KEY", "") if use_finnhub else ""
    today = dt.date.today()
    cutoff = today - dt.timedelta(days=ecfg["news_lookback_days"])
    out = {}
    for i, t in enumerate(tickers):
        items = []
        try:
            items += _yahoo(t)
        except Exception as e:
            if i < 3:
                print(f"  yahoo news failed for {t}: {e}")
        if key:
            try:
                items += _finnhub(t, key, cutoff, today)
                time.sleep(1.1)  # free tier: 60 calls/min
            except Exception as e:
                print(f"  finnhub failed for {t}: {e}")
        seen, clean = set(), []
        for it in items:
            h = it["headline"].strip()
            if not h or h.lower() in seen or it["published"] < cutoff:
                continue
            seen.add(h.lower())
            it["headline"] = h
            it["sentiment"] = sentiment.score(h)
            clean.append(it)
        clean.sort(key=lambda x: x["published"], reverse=True)
        out[t] = clean[: ecfg["news_per_ticker_max"]]
        if per_ticker_cb:
            per_ticker_cb(t, out[t])
        if (i + 1) % 100 == 0:
            print(f"  news: {i + 1}/{len(tickers)} stocks")
        time.sleep(ecfg.get("news_sleep_seconds", 0.2))
    return out


def headline_id(ticker, item):
    return hashlib.sha1(f"{ticker}|{item['headline']}|{item['published']}".encode()).hexdigest()[:16]
