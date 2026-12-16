"""Free headlines: Yahoo Finance RSS (no key) and optional Finnhub."""
import datetime as dt
import hashlib
import time

import requests

from . import sentiment

HEADERS = {"User-Agent": "Mozilla/5.0 (stockbot personal research project)"}


def _yahoo(ticker):
    import feedparser

    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()
    items = []
    for entry in feedparser.parse(response.content).entries:
        published = dt.date(*entry.published_parsed[:3]) if getattr(entry, "published_parsed", None) else dt.date.today()
        items.append({"headline": entry.get("title", ""), "published": published, "source": "Yahoo"})
    return items


def _finnhub(ticker, key, start, end):
    response = requests.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": ticker, "from": start.isoformat(), "to": end.isoformat(), "token": key},
        timeout=20,
    )
    response.raise_for_status()
    return [{"headline": item.get("headline", ""),
             "published": dt.date.fromtimestamp(item.get("datetime", time.time())),
             "source": item.get("source", "Finnhub")} for item in response.json()]


def collect(tickers, cfg, use_finnhub=False, per_ticker_cb=None, diagnostics=None):
    """Fetch headlines and record individual source failures for the Discord report."""
    diagnostics = diagnostics if diagnostics is not None else []
    event_cfg = cfg["events"]
    key = cfg["secrets"].get("FINNHUB_API_KEY", "") if use_finnhub else ""
    today = dt.date.today()
    cutoff = today - dt.timedelta(days=event_cfg["news_lookback_days"])
    output = {}
    yahoo_failures, finnhub_failures = [], []
    for index, ticker in enumerate(tickers):
        items = []
        try:
            items.extend(_yahoo(ticker))
        except Exception as exc:
            yahoo_failures.append((ticker, f"{type(exc).__name__}: {exc}"))
        if key:
            try:
                items.extend(_finnhub(ticker, key, cutoff, today))
                time.sleep(1.1)
            except Exception as exc:
                finnhub_failures.append((ticker, f"{type(exc).__name__}: {exc}"))
        seen, clean = set(), []
        for item in items:
            headline = item["headline"].strip()
            if not headline or headline.lower() in seen or item["published"] < cutoff:
                continue
            seen.add(headline.lower())
            item["headline"] = headline
            item["sentiment"] = sentiment.score(headline)
            clean.append(item)
        clean.sort(key=lambda item: item["published"], reverse=True)
        output[ticker] = clean[:event_cfg["news_per_ticker_max"]]
        if per_ticker_cb:
            per_ticker_cb(ticker, output[ticker])
        if (index + 1) % 100 == 0:
            print(f"  news: {index + 1}/{len(tickers)} stocks")
        time.sleep(event_cfg.get("news_sleep_seconds", 0.2))

    if yahoo_failures:
        sample = ", ".join(t for t, _ in yahoo_failures[:10])
        diagnostics.append(f"Yahoo headlines failed for {len(yahoo_failures)}/{len(tickers)} tickers; examples: {sample}.")
    if finnhub_failures:
        sample = ", ".join(t for t, _ in finnhub_failures[:10])
        diagnostics.append(f"Finnhub headlines failed for {len(finnhub_failures)}/{len(tickers)} tickers; examples: {sample}.")
    if yahoo_failures and len(yahoo_failures) == len(tickers):
        diagnostics.append("Yahoo returned no headlines for any requested ticker; news features are missing this run.")
    return output


def headline_id(ticker, item):
    return hashlib.sha1(f"{ticker}|{item['headline']}|{item['published']}".encode()).hexdigest()[:16]
