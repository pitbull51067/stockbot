"""Offline tests for the daily-run fixes. Run: python tests/test_fixes.py

Yahoo, Wikipedia, the membership CSV, the SEC, news and Discord are all faked, and real network
connections are blocked. main.run() works on a temporary COPY of data/stockbot.db.
"""
import contextlib
import datetime as dt
import io
import json
import shutil
import socket
import sqlite3
import sys
import tempfile
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stockbot import config, discord, main, prices, universe  # noqa: E402


def _no_network(*args, **kwargs):
    raise AssertionError("a test tried to open a real network connection")


socket.socket.connect = _no_network
time.sleep = lambda *_: None

SNAPSHOT = json.loads((ROOT / "data" / "universe.json").read_text(encoding="utf-8"))
SP500, SCREENED = SNAPSHOT["sp500"], SNAPSHOT["screened"]
SECTOR_NAMES = list(universe.SECTOR_ETFS)
SESSION = prices.last_completed_session()
CALENDAR_DAYS = pd.bdate_range(end=SESSION, periods=1500)


def sessions_up_to(end):
    import exchange_calendars as xcals
    days = xcals.get_calendar("XNYS").sessions_in_range(end - pd.Timedelta(days=365 * 6), end)
    return pd.DatetimeIndex(days).tz_localize(None)


# ---------------- fake Yahoo prices ----------------
class FakeYahoo:
    """end: newest day in a long download. spy_end / recent_end override SPY / the 5-day request."""

    def __init__(self, end=SESSION, spy_end=None, recent_end=None):
        self.end, self.spy_end, self.recent_end = pd.Timestamp(end), spy_end, recent_end
        self.days = sessions_up_to(max(pd.Timestamp(x) for x in (end, recent_end or end, SESSION)))
        self.cache, self.periods = {}, []

    def _series(self, ticker):
        if ticker not in self.cache:
            rng = np.random.default_rng(zlib.crc32(ticker.encode()))
            close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(self.days))))
            self.cache[ticker] = (close, rng.lognormal(14, 0.3, len(self.days)))
        return self.cache[ticker]

    def download(self, tickers, period="5y", **kwargs):
        self.periods.append(period)
        rows = {"5d": 5, "6mo": 126}.get(period) or int(period[:-1]) * 252
        end = pd.Timestamp(self.recent_end) if period == "5d" and self.recent_end is not None else self.end
        stop = self.days.searchsorted(end, side="right")
        index = self.days[max(stop - rows, 0):stop]
        data = {}
        for ticker in tickers:
            close, volume = self._series(ticker)
            c, v = close[stop - len(index):stop].copy(), volume[stop - len(index):stop].copy()
            if ticker == "SPY" and self.spy_end is not None and period != "5d":
                c[index > pd.Timestamp(self.spy_end)] = np.nan
            data[("Close", ticker)], data[("Volume", ticker)] = c, v
            data[("High", ticker)], data[("Low", ticker)] = c * 1.01, c * 0.99
        frame = pd.DataFrame(data, index=index)
        frame.columns = pd.MultiIndex.from_tuples(frame.columns)
        return frame


# ---------------- fake web ----------------
class Response:
    def __init__(self, text="", payload=None):
        self.text, self.content, self.payload = text, text.encode(), payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def component_page(symbols):
    rows = "".join(f"<tr><td>{s.replace('-', '.')}</td><td>{SECTOR_NAMES[i % len(SECTOR_NAMES)]}</td></tr>"
                   for i, s in enumerate(symbols))
    return f"<table><tr><th>Symbol</th><th>GICS Sector</th></tr>{rows}</table>"


class FakeWeb:
    def __init__(self, membership_differences=0, wiki_down=False):
        self.differences, self.wiki_down = membership_differences, wiki_down
        self.unexpected = []

    def membership_csv(self):
        latest = list(SP500[self.differences:])
        dates = pd.date_range(end=SESSION - pd.Timedelta(days=30), periods=14, freq="180D")
        lines = ["date,tickers"]
        for i, day in enumerate(dates):
            members = latest if i == len(dates) - 1 else SP500
            lines.append(f'{day.date()},"{",".join(members)}"')
        return "\n".join(lines)

    def get(self, url, *args, **kwargs):
        if "wikipedia.org" in url:
            if self.wiki_down:
                raise requests.ConnectionError("fake outage")
            if "500" in url:
                return Response(component_page(SP500))
            return Response(component_page(SCREENED + [f"ZZ{i}" for i in range(60)]))
        if url == universe.HISTORICAL_SP500_URL:
            return Response(self.membership_csv())
        if url.endswith("company_tickers.json"):
            return Response(payload={str(i): {"cik_str": i + 1, "ticker": t, "title": f"{t} Holdings"}
                                     for i, t in enumerate(SP500 + SCREENED)})
        if "data.sec.gov/submissions" in url:
            today = dt.date.today().isoformat()
            return Response(payload={"filings": {"recent": {
                "form": ["8-K"], "filingDate": [today], "items": ["2.02"],
                "accessionNumber": ["fake-" + url.rsplit("/", 1)[-1]]}, "files": []}})
        if "feeds.finance.yahoo.com" in url:
            ticker = url.split("s=")[1].split("&")[0]
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
            return Response(f"<rss><channel><item><title>{ticker} reports quarterly results</title>"
                            f"<pubDate>{stamp}</pubDate></item></channel></rss>")
        self.unexpected.append(url)
        raise requests.ConnectionError(f"unexpected URL in test: {url}")


@contextlib.contextmanager
def fakes(yahoo=None, web=None):
    web = web or FakeWeb()
    saved = sys.modules.get("yfinance"), requests.get, requests.post, discord.post
    sent = []
    sys.modules["yfinance"] = yahoo or FakeYahoo()
    requests.get, requests.post = web.get, _no_network
    discord.post = lambda webhook, text: sent.append((webhook, text)) or True
    try:
        yield sent
        assert not web.unexpected, f"unexpected URLs: {web.unexpected[:5]}"
    finally:
        sys.modules["yfinance"], requests.get, requests.post, discord.post = saved


def temp_config():
    folder = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "data" / "stockbot.db", folder / "stockbot.db")
    shutil.copy(ROOT / "data" / "universe.json", folder / "universe.json")
    cfg = config.load()
    cfg["paths"] = {"db": str(folder / "stockbot.db"), "universe": str(folder / "universe.json"),
                    "sp500_membership": str(folder / "sp500_membership.csv")}
    cfg["secrets"] = {key: "" for key in config.SECRET_KEYS}
    cfg["events"]["news_sleep_seconds"] = 0
    cfg["history_years"] = 3                  # shorter than production only to keep the test quick
    cfg["model"]["backtest_years"] = 1
    return cfg


# ---------------- tests ----------------
def test_universe_returns_sector_etfs():
    for web in (FakeWeb(), FakeWeb(wiki_down=True)):      # fresh page, then the cached-copy fallback
        cfg = temp_config()
        if web.wiki_down:
            snap = dict(SNAPSHOT, sectors={t: "Financials" for t in SP500})   # cache holds NAMES
            Path(cfg["paths"]["universe"]).write_text(json.dumps(snap), encoding="utf-8")
        with fakes(web=web):
            uni = universe.build(cfg, diagnostics=[])
        assert len(uni["sectors"]) == len(SP500)
        assert set(uni["sectors"].values()) <= set(universe.ALL_SECTOR_ETFS), set(uni["sectors"].values())
    assert set(uni["sectors"].values()) == {"XLF"}


def mismatch_warnings(cfg, differences):
    notes = []
    with fakes(web=FakeWeb(membership_differences=differences)):
        universe.build(cfg, diagnostics=notes)
    return sum("differ by" in note for note in notes)


def test_membership_mismatch_warning_is_limited():
    cfg = temp_config()
    assert mismatch_warnings(cfg, 3) == 1        # first time this week
    assert mismatch_warnings(cfg, 3) == 0        # same week: quiet
    assert mismatch_warnings(cfg, 60) == 1       # a big gap is always reported
    assert mismatch_warnings(cfg, 60) == 1


def fetch(yahoo):
    with fakes(yahoo=yahoo):
        return prices.download(["AAA", "BBB", "SPY"], min_rows=1, expected_session="2026-12-15",
                               required_tickers=["AAA", "BBB"])


def test_prices_current():
    px = fetch(FakeYahoo(end="2026-12-15"))
    assert px["meta"]["session_used"] == "2026-12-15" and not px["meta"]["warnings"]


def test_prices_recent_retry_fills_the_gap():
    yahoo = FakeYahoo(end="2026-12-14", recent_end="2026-12-15")
    px = fetch(yahoo)
    assert "5d" in yahoo.periods
    assert px["meta"]["session_used"] == "2026-12-15" and not px["meta"]["warnings"]
    assert px["close"].index.max() == pd.Timestamp("2026-12-15")
    assert px["close"].loc["2026-12-15"].notna().all()


def test_prices_one_session_behind_continues_with_warning():
    # SPY lags by one session even though the other tickers already have the new day
    px = fetch(FakeYahoo(end="2026-12-15", spy_end="2026-12-14", recent_end="2026-12-14"))
    meta = px["meta"]
    assert meta["expected_session"] == "2026-12-15" and meta["session_used"] == "2026-12-14"
    assert any("ONE session old" in w for w in meta["warnings"]), meta["warnings"]
    for name in ("close", "volume", "high", "low"):
        assert px[name].index.max() == pd.Timestamp("2026-12-14")
    assert meta["current_ticker_coverage"] == 1.0


def test_prices_two_sessions_behind_fails():
    try:
        fetch(FakeYahoo(end="2026-12-11"))
    except prices.PriceDataError as exc:
        assert "stale" in str(exc).lower() and "2026-12-11" in str(exc)
    else:
        raise AssertionError("two sessions behind must stop the run")


def run_bot(cfg, force_weekly, post=False, yahoo=None):
    """main.run with the clock set to a non-Monday evening. Returns (result, console text, Discord messages)."""
    run_day = SESSION.date()
    if run_day.weekday() == 0:
        run_day += dt.timedelta(days=1)
    now = dt.datetime.combine(run_day, dt.time(18, 0), main.ET)

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    real = main.dt
    main.dt = types.SimpleNamespace(datetime=Clock, date=dt.date, timedelta=dt.timedelta, timezone=dt.timezone)
    out = io.StringIO()
    try:
        with fakes(yahoo=yahoo) as sent, contextlib.redirect_stdout(out):
            result = main.run(cfg, force_weekly=force_weekly, post=post)
    except Exception:
        print(out.getvalue()[-3000:])
        raise
    finally:
        main.dt = real
    return result, out.getvalue(), sent


def rows(cfg, sql, *args):
    with contextlib.closing(sqlite3.connect(cfg["paths"]["db"])) as conn:
        return conn.execute(sql, args).fetchall()


def test_full_run_weekday():
    cfg = temp_config()
    before = rows(cfg, "SELECT COUNT(*) FROM predictions")[0][0]
    last_weekly = rows(cfg, "SELECT value FROM meta WHERE key='last_weekly'")
    result, text, sent = run_bot(cfg, force_weekly=False)
    assert sent == []                                        # post=False never calls Discord
    assert result["as_of"] == SESSION.date().isoformat() and result["predictions"] > 500
    assert "Sector ETF benchmark data was missing" not in text
    status = [line for line in text.splitlines() if " Ran " in line]
    assert len(status) == 1 and "prices as of" in status[0] and f"{result['predictions']} stocks" in status[0]
    assert "Weekly stock outlook" not in text
    assert rows(cfg, "SELECT COUNT(*) FROM predictions")[0][0] > before        # old rows kept, new added
    assert rows(cfg, "SELECT value FROM meta WHERE key='last_weekly'") == last_weekly
    benchmarks = {r[0] for r in rows(cfg, "SELECT DISTINCT benchmark_ticker FROM predictions WHERE run_date=?",
                                     result["as_of"])}
    assert benchmarks - {"SPY"}, "every stock still falls back to SPY"


def test_full_run_forced_weekly():
    cfg = temp_config()
    result, text, sent = run_bot(cfg, force_weekly=True)
    assert sent == []
    assert "Weekly stock outlook" in text and " Ran " in text
    assert "Multi-period walk-forward backtest failed" not in text
    assert rows(cfg, "SELECT COUNT(*) FROM paper_runs")[0][0] == 1


def test_status_goes_to_the_right_webhook():
    cfg = temp_config()
    cfg["secrets"]["DISCORD_WEBHOOK_URL"] = "main-hook"
    previous = prices.previous_session(SESSION)
    lagging = FakeYahoo(spy_end=previous, recent_end=previous)     # second run: one session behind
    for status_hook, expected, yahoo in (("status-hook", "status-hook", None), ("", "main-hook", lagging)):
        cfg["secrets"]["DISCORD_STATUS_WEBHOOK_URL"] = status_hook
        result, _, sent = run_bot(cfg, force_weekly=False, post=True, yahoo=yahoo)
        assert len(sent) == 1, [s[1][:60] for s in sent]
        hook, message = sent[0]
        assert hook == expected and "\n" not in message and " Ran " in message
    assert result["as_of"] == previous.date().isoformat()
    assert message.startswith("⚠️") and "ONE session old" in message


def test_status_line_format():
    day = dt.date(2026, 12, 16)
    assert main.status_line(day, day, 566, []) == "✅ Ran Wed Dec 16 · prices as of Dec 16 · 566 stocks · 0 warnings"
    two = main.status_line(day, dt.date(2026, 12, 15), 566, ["a\nb", "c"])
    assert two == "⚠️ Ran Wed Dec 16 · prices as of Dec 15 · 566 stocks · 2 warnings: a b; c"
    assert len(main.status_line(day, day, 1, ["x" * 5000])) <= 1900


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        started = dt.datetime.now()
        test()
        print(f"ok  {test.__name__}  ({(dt.datetime.now() - started).total_seconds():.0f}s)", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED")
