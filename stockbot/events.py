"""Turns raw information into dated EVENTS the bot can learn from:
  - SEC EDGAR filings (free, years of history): earnings releases, exec changes, offerings, impairments...
  - News headlines: classified by type, tone, and whether they are really about the company.
Also builds the per-stock, per-day event features the model trains on."""
import datetime as dt
import re
import time

import numpy as np
import pandas as pd
import requests

from . import db

# ---------------- SEC EDGAR ----------------
ITEM_KINDS = {
    "1.01": "material_agreement", "1.02": "agreement_terminated", "1.03": "bankruptcy",
    "2.01": "acquisition_completed", "2.02": "earnings_release", "2.03": "new_debt",
    "2.04": "debt_acceleration", "2.05": "restructuring", "2.06": "impairment",
    "3.01": "delisting_notice", "3.02": "unregistered_sale", "4.01": "auditor_change",
    "4.02": "financials_non_reliance", "5.01": "control_change", "5.02": "exec_change",
    "5.07": "shareholder_vote", "7.01": "reg_fd", "8.01": "other_event",
}
FORM_KINDS = {"S-3": "offering", "S-3ASR": "offering", "S-1": "offering", "424B5": "offering",
              "424B4": "offering", "SC 13D": "activist_13d", "SC 13D/A": "activist_13d",
              "SCHEDULE 13D": "activist_13d", "SCHEDULE 13D/A": "activist_13d",
              "10-K": "periodic_report", "10-Q": "periodic_report"}
NEG_SEC = {"bankruptcy", "debt_acceleration", "restructuring", "impairment", "delisting_notice",
           "auditor_change", "financials_non_reliance"}


def _sec_headers(cfg):
    return {"User-Agent": cfg["events"]["sec_user_agent"], "Accept-Encoding": "gzip, deflate"}


def load_cik_map(cfg):
    """ticker -> (cik, company name). Also used to judge headline relevance."""
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=_sec_headers(cfg), timeout=30)
    r.raise_for_status()
    return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in r.json().values()}


def _sec_rows(block, start):
    forms, dates = block.get("form", []), block.get("filingDate", [])
    items, accs = block.get("items", []), block.get("accessionNumber", [])
    for i, (form, d) in enumerate(zip(forms, dates)):
        if d < start:
            continue
        acc = accs[i] if i < len(accs) else f"{form}{d}"
        if form in ("8-K", "8-K/A"):
            raw = items[i] if i < len(items) else ""
            for code in [c.strip() for c in str(raw).split(",") if c.strip()]:
                kind = ITEM_KINDS.get(code)
                if kind:
                    yield {"id": f"{acc}:{code}", "date": d, "kind": kind, "detail": f"8-K item {code}"}
        elif form in FORM_KINDS:
            yield {"id": f"{acc}:{form}", "date": d, "kind": FORM_KINDS[form], "detail": form}


def _fetch_sec(cik, start, cfg, full):
    base = "https://data.sec.gov/submissions/"
    h = _sec_headers(cfg)
    r = requests.get(f"{base}CIK{cik:010d}.json", headers=h, timeout=30)
    r.raise_for_status()
    data = r.json()
    rows = list(_sec_rows(data["filings"]["recent"], start))
    if full:  # older filings live in extra files
        for f in data["filings"].get("files", []):
            if f.get("filingTo", "9999") >= start:
                time.sleep(0.15)
                rr = requests.get(base + f["name"], headers=h, timeout=30)
                rr.raise_for_status()
                rows += list(_sec_rows(rr.json(), start))
    return rows


def sync_sec(conn, cfg, tickers, cmap):
    ecfg = cfg["events"]
    if not ecfg.get("sec_enabled", True) or not cmap:
        return 0
    if "your-email@example.com" in ecfg["sec_user_agent"]:
        print("  NOTE: set events.sec_user_agent in config.yaml to include YOUR email (SEC asks for it).")
    start = (dt.date.today() - dt.timedelta(days=365 * ecfg["sec_history_years"] + 30)).isoformat()
    added = 0
    todo = [t for t in tickers if t in cmap]
    first_time = sum(1 for t in todo if db.get_meta(conn, f"sec_done:{t}") is None)
    if first_time:
        print(f"  SEC: first-time history download for {first_time} stocks (a few minutes, one time only)")
    for i, t in enumerate(todo):
        cik = cmap[t][0]
        full = db.get_meta(conn, f"sec_done:{t}") is None
        try:
            rows = _fetch_sec(cik, start, cfg, full)
        except Exception as e:
            print(f"  SEC fetch failed for {t}: {e}")
            time.sleep(1)
            continue
        for r in rows:
            cur = conn.execute("INSERT OR IGNORE INTO events(id,ticker,date,source,kind,tone,relevant,detail) "
                               "VALUES(?,?,?,?,?,?,?,?)", (r["id"], t, r["date"], "sec", r["kind"], None, 1, r["detail"]))
            added += cur.rowcount
        if full:
            db.set_meta(conn, f"sec_done:{t}", "1", commit=False)
        if (i + 1) % 25 == 0:
            conn.commit()
        if (i + 1) % 100 == 0:
            print(f"  SEC: {i + 1}/{len(todo)} stocks")
        time.sleep(0.15)  # SEC allows ~10 requests/second
    conn.commit()
    return added


# ---------------- Headlines ----------------
KIND_PATTERNS = [
    ("downgrade", r"downgrad|cuts? (its )?price target|lowers? (its )?price target|price target (cut|lowered)"),
    ("upgrade", r"upgrad|raises? (its )?price target|price target (raised|hiked)|initiates? .{0,20}(buy|outperform|overweight)"),
    ("distress", r"bankrupt|chapter 11|going concern|default|delist|recall|halts?"),
    ("legal_regulatory", r"lawsuit|\bsues?\b|\bsued\b|probe|investigat|subpoena|antitrust|settle|class action|sec charges|fined?\b"),
    ("guidance", r"guidance|outlook|forecast|profit warning|warns"),
    ("earnings", r"earnings|\beps\b|quarterly results|\bq[1-4]\b|beats? estimates|misses? estimates|revenue"),
    ("mna", r"acquir|acquisition|merger|takeover|buyout|to buy\b|to be bought"),
    ("offering", r"public offering|share sale|prices? offering|convertible|raises \$"),
    ("capital_return", r"buyback|repurchase|dividend"),
    ("management", r"\bceo\b|\bcfo\b|resign|steps down|appoints|names new"),
    ("contract_product", r"contract|partnership|launch|unveil|approval|\bfda\b|awarded|wins "),
    ("opinion_noise", r"should you|is it a buy|a buy\?|overvalued|undervalued|bargain|stocks to buy|better buy|here's why|right now"),
]
KIND_RE = [(k, re.compile(p, re.I)) for k, p in KIND_PATTERNS]
_SUFFIX = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "holdings", "holding", "group",
           "the", "class", "a", "b", "limited", "trust", "technologies", "technology", "international"}


def classify(headline):
    for kind, rx in KIND_RE:
        if rx.search(headline):
            return kind
    return "general"


def _name_token(name):
    words = [w for w in re.sub(r"[^A-Za-z0-9 ]", " ", name or "").split() if w.lower() not in _SUFFIX]
    return words[0].lower() if words and len(words[0]) >= 4 else None


def is_relevant(ticker, name, headline):
    """Is this headline actually about this company (not a roundup that mentions it in passing)?"""
    if len(ticker) >= 3 and re.search(rf"\b{re.escape(ticker)}\b", headline):
        return True
    tok = _name_token(name)
    return bool(tok and tok in headline.lower())


def store_news(conn, ticker, name, items):
    from . import news as news_mod
    added = 0
    for it in items:
        cur = conn.execute(
            "INSERT OR IGNORE INTO events(id,ticker,date,source,kind,tone,relevant,detail) VALUES(?,?,?,?,?,?,?,?)",
            (news_mod.headline_id(ticker, it), ticker, it["published"].isoformat(), "news",
             classify(it["headline"]), it["sentiment"], int(is_relevant(ticker, name, it["headline"])),
             it["headline"][:240]))
        added += cur.rowcount
    return added


def recent_for(conn, ticker, days):
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    return conn.execute("SELECT date,source,kind,tone,detail FROM events WHERE ticker=? AND date>=? AND relevant=1 "
                        "ORDER BY date DESC", (ticker, since)).fetchall()


def load_events(conn):
    df = pd.read_sql_query("SELECT ticker,date,source,kind,tone,relevant FROM events", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_social(conn):
    df = pd.read_sql_query("SELECT run_date AS date, ticker, mentions, sentiment FROM social", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------- Model features from events ----------------
def build_event_features(ev, idx, tickers, social=None):
    """Per (day, stock) features from events. Events map to the first trading day on/after
    their date, so a feature never contains information from the future."""
    T, cols = len(idx), {t: i for i, t in enumerate(tickers)}

    def arr(sub, weights=None):
        a = np.zeros((T, len(tickers)))
        if sub is None or len(sub) == 0:
            return a
        pos = idx.searchsorted(pd.DatetimeIndex(sub["date"]), side="left")
        cj = sub["ticker"].map(cols).to_numpy(dtype=float)
        ok = (pos < T) & ~np.isnan(cj)
        w = np.ones(len(sub)) if weights is None else np.asarray(weights, dtype=float)
        np.add.at(a, (pos[ok], cj[ok].astype(int)), w[ok])
        return a

    def roll(a, win):
        return pd.DataFrame(a, index=idx, columns=tickers).rolling(win, min_periods=1).sum()

    def mask_before(df, start):
        df = df.copy()
        if start is None:
            df[:] = np.nan
        else:
            df.loc[df.index < start] = np.nan
        return df

    sec = ev[ev["source"] == "sec"]
    news = ev[(ev["source"] == "news") & (ev["relevant"] == 1)]
    F = {}
    F["sec_any_3d"] = roll(arr(sec[sec["kind"] != "periodic_report"]), 3)
    F["sec_earnings_5d"] = roll(arr(sec[sec["kind"] == "earnings_release"]), 5)
    F["sec_neg_10d"] = roll(arr(sec[sec["kind"].isin(NEG_SEC)]), 10)
    F["sec_offering_20d"] = roll(arr(sec[sec["kind"] == "offering"]), 20)
    F["sec_activist_30d"] = roll(arr(sec[sec["kind"] == "activist_13d"]), 30)
    F["sec_exec_change_10d"] = roll(arr(sec[sec["kind"] == "exec_change"]), 10)
    E = arr(sec[sec["kind"] == "earnings_release"])
    last = pd.DataFrame(np.where(E > 0, np.arange(T)[:, None], np.nan)).ffill().to_numpy()
    F["days_since_earnings"] = pd.DataFrame(np.clip(np.arange(T)[:, None] - last, 0, 120), index=idx, columns=tickers)

    nstart = news["date"].min() if len(news) else None
    tone = news["tone"].fillna(0).to_numpy()
    n3, n7 = roll(arr(news), 3), roll(arr(news), 7)
    t3, t7 = roll(arr(news, tone), 3), roll(arr(news, tone), 7)
    neg7 = roll(arr(news[news["tone"] < -0.15]), 7)
    F["news_n_7d"] = mask_before(n7, nstart)
    F["news_tone_3d"] = mask_before((t3 / n3.replace(0, np.nan)), nstart)
    F["news_tone_7d"] = mask_before((t7 / n7.replace(0, np.nan)), nstart)
    F["news_neg_share_7d"] = mask_before((neg7 / n7.replace(0, np.nan)), nstart)
    F["news_downgrade_5d"] = mask_before(roll(arr(news[news["kind"] == "downgrade"]), 5), nstart)
    F["news_upgrade_5d"] = mask_before(roll(arr(news[news["kind"] == "upgrade"]), 5), nstart)
    F["news_legal_5d"] = mask_before(roll(arr(news[news["kind"] == "legal_regulatory"]), 5), nstart)

    sstart = social["date"].min() if social is not None and len(social) else None
    if sstart is not None:
        m = social["mentions"].fillna(0).to_numpy()
        s = (social["sentiment"].fillna(0) * social["mentions"].fillna(0)).to_numpy()
        m3, s3 = roll(arr(social, m), 3), roll(arr(social, s), 3)
        F["social_mentions_3d"] = mask_before(m3, sstart)
        F["social_tone_3d"] = mask_before(s3 / m3.replace(0, np.nan), sstart)
    else:
        F["social_mentions_3d"] = mask_before(roll(arr(None), 3), None)
        F["social_tone_3d"] = mask_before(roll(arr(None), 3), None)
    return F
