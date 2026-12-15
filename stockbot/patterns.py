"""The pattern finder. For every kind of event (SEC filing type, or headline type + tone) it measures
what stocks did AFTER it, relative to the market, at short (1d, 5d) and long (20d, 60d) horizons.

A pattern is only called 'validated' if it is statistically strong AND points the same way in both
the older and newer halves of history. This guards against flukes, which are common when you test many
event types."""
import datetime as dt

import numpy as np
import pandas as pd


def tone_bucket(source, tone):
    if source != "news" or tone is None or pd.isna(tone):
        return "n/a"
    return "negative" if tone < -0.15 else "positive" if tone > 0.15 else "neutral"


def build_table(events, close, spy, horizons, shrink_k=30, min_events=20, min_abs_t=2.5):
    ev = events[(events["source"] == "sec") | (events["relevant"] == 1)].copy()
    ev = ev[ev["ticker"].isin(close.columns)]
    if ev.empty:
        return pd.DataFrame()
    ev["tone_bucket"] = [tone_bucket(s, t) for s, t in zip(ev["source"], ev["tone"])]
    idx = close.index
    cols = {t: i for i, t in enumerate(close.columns)}
    V = close.to_numpy()
    S = spy.reindex(idx).to_numpy()
    ev["pos"] = idx.searchsorted(pd.DatetimeIndex(ev["date"]), side="left")
    ev["cj"] = ev["ticker"].map(cols)
    ev["tw"] = ev["ticker"] + ev["date"].dt.strftime("%G-%V")  # one vote per stock per week
    mid = ev["date"].median()
    rows = []
    for h in horizons:
        sub = ev[(ev["pos"] + h) < len(idx)].copy()
        if sub.empty:
            continue
        p, c = sub["pos"].to_numpy(), sub["cj"].to_numpy()
        sub["ex"] = V[p + h, c] / V[p, c] - S[p + h] / S[p]
        sub = sub[np.isfinite(sub["ex"])]
        sub["late"] = sub["date"] > mid
        for (src, kind, tb), g in sub.groupby(["source", "kind", "tone_bucket"]):
            n_eff = g["tw"].nunique()
            if n_eff < min_events:
                continue
            mean, sd = g["ex"].mean(), g["ex"].std()
            t = mean / (sd / np.sqrt(n_eff)) if sd and sd > 0 else 0.0
            e, l = g.loc[~g["late"], "ex"], g.loc[g["late"], "ex"]
            repl = bool(len(e) >= 10 and len(l) >= 10 and np.sign(e.mean()) == np.sign(l.mean()) == np.sign(mean))
            rows.append({"source": src, "kind": kind, "tone": tb, "horizon": h, "n": len(g), "n_eff": n_eff,
                         "mean": float(mean), "shrunk": float(mean * n_eff / (n_eff + shrink_k)),
                         "hit": float((g["ex"] > 0).mean()), "t": float(t), "replicates": int(repl),
                         "validated": int(repl and abs(t) >= min_abs_t)})
    return pd.DataFrame(rows)


def firing(conn_rows_by_ticker, table, recent_days, min_effect, short_h=5, long_h=20):
    """For each stock, which validated patterns match its fresh events?
    conn_rows_by_ticker: {ticker: [rows with source, kind, tone, detail]}"""
    out = {}
    if table is None or table.empty:
        return out
    look = {(r.source, r.kind, r.tone, r.horizon): r for r in table.itertuples() if r.validated}
    for t, rows in conn_rows_by_ticker.items():
        seen, hits = set(), []
        for r in rows:
            tb = tone_bucket(r["source"], r["tone"])
            key = (r["source"], r["kind"], tb)
            if key in seen:
                continue
            s = look.get(key + (short_h,))
            if s is None or abs(s.shrunk) < min_effect:
                continue
            seen.add(key)
            lg = look.get(key + (long_h,))
            hits.append({"source": r["source"], "kind": r["kind"], "tone": tb, "shrunk5": s.shrunk,
                         "mean5": s.mean, "hit5": s.hit, "n": s.n_eff,
                         "mean20": lg.mean if lg is not None else None, "detail": r["detail"]})
        if hits:
            out[t] = sorted(hits, key=lambda x: -abs(x["shrunk5"]))
    return out


def describe(p):
    """Plain-English one-liner for a pattern row/dict."""
    src = "SEC filing" if p["source"] == "sec" else f"{p['tone']} headlines"
    kind = p["kind"].replace("_", " ")
    fell = p["hit5"] < 0.5
    share = (1 - p["hit5"]) if fell else p["hit5"]
    long_txt = f", {p['mean20'] * 100:+.1f}% over 20d" if p.get("mean20") is not None else ""
    return (f"{src} '{kind}': {p['mean5'] * 100:+.1f}% vs market over 5d{long_txt}; "
            f"{'fell' if fell else 'rose'} {share * 100:.0f}% of the time (n={p['n']}, held in both halves of history)")


def top_discoveries(table, k=3, horizon=5):
    if table is None or table.empty:
        return []
    t = table[(table["validated"] == 1) & (table["horizon"] == horizon)]
    out = []
    long_map = {(r.source, r.kind, r.tone): r.mean for r in table[table["horizon"] == 20].itertuples()}
    for r in t.reindex(t["shrunk"].abs().sort_values(ascending=False).index).head(k).itertuples():
        out.append({"source": r.source, "kind": r.kind, "tone": r.tone, "mean5": r.mean, "hit5": r.hit,
                    "n": r.n_eff, "mean20": long_map.get((r.source, r.kind, r.tone)), "shrunk5": r.shrunk})
    return out
