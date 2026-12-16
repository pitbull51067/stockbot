"""Run daily:  python -m stockbot.main            (posts the weekly report on Mondays)
Force report: python -m stockbot.main --weekly
No Discord:   python -m stockbot.main --weekly --no-post"""
import argparse
import datetime as dt
import time
import traceback

import numpy as np
import pandas as pd

from . import config as cfgmod
from . import (db, discord, events, features, model, news, patterns, report, social, tracker, universe)
from . import prices as prices_mod


def decide(row, pcfg, tone, fires):
    """Verdict rules: Invest / Watch / Skip."""
    passes = (row["p_beat"] >= pcfg["min_prob_beat"] and row["exp_excess"] >= pcfg["min_expected_excess"]
              and row["q10"] >= pcfg["max_downside_q10"])
    bad = [f for f in fires if f["shrunk5"] <= -pcfg["pattern_block"]]
    if passes and bad:
        return "Watch", "a learned negative pattern is active (" + bad[0]["kind"].replace("_", " ") + "), so held back"
    if passes and tone is not None and tone <= pcfg["news_block_threshold"]:
        return "Watch", f"recent news is clearly negative ({tone:+.2f}), so held back"
    if passes:
        return "Invest", None
    if row["exp_excess"] > 0 and row["p_beat"] >= 0.5:
        if row["q10"] < pcfg["max_downside_q10"]:
            return "Watch", f"bad-week risk too large ({row['q10'] * 100:.1f}%)"
        if row["p_beat"] < pcfg["min_prob_beat"]:
            return "Watch", "chance of beating the market not high enough"
        return "Watch", "expected edge too small"
    return "Skip", None


def run(cfg, force_weekly=False, post=True):
    t0 = time.time()
    horizon, long_h = cfg["horizon_days"], cfg.get("long_horizon_days", 20)
    pcfg, ecfg, patcfg = cfg["picks"], cfg["events"], cfg["patterns"]
    conn = db.connect(cfgmod.path(cfg, "db"))

    print("1/9 building stock universe...")
    uni = universe.build(cfg)
    tickers = uni["all"]
    print(f"  {len(tickers)} stocks")

    print("2/9 downloading prices...")
    px = prices_mod.download(tickers + ["SPY"], period=f"{cfg['history_years']}y")
    close = px["close"]
    as_of, spy = close.index[-1], close["SPY"]
    stocks = [t for t in close.columns if t != "SPY"]
    print(f"  data through {as_of.date()}")

    print("3/9 scoring past predictions...")
    print(f"  resolved {tracker.resolve(conn, close, spy, horizon)} predictions")

    print("4/9 syncing SEC filings + headlines (the pattern finder's raw material)...")
    try:
        cmap = events.load_cik_map(cfg)
    except Exception as e:
        print(f"  could not load SEC company list ({e}); filings skipped this run")
        cmap = {}
    print(f"  new SEC events: {events.sync_sec(conn, cfg, stocks, cmap)}")
    if ecfg.get("news_enabled", True):
        def _store(t, items):
            events.store_news(conn, t, (cmap.get(t) or (0, ""))[1], items)
        news.collect(stocks, cfg, use_finnhub=False, per_ticker_cb=_store)
        conn.commit()
    social_map = social.collect(stocks, cfg)
    for t, s in social_map.items():
        conn.execute("INSERT OR REPLACE INTO social(run_date,ticker,mentions,sentiment) VALUES(?,?,?,?)",
                     (as_of.date().isoformat(), t, s["mentions"], s["sentiment"]))
    conn.commit()

    print("5/9 finding patterns in how stocks reacted to past events...")
    ev = events.load_events(conn)
    table = patterns.build_table(ev, close[stocks], spy, patcfg["horizons"], patcfg["shrink_k"],
                                 patcfg["min_events"], patcfg["min_abs_t"])
    n_valid = int(table["validated"].sum()) if len(table) else 0
    print(f"  {len(ev):,} events analysed, {n_valid} validated patterns")

    print("6/9 building features + training models...")
    extras = events.build_event_features(ev, close.index, stocks, events.load_social(conn))
    feats = features.build(px, horizon, long_h, extras)
    preds, info = model.fit_predict(feats, horizon, as_of, cfg)
    calib = tracker.calibration_factor(conn, cfg)
    preds["exp_excess"] = preds["exp_excess"] * calib
    preds["exp_long"] = preds["exp_long"] * calib
    preds["score"] = preds["exp_excess"] + 0.25 * preds["q10"]
    preds = preds.sort_values("score", ascending=False)
    preds["entry_price"] = [float(close[t].iloc[-1]) for t in preds.index]
    print(f"  overconfidence check: predictions scaled to {info['slope']:.0%} of raw strength")

    print("7/9 checking fresh news/filings for the shortlist...")
    shortlist = preds.head(pcfg["shortlist_size"]).index.tolist()
    if cfg["secrets"].get("FINNHUB_API_KEY"):  # extra headline source for shortlisted stocks only
        def _store2(t, items):
            events.store_news(conn, t, (cmap.get(t) or (0, ""))[1], items)
        news.collect(shortlist, cfg, use_finnhub=True, per_ticker_cb=_store2)
        conn.commit()
    recent = {t: events.recent_for(conn, t, ecfg["news_lookback_days"]) for t in shortlist}
    fresh = {t: events.recent_for(conn, t, patcfg["recent_days"]) for t in shortlist}
    fires = patterns.firing(fresh, table, patcfg["recent_days"], patcfg["min_effect"])

    print("8/9 deciding verdicts + saving predictions...")
    verdicts, notes, tones = {}, {}, {}
    for t in shortlist:
        nt = [r["tone"] for r in recent[t] if r["source"] == "news"]
        tones[t] = float(np.mean(nt)) if nt else None
        verdicts[t], notes[t] = decide(preds.loc[t], pcfg, tones[t], fires.get(t, []))
    preds["verdict"] = [verdicts.get(t, "Unchecked") for t in preds.index]
    preds["note"] = [notes.get(t) for t in preds.index]
    picks = [(t, preds.loc[t]) for t in shortlist if verdicts[t] == "Invest"][: pcfg["max_picks"]]
    watch = [(t, preds.loc[t]) for t in shortlist if verdicts[t] == "Watch"][:3]

    weekly = force_weekly or dt.datetime.now(dt.timezone.utc).weekday() == 0
    wk = dt.date.today().isocalendar()
    week_key = f"{wk[0]}-W{wk[1]:02d}"
    # --weekly (the "Post the weekly report now" box) always re-sends; the automatic Monday run sends once per week
    already = (db.get_meta(conn, "last_weekly") == week_key) and not force_weekly
    pick_set = {t for t, _ in picks} if (weekly and not already) else set()
    to_log = list(dict.fromkeys(preds.head(pcfg["log_top_n"]).index.tolist() + shortlist))
    rows = [{"ticker": t, "horizon": horizon, "entry_price": preds.loc[t, "entry_price"],
             "exp_excess": float(preds.loc[t, "exp_excess"]), "p_beat": float(preds.loc[t, "p_beat"]),
             "q10": float(preds.loc[t, "q10"]), "q90": float(preds.loc[t, "q90"]),
             "exp_long": None if pd.isna(preds.loc[t, "exp_long"]) else float(preds.loc[t, "exp_long"]),
             "verdict": preds.loc[t, "verdict"], "is_pick": int(t in pick_set), "news_tone": tones.get(t),
             "patterns": "; ".join(f["kind"] for f in fires.get(t, [])) or None} for t in to_log]
    tracker.save_predictions(conn, as_of.date().isoformat(), rows)

    if weekly and not already:
        print("9/9 building weekly report...")
        tracker.save_patterns(conn, as_of.date().isoformat(), table)
        bt = None
        try:
            bt = model.backtest(feats, horizon, cfg["model"]["backtest_weeks"], pcfg["max_picks"])
        except Exception as e:
            print(f"  backtest skipped: {e}")
        ret5 = close / close.shift(horizon) - 1
        hist_bad = {t: float(ret5[t].quantile(0.05)) for t in shortlist if t in ret5.columns}
        spy_drift = float(np.clip((spy / spy.shift(horizon) - 1).mean(), 0, 0.005))
        counts = {s: conn.execute("SELECT COUNT(*) FROM events WHERE source=?", (s,)).fetchone()[0]
                  for s in ("sec", "news")}
        msg = report.weekly_message(
            week_of=dt.date.today().isoformat(), as_of=as_of.date().isoformat(), horizon=horizon,
            picks=picks, watch=watch, feats_latest=feats.xs(as_of, level="date"), recent_map=recent,
            fires_map=fires, social_map=social_map, hist_bad=hist_bad, board=tracker.scoreboard(conn),
            backtest=bt, info=info, calib_tbl=tracker.calibration_table(conn), calib=calib,
            discoveries=patterns.top_discoveries(table), mkt_drift=spy_drift, event_counts=counts,
            universe_counts={k: len(uni[k]) for k in ("all", "sp500", "screened", "extras")})
        if post:
            if discord.post(cfg["secrets"]["DISCORD_WEBHOOK_URL"], msg):
                db.set_meta(conn, "last_weekly", week_key)   # only remember it if Discord really got it
            else:
                print("The report was NOT sent to Discord (no webhook reached the bot). It is printed above.")
        else:
            print("\n" + msg)
    else:
        print("9/9 not a report day (or already posted this week); predictions saved.")
    print(f"done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", action="store_true", help="build/post the weekly report now")
    ap.add_argument("--no-post", action="store_true", help="print instead of posting to Discord")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = cfgmod.load(a.config)
    try:
        run(cfg, force_weekly=a.weekly, post=not a.no_post)
    except Exception:
        err = traceback.format_exc()
        print(err)
        try:
            if not a.no_post:
                discord.post(cfg["secrets"]["DISCORD_WEBHOOK_URL"], "⚠️ Stock bot run failed:\n```" + err[-1500:] + "```")
        finally:
            raise


if __name__ == "__main__":
    main()