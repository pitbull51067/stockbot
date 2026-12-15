"""Builds the weekly Discord message."""
import numpy as np

from . import patterns as pat


def pct(x, signed=True):
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.0f}%"


def explain(f):
    why = []
    if f.get("cs_rank_ret_20d", 0.5) >= 0.8:
        why.append("strong 1-month momentum")
    elif f.get("cs_rank_ret_20d", 0.5) <= 0.2:
        why.append("beaten down over the last month (rebound setup)")
    if f.get("rsi_14", 50) < 30:
        why.append("oversold (RSI %.0f)" % f["rsi_14"])
    elif f.get("rsi_14", 50) > 70:
        why.append("overbought (RSI %.0f)" % f["rsi_14"])
    rv = f.get("rel_volume_5d", 1)
    if rv and rv > 1.5:
        why.append(f"trading {rv:.1f}x its normal volume (high participation)")
    elif rv and rv < 0.7:
        why.append("volume is light (less conviction)")
    if f.get("big_move_big_volume", 0) >= 1:
        why.append("recent big move came on heavy volume")
    if f.get("big_move_thin_volume", 0) >= 1:
        why.append("recent big move came on thin volume (less trustworthy)")
    if f.get("rel_ret_20d", 0) and f["rel_ret_20d"] > 0.05:
        why.append("beating the market over 1 month")
    if f.get("sec_offering_20d", 0) and f["sec_offering_20d"] > 0:
        why.append("recent stock-offering filing")
    return why[:4] or ["mixed signals; ranked on overall model score"]


def format_pick(rank, t, row, f, recent, fires, soc, hist_bad, mkt_drift):
    total = row["exp_excess"] + mkt_drift
    lines = [f"**{rank}. {t}** — {row['verdict']}",
             f"Expected {pct(row['exp_excess'])} vs market (≈{pct(total)} total) | Chance to beat market "
             f"{pct(row['p_beat'], False)} | Bad week (10th pct) {pct(row['q10'])} | Good week (90th) {pct(row['q90'])}"]
    if row.get("exp_long") is not None and np.isfinite(row["exp_long"]):
        lines.append(f"Longer view (20 days): {pct(row['exp_long'])} vs market (rough)")
    if hist_bad is not None:
        lines.append(f"Its own worst-5% weeks over the last few years: {pct(hist_bad)}")
    lines.append("Why: " + "; ".join(explain(f)))
    news = [r for r in recent if r["source"] == "news"]
    sec = [r for r in recent if r["source"] == "sec"]
    if news:
        avg = np.mean([r["tone"] for r in news])
        tone = "positive" if avg > 0.15 else "negative" if avg < -0.15 else "neutral"
        lines.append(f"News (7d): {len(news)} relevant headline{'s' if len(news) != 1 else ''}, tone {tone} "
                     f"({avg:+.2f}). Latest: \"{news[0]['detail'][:110]}\"")
    else:
        lines.append("News (7d): nothing relevant found")
    if sec:
        kinds = ", ".join(sorted({r["kind"].replace("_", " ") for r in sec}))
        lines.append(f"SEC filings (7d): {kinds}")
    for p in fires[:2]:
        lines.append("🔎 Learned pattern active: " + pat.describe(p))
    if soc:
        s = soc.get("sentiment")
        lines.append(f"Reddit: {soc['mentions']} mentions" + (f", tone {s:+.2f}" if s is not None else ""))
    if row.get("note"):
        lines.append("⚠️ " + row["note"])
    return "\n".join(lines)


def confidence(bt, info):
    if bt is None:
        return "UNKNOWN", "Not enough history for a backtest yet."
    corr = (info or {}).get("holdout_corr") or 0.0
    good = (bt["avg_pick_excess"] > 0.003 and bt["beat_weeks"] / max(bt["weeks"], 1) >= 0.66 and corr >= 0.02)
    if good:
        return "MEDIUM", "Backtest picks beat the market in most test weeks and the model shows some skill on held-out days. Still unproven live."
    return "LOW", ("In the backtest the top picks did not clearly beat the market. Treat these as experimental; "
                   "the live scoreboard over the coming weeks is the real test.")


def weekly_message(week_of, as_of, horizon, picks, watch, feats_latest, recent_map, fires_map, social_map,
                   hist_bad, board, backtest, info, calib_tbl, calib, discoveries, universe_counts,
                   mkt_drift, event_counts):
    conf, conf_txt = confidence(backtest, info)
    out = [f"📈 **Weekly stock outlook — week of {week_of}**",
           f"Data as of {as_of} close · {horizon}-trading-day horizon · scanned {universe_counts['all']} stocks "
           f"({universe_counts['sp500']} S&P 500, {universe_counts['screened']} lesser-known active, "
           f"{universe_counts['extras']} extras)",
           f"**Confidence: {conf}.** {conf_txt}"]
    if picks:
        out.append("**Top picks (cleared all risk checks):**")
        for i, (t, row) in enumerate(picks, 1):
            out.append(format_pick(i, t, row, feats_latest.loc[t].to_dict(), recent_map.get(t, []),
                                   fires_map.get(t, []), social_map.get(t), hist_bad.get(t), mkt_drift))
    else:
        out.append("**No stock cleared the bar this week. Sitting out is a valid call.**")
    if watch:
        w = ["**On the watchlist (positive outlook but something held them back):**"]
        for t, row in watch:
            w.append(f"• **{t}** expected {pct(row['exp_excess'])} vs market, chance to beat "
                     f"{pct(row['p_beat'], False)}, bad week {pct(row['q10'])}" +
                     (f" — {row['note']}" if row.get("note") else ""))
        out.append("\n".join(w))
    if discoveries:
        d = ["**Patterns the bot has learned from history (validated in both halves of the data):**"]
        d += [f"• {pat.describe(p)}" for p in discoveries]
        out.append("\n".join(d))
    else:
        out.append("**Patterns:** none strong enough to trust yet (needs many cases that hold in both old and new data).")
    sb = ["**Track record**"]
    if board:
        sb.append(f"Last {board['n']} resolved picks: {pct(board['beat_rate'], False)} beat the market, "
                  f"avg {pct(board['avg_excess'])} vs market (predicted {pct(board['avg_pred_excess'])}); "
                  f"{pct(board['gain_rate'], False)} simply went up. Best {pct(board['best'])}, worst {pct(board['worst'])}.")
        if calib < 0.999:
            sb.append(f"Past picks under-delivered, so expectations were scaled to {calib:.0%} of the model's output.")
    else:
        sb.append("No resolved picks yet; the live scoreboard fills in as weeks pass.")
    if calib_tbl is not None and len(calib_tbl):
        sb.append("Does its stated chance come true? " + " · ".join(
            f"said {r.predicted * 100:.0f}% → actual {r.actual * 100:.0f}% (n={int(r.n)})" for r in calib_tbl.itertuples()))
    if backtest:
        sb.append(f"Backtest (weeks the model never saw): top-5 picks averaged {pct(backtest['avg_pick_excess'])}/week "
                  f"vs market; {pct(backtest['hit_rate'], False)} of picks beat the market; beat it in "
                  f"{backtest['beat_weeks']}/{backtest['weeks']} weeks.")
    if info.get("holdout_corr") is not None:
        sb.append(f"Overconfidence check: predictions scaled to {info['slope']:.0%} of raw strength "
                  f"(holdout correlation {info['holdout_corr']:+.3f}; near 0 means little real skill).")
    sb.append(f"Data in memory: {event_counts['sec']:,} SEC events, {event_counts['news']:,} headlines logged.")
    out.append("\n".join(sb))
    out.append("_Research tool, not financial advice. Models are often wrong; never risk money you can't afford to lose._")
    return "\n\n".join(out)
