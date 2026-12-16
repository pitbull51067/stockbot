"""Builds the weekly Discord report for the 20-day ranking strategy."""
import numpy as np

from . import patterns as pattern_tools


def pct(value, signed=True):
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.0f}%"


def explain(features):
    reasons = []
    if features.get("cs_rank_ret_20d", 0.5) >= 0.8:
        reasons.append("strong 1-month price momentum within the historical index members")
    elif features.get("cs_rank_ret_20d", 0.5) <= 0.2:
        reasons.append("weak 1-month momentum")
    if features.get("rsi_14", 50) < 30:
        reasons.append(f"oversold (RSI {features['rsi_14']:.0f})")
    elif features.get("rsi_14", 50) > 70:
        reasons.append(f"overbought (RSI {features['rsi_14']:.0f})")
    relative_volume = features.get("rel_volume_5d", 1)
    if np.isfinite(relative_volume) and relative_volume > 1.5:
        reasons.append(f"trading {relative_volume:.1f}x normal volume")
    elif np.isfinite(relative_volume) and relative_volume < 0.7:
        reasons.append("volume is light")
    if features.get("big_move_big_volume", 0) >= 1:
        reasons.append("recent large move came with heavy volume")
    if features.get("big_move_thin_volume", 0) >= 1:
        reasons.append("recent large move came with thin volume")
    if features.get("rel_ret_20d", 0) > 0.05:
        reasons.append("outperformed its sector ETF over the last month")
    if features.get("sec_offering_20d", 0) > 0:
        reasons.append("recent stock-offering filing")
    return reasons[:4] or ["mixed signals; ranked by the 20-day model"]


def format_pick(rank, ticker, row, feature_row, recent, fires, hist_bad=None):
    percentile = float(row["rank_pct"])
    top_fraction = max(0, 100 - percentile * 100)
    benchmark = row.get("benchmark_ticker", "SPY")
    lines = [
        f"**{rank}. {ticker}** — {row['verdict']}",
        f"20-day rank score: **{percentile * 100:.0f}th percentile** (approximately top {top_fraction:.0f}% of the model ranking universe) | "
        f"Chance to beat {benchmark}: {pct(row['p_beat'], False)}",
        f"20-day downside/upside range (10th/90th percentile vs {benchmark}): "
        f"{pct(row['q10'])} to {pct(row['q90'])}",
    ]
    rank_long = row.get("rank_long_pct")
    if rank_long is not None and np.isfinite(rank_long):
        lines.append(f"Longer 60-day rank: {rank_long * 100:.0f}th percentile")
    lines.append("Why: " + "; ".join(explain(feature_row)))

    news = [event for event in recent if event["source"] == "news"]
    sec = [event for event in recent if event["source"] == "sec"]
    if news:
        average_tone = np.mean([event["tone"] for event in news])
        tone_label = "positive" if average_tone > 0.15 else "negative" if average_tone < -0.15 else "neutral"
        lines.append(
            f"News (7d): {len(news)} relevant headline(s), {tone_label} tone ({average_tone:+.2f}). "
            f"Latest: \"{news[0]['detail'][:110]}\""
        )
    else:
        lines.append("News (7d): nothing relevant found")
    if sec:
        kinds = ", ".join(sorted({event["kind"].replace("_", " ") for event in sec}))
        lines.append(f"SEC filings (7d): {kinds}")
    for pattern in fires[:2]:
        lines.append("🔎 Learned pattern active: " + pattern_tools.describe(pattern))
    if row.get("note"):
        lines.append("⚠️ " + row["note"])
    return "\n".join(lines)


def confidence(backtest, info):
    if backtest is None:
        return "LOW", "Not enough point-in-time history for a multi-period walk-forward test."
    corr = (info or {}).get("holdout_corr")
    corr = 0.0 if corr is None or not np.isfinite(corr) else corr
    good = (
        backtest["avg_pick_excess"] > 0.003
        and backtest["beat_week_rate"] >= 0.60
        and corr >= 0.05
        and backtest["folds"] >= 3
    )
    if good:
        return "MEDIUM", "The top ranks beat their sector benchmarks in most walk-forward periods and the latest holdout shows some ranking skill. Still unproven live."
    return "LOW", "The model has not shown consistent ranking skill across unseen periods. Treat the list as experimental; sitting out is reasonable."


def weekly_message(week_of, as_of, horizon, picks, watch, feats_latest, recent_map, fires_map,
                   board, backtest, info, calib_table, portfolio, data_health, discoveries,
                   universe_counts, event_counts, price_meta):
    confidence_label, confidence_text = confidence(backtest, info)
    coverage = price_meta.get("current_ticker_coverage", 0.0)
    fresh_count = price_meta.get("current_ticker_fresh_count", 0)
    current_count = price_meta.get("current_ticker_count", 0)
    output = [
        f"📈 **Weekly stock outlook — week of {week_of}**",
        f"Data as of {as_of} close · {horizon}-trading-day ranking horizon · scanned {universe_counts['all']} current tickers "
        f"({universe_counts['sp500']} S&P 500, {universe_counts['screened']} screened, {universe_counts['extras']} extras)",
        f"**Confidence: {confidence_label}.** {confidence_text}",
    ]
    if picks:
        output.append("**Top picks (ranked on 20-trading-day sector-relative performance):**")
        for index, (ticker, row) in enumerate(picks, start=1):
            feature_row = feats_latest.loc[ticker].to_dict()
            output.append(format_pick(index, ticker, row, feature_row, recent_map.get(ticker, []), fires_map.get(ticker, [])))
    else:
        output.append("**No stock cleared the bar this week. Sitting out is a valid call.**")

    if watch:
        watch_lines = ["**Watchlist (stronger rank, but a risk/news check held it back):**"]
        for ticker, row in watch:
            watch_lines.append(
                f"• **{ticker}** — rank {row['rank_pct'] * 100:.0f}th percentile, "
                f"chance to beat sector {pct(row['p_beat'], False)}, downside range {pct(row['q10'])}"
                + (f" — {row['note']}" if row.get("note") else "")
            )
        output.append("\n".join(watch_lines))

    if discoveries:
        pattern_lines = ["**Patterns the bot has learned from history (validated in both halves):**"]
        pattern_lines.extend(f"• {pattern_tools.describe(item)}" for item in discoveries)
        output.append("\n".join(pattern_lines))
    else:
        output.append("**Patterns:** none strong enough to trust yet (requires enough cases that hold in both old and new data).")

    scoreboard_lines = ["**Track record**"]
    if board:
        scoreboard_lines.append(
            f"Last {board['n']} resolved 20-day picks: {pct(board['beat_rate'], False)} beat their sector benchmark; "
            f"average relative return {pct(board['avg_excess'])}. Best raw return {pct(board['best'])}, "
            f"worst {pct(board['worst'])}."
        )
    else:
        scoreboard_lines.append("No 20-day picks have resolved yet; the live scoreboard fills in as enough weeks pass.")
    if calib_table is not None and len(calib_table):
        scoreboard_lines.append("Chance calibration: " + " · ".join(
            f"said {row.predicted * 100:.0f}% → actual {row.actual * 100:.0f}% (n={int(row.n)})"
            for row in calib_table.itertuples()
        ))
    if backtest:
        scoreboard_lines.append(
            f"Walk-forward backtest (model retrained across {backtest['folds']} chronological periods; "
            f"one last-trading-day close per week): "
            f"top-5 averaged {pct(backtest['avg_pick_excess'])} vs sector per check; "
            f"{pct(backtest['hit_rate'], False)} of picks beat their sector; "
            f"positive in {backtest['beat_weeks']}/{backtest['weeks']} weekly checks."
        )
        fold_summary = "; ".join(
            f"{fold['start'][:7]}: {pct(fold['avg_pick_excess'])}"
            for fold in backtest["fold_metrics"]
        )
        scoreboard_lines.append(f"Period breakdown (average top-pick sector excess): {fold_summary}.")
    if info.get("holdout_corr") is not None:
        scoreboard_lines.append(
            f"Latest holdout ranking correlation: {info['holdout_corr']:+.3f}; rank scores shrunk to "
            f"{info.get('rank_slope', 0):.0%} of raw distance from neutral (50th percentile)."
        )
    scoreboard_lines.append(f"Data in memory: {event_counts['sec']:,} SEC events, {event_counts['news']:,} headlines logged.")
    output.append("\n".join(scoreboard_lines))

    if portfolio:
        initial_cash = float(portfolio.get("initial_cash", 1000.0))
        current_value = float(portfolio["total_value"])
        spy_value = float(portfolio["spy_value"])
        account_return = current_value / initial_cash - 1 if initial_cash else 0.0
        spy_return = spy_value / initial_cash - 1 if initial_cash else 0.0
        output.append(
            "**Paper account (starts at $1,000):** "
            f"${current_value:,.2f} total (${portfolio['cash']:,.2f} cash, "
            f"${portfolio['holdings_value']:,.2f} invested; {portfolio['holdings_count']} holdings) | "
            f"$1,000 in SPY: ${spy_value:,.2f} | cumulative: {pct(account_return)} vs {pct(spy_return)}.\n"
            f"Trades this check: {portfolio['trades']}"
        )
    else:
        output.append("**Paper account:** begins with $1,000 at the first weekly portfolio update; compared with $1,000 in SPY.")

    health_lines = [
        f"Price health: {fresh_count}/{current_count} current tickers have a close dated {price_meta.get('expected_session', as_of)} "
        f"({coverage:.0%} coverage); report data as of {price_meta.get('latest_price_date', as_of)}.",
        "Historical S&P 500 membership: dated point-in-time snapshots are used for historical rank labels and backtests.",
    ]
    if data_health:
        health_lines.extend(f"⚠️ {item}" for item in data_health[:8])
    else:
        health_lines.append("No feed errors were reported during this run.")
    output.append("**Data health**\n" + "\n".join(health_lines))
    output.append("_Research tool, not financial advice. Model ranks are uncertain; never risk money you cannot afford to lose._")
    return "\n\n".join(output)
