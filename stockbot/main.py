"""Run daily model checks; publish and update the paper account every Monday."""
import argparse
import datetime as dt
import json
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config as config_module
from . import db, discord, events, features, model, news, patterns, portfolio, report, tracker, universe
from . import prices as prices_module

ET = ZoneInfo("America/New_York")


def decide(row, pick_config, tone, active_patterns):
    """Require a high 20-day rank, positive sector-relative odds, and acceptable downside."""
    rank = float(row["rank_pct"])
    probability = float(row["p_beat"])
    downside = float(row["q10"])
    rank_passes = rank >= pick_config["min_rank_percentile"]
    probability_passes = probability >= pick_config["min_prob_beat"]
    risk_passes = downside >= pick_config["max_downside_q10"]
    negative_patterns = [p for p in active_patterns if p["shrunk5"] <= -pick_config["pattern_block"]]

    if rank_passes and probability_passes and risk_passes:
        if negative_patterns:
            return "Watch", "a validated negative event pattern is active (" + negative_patterns[0]["kind"].replace("_", " ") + ")"
        if tone is not None and tone <= pick_config["news_block_threshold"]:
            return "Watch", f"recent headline tone is clearly negative ({tone:+.2f})"
        return "Invest", None
    if rank >= pick_config.get("watch_rank_percentile", 0.80):
        reasons = []
        if not probability_passes:
            reasons.append("chance to beat its sector benchmark is too low")
        if not risk_passes:
            reasons.append(f"downside estimate is too large ({downside * 100:.1f}%)")
        if not rank_passes:
            reasons.append("rank score is below the pick threshold")
        return "Watch", "; ".join(reasons) or "did not clear all checks"
    return "Skip", None


def _benchmark_for(ticker, sectors, available_columns):
    candidate = sectors.get(ticker, "SPY")
    return candidate if candidate in available_columns else "SPY"


def status_line(run_date, as_of, stock_count, warnings):
    """One line that says whether the daily run was fine."""
    warnings = [" ".join(str(w).split()) for w in warnings]
    count = f"{len(warnings)} warning{'' if len(warnings) == 1 else 's'}"
    if warnings:
        count += ": " + "; ".join(warnings)
    line = (f"{'⚠️' if warnings else '✅'} Ran {run_date:%a %b} {run_date.day} · prices as of {as_of:%b} {as_of.day} "
            f"· {stock_count} stocks · {count}")
    return line if len(line) <= 1900 else line[:1899] + "…"


def run(cfg, force_weekly=False, post=True):
    started = time.time()
    health = []
    horizon = int(cfg["horizon_days"])
    long_horizon = int(cfg.get("long_horizon_days", 60))
    pick_config, event_config, pattern_config = cfg["picks"], cfg["events"], cfg["patterns"]
    connection = db.connect(config_module.path(cfg, "db"))

    print("1/9 building current and historical point-in-time stock universes...")
    uni = universe.build(cfg, diagnostics=health)
    current_tickers = uni["all"]
    print(f"  {len(current_tickers)} current tickers; {len(uni['price_tickers'])} symbols in the historical price set")

    print("2/9 downloading prices and validating the last completed NYSE session...")
    requested_prices = sorted(set(uni["price_tickers"]) | {"SPY"} | set(universe.ALL_SECTOR_ETFS))
    prices = prices_module.download(
        requested_prices,
        period=f"{cfg['history_years']}y",
        min_latest_coverage=float(cfg["prices"]["min_latest_price_coverage"]),
        required_tickers=current_tickers,
        extra_refresh=universe.ALL_SECTOR_ETFS,
    )
    close = prices["close"]
    price_meta = prices["meta"]
    health.extend(price_meta.get("warnings", []))
    as_of = pd.Timestamp(close.index.max()).normalize()
    fresh_sector_etfs = {
        etf for etf in universe.ALL_SECTOR_ETFS
        if etf in close.columns
        and not close[etf].dropna().empty
        and pd.Timestamp(close[etf].dropna().index.max()).normalize() == as_of
    }
    sectors_for_run = {
        ticker: etf for ticker, etf in uni["sectors"].items()
        if etf in fresh_sector_etfs
    }
    stale_sector_etfs = sorted(set(uni["sectors"].values()) - fresh_sector_etfs)
    if stale_sector_etfs:
        health.append(
            "Sector ETF benchmark data was missing or stale for "
            + ", ".join(stale_sector_etfs)
            + "; affected stocks use SPY for this run."
        )
    feature_tickers = [ticker for ticker in close.columns if ticker != "SPY" and ticker not in universe.ALL_SECTOR_ETFS]
    active_tickers = [ticker for ticker in current_tickers if ticker in close.columns]
    unavailable = sorted(set(current_tickers) - set(active_tickers))
    if unavailable:
        health.append(f"{len(unavailable)} current tickers were excluded because no usable price history was returned; examples: {', '.join(unavailable[:10])}.")
    if len(active_tickers) < 400:
        raise RuntimeError(f"Only {len(active_tickers)} current tickers have usable prices; refusing to publish a partial universe.")
    print(f"  data through {as_of.date()} ({price_meta['current_ticker_coverage']:.1%} latest-session coverage)")

    print("3/9 scoring past 20-day predictions...")
    resolved = tracker.resolve(connection, close, horizon=horizon)
    print(f"  resolved {resolved} predictions")

    print("4/9 syncing SEC filings and news headlines...")
    try:
        cik_map = events.load_cik_map(cfg)
    except Exception as exc:
        cik_map = {}
        health.append(f"SEC company mapping failed ({type(exc).__name__}: {exc}); no new SEC events were downloaded.")
    new_sec = events.sync_sec(connection, cfg, active_tickers, cik_map, diagnostics=health)
    print(f"  new SEC events: {new_sec}")
    if event_config.get("news_enabled", True):
        def store_news(ticker, items):
            events.store_news(connection, ticker, (cik_map.get(ticker) or (0, ""))[1], items)
        news.collect(active_tickers, cfg, per_ticker_cb=store_news, diagnostics=health)
        connection.commit()

    print("5/9 finding patterns in sector-relative reactions to past events...")
    event_frame = events.load_events(connection)
    pattern_benchmark_map = {
        ticker: _benchmark_for(ticker, sectors_for_run, close.columns)
        for ticker in feature_tickers
    }
    pattern_table = patterns.build_table(
        event_frame,
        close[feature_tickers],
        close,
        pattern_config["horizons"],
        pattern_config["shrink_k"],
        pattern_config["min_events"],
        pattern_config["min_abs_t"],
        benchmark_map=pattern_benchmark_map,
    )
    valid_patterns = int(pattern_table["validated"].sum()) if len(pattern_table) else 0
    print(f"  {len(event_frame):,} events analysed, {valid_patterns} validated patterns")

    print("6/9 building point-in-time features and fitting rank models...")
    event_features = events.build_event_features(event_frame, close.index, feature_tickers)
    membership = universe.membership_frame(
        close.index,
        feature_tickers,
        uni["membership_snapshots"],
        current_members=uni["sp500"],
    )
    feature_set = features.build(
        prices,
        horizon,
        long_horizon,
        extras=event_features,
        sectors=sectors_for_run,
        pit_membership=membership,
    )
    predictions, model_info = model.fit_predict(feature_set, horizon, as_of, cfg)
    predictions = predictions.loc[predictions.index.isin(active_tickers)].copy()
    predictions["benchmark_ticker"] = [
        _benchmark_for(ticker, sectors_for_run, close.columns) for ticker in predictions.index
    ]
    predictions = predictions.sort_values("rank_pct", ascending=False)
    print(
        f"  holdout rank correlation: {model_info['holdout_corr']}; "
        f"rank scores shrunk to {model_info['rank_slope']:.0%} of raw distance from neutral"
    )
    run_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    tracker.save_model_run(connection, run_at, as_of.date().isoformat(), horizon, model_info, price_meta)

    print("7/9 checking fresh headlines and patterns for the shortlist...")
    shortlist = predictions.head(pick_config["shortlist_size"]).index.tolist()
    if cfg["secrets"].get("FINNHUB_API_KEY"):
        def store_finnhub(ticker, items):
            events.store_news(connection, ticker, (cik_map.get(ticker) or (0, ""))[1], items)
        news.collect(shortlist, cfg, use_finnhub=True, per_ticker_cb=store_finnhub, diagnostics=health)
        connection.commit()
    recent = {ticker: events.recent_for(connection, ticker, event_config["news_lookback_days"]) for ticker in shortlist}
    fresh = {ticker: events.recent_for(connection, ticker, pattern_config["recent_days"]) for ticker in shortlist}
    active_patterns = patterns.firing(
        fresh, pattern_table, pattern_config["recent_days"], pattern_config["min_effect"],
        short_h=horizon, long_h=long_horizon,
    )

    print("8/9 deciding picks and saving each scan's predictions...")
    verdicts, notes, tones = {}, {}, {}
    for ticker in shortlist:
        news_tones = [row["tone"] for row in recent[ticker] if row["source"] == "news" and row["tone"] is not None]
        tones[ticker] = float(np.mean(news_tones)) if news_tones else None
        verdicts[ticker], notes[ticker] = decide(
            predictions.loc[ticker], pick_config, tones[ticker], active_patterns.get(ticker, [])
        )
    predictions["verdict"] = [verdicts.get(ticker, "Unchecked") for ticker in predictions.index]
    predictions["note"] = [notes.get(ticker) for ticker in predictions.index]
    predictions["benchmark_ticker"] = predictions["benchmark_ticker"].fillna("SPY")

    picks = [
        (ticker, predictions.loc[ticker])
        for ticker in shortlist
        if verdicts[ticker] == "Invest"
    ][:pick_config["max_picks"]]
    watch = [
        (ticker, predictions.loc[ticker])
        for ticker in shortlist
        if verdicts[ticker] == "Watch"
    ][:5]

    now_et = dt.datetime.now(ET)
    local_date = now_et.date()
    monday = local_date - dt.timedelta(days=local_date.weekday())
    week_key = f"{monday.isocalendar().year}-W{monday.isocalendar().week:02d}"
    weekly = force_weekly or now_et.weekday() == 0
    already_posted = db.get_meta(connection, "last_weekly") == week_key and not force_weekly
    selected_tickers = {ticker for ticker, _ in picks} if weekly and not already_posted else set()

    to_log = list(dict.fromkeys(predictions.head(pick_config["log_top_n"]).index.tolist() + shortlist))
    saved_rows = []
    for ticker in to_log:
        row = predictions.loc[ticker]
        saved_rows.append({
            "ticker": ticker,
            "horizon": horizon,
            "entry_price": float(close.loc[as_of, ticker]),
            "p_beat": float(row["p_beat"]),
            "q10": float(row["q10"]),
            "q90": float(row["q90"]),
            "rank_pct": float(row["rank_pct"]),
            "rank_long_pct": None if pd.isna(row["rank_long_pct"]) else float(row["rank_long_pct"]),
            "benchmark_ticker": row["benchmark_ticker"],
            "verdict": row["verdict"],
            "is_pick": int(ticker in selected_tickers),
            "news_tone": tones.get(ticker),
            "patterns": "; ".join(pattern["kind"] for pattern in active_patterns.get(ticker, [])) or None,
        })
    tracker.save_predictions(connection, as_of.date().isoformat(), saved_rows)

    print("9/9 preparing the weekly report and paper account...")
    if weekly and not already_posted:
        backtest_result = None
        try:
            backtest_result = model.backtest(
                feature_set,
                horizon,
                years=int(cfg["model"]["backtest_years"]),
                fold_months=int(cfg["model"]["backtest_fold_months"]),
                topn=pick_config["max_picks"],
                min_train_days=int(cfg["model"]["min_train_days"]),
                min_train_rows=int(cfg["model"]["min_train_rows"]),
            )
        except Exception as exc:
            health.append(f"Multi-period walk-forward backtest failed: {type(exc).__name__}: {exc}")
        tracker.save_model_run(connection, run_at, as_of.date().isoformat(), horizon, model_info, price_meta, backtest_result)
        tracker.save_patterns(connection, as_of.date().isoformat(), pattern_table)
        portfolio_record = portfolio.update(
            connection,
            close,
            as_of.date().isoformat(),
            picks,
            initial_cash=float(cfg["portfolio"]["initial_cash"]),
            max_positions=int(cfg["portfolio"]["max_positions"]),
            transaction_cost_rate=float(cfg["portfolio"]["transaction_cost_rate"]),
        )
        portfolio_record["initial_cash"] = float(db.get_meta(connection, "paper_initial_cash", cfg["portfolio"]["initial_cash"]))
        event_counts = {
            source: connection.execute("SELECT COUNT(*) FROM events WHERE source=?", (source,)).fetchone()[0]
            for source in ("sec", "news")
        }
        discoveries = patterns.top_discoveries(pattern_table, horizon=horizon)
        message = report.weekly_message(
            week_of=monday.isoformat(),
            as_of=as_of.date().isoformat(),
            horizon=horizon,
            picks=picks,
            watch=watch,
            feats_latest=feature_set.xs(as_of, level="date"),
            recent_map=recent,
            fires_map=active_patterns,
            board=tracker.scoreboard(connection),
            backtest=backtest_result,
            info=model_info,
            calib_table=tracker.calibration_table(connection),
            portfolio=portfolio_record,
            data_health=health,
            discoveries=discoveries,
            universe_counts={key: len(uni[key]) for key in ("all", "sp500", "screened", "extras")},
            event_counts=event_counts,
            price_meta=price_meta,
        )
        if post:
            if discord.post(cfg["secrets"].get("DISCORD_WEBHOOK_URL", ""), message):
                db.set_meta(connection, "last_weekly", week_key)
            else:
                print("Discord webhook was not reached; report printed but the weekly post was not recorded.")
        else:
            print("\n" + message)
    elif weekly and already_posted:
        print("Weekly report already sent for this week; no duplicate paper-account transaction was made.")
    else:
        print("Not a Monday report run; this scan and its model holdout score were saved.")

    if now_et.weekday() != 0:
        line = status_line(local_date, as_of, len(predictions), health)
        if post:
            hook = cfg["secrets"].get("DISCORD_STATUS_WEBHOOK_URL") or cfg["secrets"].get("DISCORD_WEBHOOK_URL", "")
            try:
                discord.post(hook, line)
            except Exception as exc:   # the run itself worked, so don't lose its saved state over this
                print(f"Could not post the status line: {type(exc).__name__}")
        else:
            print(line)

    print(f"done in {time.time() - started:.0f}s")
    return {"as_of": as_of.date().isoformat(), "predictions": len(predictions), "health": health}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weekly", action="store_true", help="build/post the weekly report now")
    parser.add_argument("--no-post", action="store_true", help="print report instead of posting to Discord")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_module.load(args.config)
    try:
        run(cfg, force_weekly=args.weekly, post=not args.no_post)
    except Exception as exc:
        details = traceback.format_exc()
        print(details)
        alert = (
            "⚠️ **Stockbot run failed — no new predictions were published.**\n"
            f"{type(exc).__name__}: {exc}\n"
            "Check the GitHub Actions log for the full traceback."
        )
        if not args.no_post:
            try:
                discord.post(cfg["secrets"].get("DISCORD_WEBHOOK_URL", ""), alert)
            except Exception as post_exc:
                print(f"Could not send failure alert to Discord: {post_exc}")
        raise


if __name__ == "__main__":
    main()
