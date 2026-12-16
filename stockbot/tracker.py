"""Persist predictions, walk-forward scores, and realized performance."""
import datetime as dt
import json

import numpy as np
import pandas as pd


def save_predictions(conn, run_date, rows):
    sql = (
        "INSERT OR IGNORE INTO predictions(run_date,ticker,horizon,entry_price,exp_excess,p_beat,q10,q90,exp_long,"
        "verdict,is_pick,news_tone,patterns,rank_pct,rank_long_pct,benchmark_ticker) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    )
    for row in rows:
        conn.execute(sql, (
            run_date, row["ticker"], row["horizon"], row["entry_price"], None,
            row["p_beat"], row["q10"], row["q90"], None, row["verdict"],
            int(row.get("is_pick", 0)), row.get("news_tone"), row.get("patterns"),
            row.get("rank_pct"), row.get("rank_long_pct"), row.get("benchmark_ticker", "SPY"),
        ))
        # A same-day rerun may be upgrading an unresolved legacy five-day signal to
        # the new 20-day definition. Refresh its label and inputs in place, while
        # leaving already-resolved historical observations untouched.
        conn.execute(
            "UPDATE predictions SET horizon=?, entry_price=?, exp_excess=NULL, p_beat=?, q10=?, q90=?, "
            "exp_long=NULL, verdict=?, is_pick=MAX(is_pick,?), news_tone=?, patterns=?, rank_pct=?, "
            "rank_long_pct=?, benchmark_ticker=? WHERE run_date=? AND ticker=? AND resolved=0",
            (row["horizon"], row["entry_price"], row["p_beat"], row["q10"], row["q90"],
             row["verdict"], int(row.get("is_pick", 0)), row.get("news_tone"), row.get("patterns"),
             row.get("rank_pct"), row.get("rank_long_pct"), row.get("benchmark_ticker", "SPY"),
             run_date, row["ticker"]),
        )
    conn.commit()


def save_patterns(conn, asof, table):
    if table is None or table.empty:
        return
    conn.execute("DELETE FROM patterns WHERE asof=?", (asof,))
    conn.executemany(
        "INSERT OR REPLACE INTO patterns(asof,source,kind,tone,horizon,n,n_eff,mean,shrunk,hit,t,replicates,validated) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(asof, r.source, r.kind, r.tone, int(r.horizon), int(r.n), int(r.n_eff), r.mean, r.shrunk,
          r.hit, r.t, int(r.replicates), int(r.validated)) for r in table.itertuples()],
    )
    conn.commit()


def resolve(conn, close, spy=None, horizon=None):
    """Resolve predictions after their configured number of trading sessions."""
    rows = conn.execute(
        "SELECT run_date,ticker,entry_price,horizon,benchmark_ticker FROM predictions WHERE resolved=0"
    ).fetchall()
    index, done = close.index, 0
    for row in rows:
        ticker = row["ticker"]
        benchmark = row["benchmark_ticker"] or "SPY"
        steps = int(row["horizon"] or horizon or 20)
        if ticker not in close.columns:
            continue
        if benchmark not in close.columns:
            benchmark = "SPY" if "SPY" in close.columns else (spy.name if spy is not None else None)
        if benchmark is None or benchmark not in close.columns:
            continue
        position = index.get_indexer([pd.Timestamp(row["run_date"])])[0]
        if position < 0 or position + steps >= len(index):
            continue
        entry = close[ticker].iloc[position]
        exit_price = close[ticker].iloc[position + steps]
        bench_entry = close[benchmark].iloc[position]
        bench_exit = close[benchmark].iloc[position + steps]
        if not all(np.isfinite(x) for x in (entry, exit_price, bench_entry, bench_exit)) or entry == 0 or bench_entry == 0:
            continue
        actual_return = float(exit_price / entry - 1)
        benchmark_return = float(bench_exit / bench_entry - 1)
        conn.execute(
            "UPDATE predictions SET resolved=1,exit_date=?,actual_return=?,bench_return=? WHERE run_date=? AND ticker=?",
            (index[position + steps].date().isoformat(), actual_return, benchmark_return, row["run_date"], ticker),
        )
        done += 1
    conn.commit()
    return done


def scoreboard(conn, weeks=26):
    since = (dt.date.today() - dt.timedelta(weeks=weeks)).isoformat()
    rows = conn.execute(
        "SELECT * FROM predictions WHERE is_pick=1 AND resolved=1 AND horizon=20 AND run_date>=?", (since,)
    ).fetchall()
    if not rows:
        return None
    frame = pd.DataFrame([dict(row) for row in rows])
    excess = frame.actual_return - frame.bench_return
    return {
        "n": len(frame),
        "beat_rate": float((excess > 0).mean()),
        "gain_rate": float((frame.actual_return > 0).mean()),
        "avg_return": float(frame.actual_return.mean()),
        "avg_excess": float(excess.mean()),
        "avg_rank": float(frame.rank_pct.mean()) if "rank_pct" in frame else None,
        "best": float(frame.actual_return.max()),
        "worst": float(frame.actual_return.min()),
    }


def calibration_table(conn, min_n=100):
    rows = conn.execute(
        "SELECT p_beat,actual_return,bench_return FROM predictions WHERE resolved=1 AND horizon=20"
    ).fetchall()
    if len(rows) < min_n:
        return None
    frame = pd.DataFrame([dict(row) for row in rows])
    frame["beat"] = (frame.actual_return - frame.bench_return) > 0
    frame["bin"] = pd.cut(frame.p_beat, [0, 0.5, 0.53, 0.56, 1.0],
                          labels=["<50%", "50-53%", "53-56%", ">56%"])
    return frame.groupby("bin", observed=True).agg(n=("beat", "size"), predicted=("p_beat", "mean"), actual=("beat", "mean"))


def save_model_run(conn, run_at, as_of, horizon, info, price_health, backtest_result=None):
    """Upsert one score record per scan (weekly backtests fill in its final fields)."""
    values = (
        as_of, int(horizon), info.get("holdout_corr"), info.get("rank_slope"),
        info.get("n_train"), info.get("n_features"),
        json.dumps(backtest_result, default=str) if backtest_result is not None else None,
        json.dumps(price_health, default=str),
    )
    existing = conn.execute(
        "SELECT id FROM model_runs WHERE run_at=? ORDER BY id DESC LIMIT 1", (run_at,)
    ).fetchone()
    if existing:
        conn.execute(
            "UPDATE model_runs SET as_of=?,horizon=?,holdout_corr=?,rank_slope=?,n_train=?,n_features=?,"
            "backtest_json=?,price_health_json=? WHERE id=?",
            values + (existing["id"],),
        )
    else:
        conn.execute(
            "INSERT INTO model_runs(run_at,as_of,horizon,holdout_corr,rank_slope,n_train,n_features,backtest_json,price_health_json) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (run_at,) + values,
        )
    conn.commit()
