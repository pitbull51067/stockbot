"""Remembers every prediction, checks how it turned out, and lets the bot judge itself."""
import datetime as dt

import numpy as np
import pandas as pd


def save_predictions(conn, run_date, rows):
    for r in rows:
        conn.execute(
            "INSERT OR IGNORE INTO predictions(run_date,ticker,horizon,entry_price,exp_excess,p_beat,q10,q90,exp_long,"
            "verdict,is_pick,news_tone,patterns) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_date, r["ticker"], r["horizon"], r["entry_price"], r["exp_excess"], r["p_beat"], r["q10"],
             r["q90"], r.get("exp_long"), r["verdict"], int(r.get("is_pick", 0)), r.get("news_tone"),
             r.get("patterns")))
        conn.execute("UPDATE predictions SET verdict=?, is_pick=MAX(is_pick,?), news_tone=?, patterns=?, exp_excess=? "
                     "WHERE run_date=? AND ticker=? AND resolved=0",
                     (r["verdict"], int(r.get("is_pick", 0)), r.get("news_tone"), r.get("patterns"),
                      r["exp_excess"], run_date, r["ticker"]))
    conn.commit()


def save_patterns(conn, asof, table):
    if table is None or table.empty:
        return
    conn.execute("DELETE FROM patterns WHERE asof=?", (asof,))
    conn.executemany(
        "INSERT OR REPLACE INTO patterns(asof,source,kind,tone,horizon,n,n_eff,mean,shrunk,hit,t,replicates,validated)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(asof, r.source, r.kind, r.tone, int(r.horizon), int(r.n), int(r.n_eff), r.mean, r.shrunk, r.hit, r.t,
          int(r.replicates), int(r.validated)) for r in table.itertuples()])
    conn.commit()


def resolve(conn, close, spy, horizon):
    """Fill in actual results for predictions that are now `horizon` trading days old."""
    rows = conn.execute("SELECT run_date,ticker,entry_price FROM predictions WHERE resolved=0").fetchall()
    idx, done = close.index, 0
    for r in rows:
        if r["ticker"] not in close.columns:
            continue
        pos = idx.get_indexer([pd.Timestamp(r["run_date"])])[0]
        if pos < 0 or pos + horizon >= len(idx):
            continue
        exit_px = close[r["ticker"]].iloc[pos + horizon]
        if not np.isfinite(exit_px) or not r["entry_price"]:
            continue
        bench = float(spy.iloc[pos + horizon] / spy.iloc[pos] - 1)
        conn.execute("UPDATE predictions SET resolved=1, exit_date=?, actual_return=?, bench_return=? "
                     "WHERE run_date=? AND ticker=?",
                     (idx[pos + horizon].date().isoformat(), float(exit_px / r["entry_price"] - 1), bench,
                      r["run_date"], r["ticker"]))
        done += 1
    conn.commit()
    return done


def scoreboard(conn, weeks=12):
    since = (dt.date.today() - dt.timedelta(weeks=weeks)).isoformat()
    rows = conn.execute("SELECT * FROM predictions WHERE is_pick=1 AND resolved=1 AND run_date>=?", (since,)).fetchall()
    if not rows:
        return None
    df = pd.DataFrame([dict(r) for r in rows])
    ex = df.actual_return - df.bench_return
    return {"n": len(df), "beat_rate": float((ex > 0).mean()), "gain_rate": float((df.actual_return > 0).mean()),
            "avg_return": float(df.actual_return.mean()), "avg_excess": float(ex.mean()),
            "avg_pred_excess": float(df.exp_excess.mean()), "avg_p_beat": float(df.p_beat.mean()),
            "best": float(df.actual_return.max()), "worst": float(df.actual_return.min())}


def calibration_table(conn, min_n=100):
    """Does 'X% chance to beat the market' come true X% of the time? Uses ALL logged predictions."""
    rows = conn.execute("SELECT p_beat, actual_return, bench_return FROM predictions WHERE resolved=1").fetchall()
    if len(rows) < min_n:
        return None
    df = pd.DataFrame([dict(r) for r in rows])
    df["beat"] = (df.actual_return - df.bench_return) > 0
    df["bin"] = pd.cut(df.p_beat, [0, 0.5, 0.53, 0.56, 1.0], labels=["<50%", "50-53%", "53-56%", ">56%"])
    return df.groupby("bin", observed=True).agg(n=("beat", "size"), predicted=("p_beat", "mean"),
                                                 actual=("beat", "mean"))


def calibration_factor(conn, cfg):
    """If past picks under-delivered vs what the model promised, shrink future expectations further."""
    rows = conn.execute("SELECT exp_excess, actual_return, bench_return FROM predictions WHERE is_pick=1 AND "
                        "resolved=1 ORDER BY run_date DESC LIMIT 60").fetchall()
    if len(rows) < cfg["model"]["recalibrate_min_resolved"]:
        return 1.0
    pred = np.mean([r["exp_excess"] for r in rows])
    act = np.mean([r["actual_return"] - r["bench_return"] for r in rows])
    return 1.0 if pred <= 0 else float(np.clip(act / pred, 0.1, 1.0))
