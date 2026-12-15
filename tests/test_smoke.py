"""Offline self-test with fake data (no internet). Run:  python tests/test_smoke.py
It PLANTS a known pattern (after negative 'legal' headlines, stocks drop ~4% vs market) and checks
that the pattern finder discovers it and the model picks up the event features."""
import datetime as dt, pathlib, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from stockbot import config as cfgmod, db, events, features, model, patterns, report, tracker, sentiment
from stockbot.main import decide

rng = np.random.default_rng(1)
N, tick = 900, [f"T{i:02d}" for i in range(60)] + ["SPY"]
idx = pd.bdate_range(end="2026-12-04", periods=N)
rets = rng.normal(0.0004, 0.018, (N, len(tick)))

# --- plant a pattern: negative legal news => -0.8%/day for the next 5 days ---
ev_rows = []
for _ in range(500):
    j, i = rng.integers(0, 60), rng.integers(100, N - 70)
    rets[i + 1:i + 6, j] -= 0.008
    ev_rows.append({"id": f"p{len(ev_rows)}", "ticker": tick[j], "date": idx[i].date().isoformat(), "source": "news",
                    "kind": "legal_regulatory", "tone": -0.6, "relevant": 1, "detail": "Company hit by lawsuit"})
# --- noise events that should NOT become validated patterns ---
for _ in range(500):
    j, i = rng.integers(0, 60), rng.integers(100, N - 70)
    ev_rows.append({"id": f"n{len(ev_rows)}", "ticker": tick[j], "date": idx[i].date().isoformat(), "source": "sec",
                    "kind": "shareholder_vote", "tone": None, "relevant": 1, "detail": "8-K item 5.07"})
close = pd.DataFrame(100 * np.exp(np.cumsum(rets, 0)), index=idx, columns=tick)
vol = pd.DataFrame(rng.lognormal(14, 0.4, (N, len(tick))), index=idx, columns=tick)
px = {"close": close, "volume": vol, "high": close * 1.01, "low": close * 0.99}
spy, stocks = close["SPY"], tick[:60]
cfg = cfgmod.load()

ev = pd.DataFrame(ev_rows); ev["date"] = pd.to_datetime(ev["date"])
table = patterns.build_table(ev, close[stocks], spy, [1, 5, 20, 60], 30, 20, 2.5)
row = table[(table.kind == "legal_regulatory") & (table.horizon == 5)].iloc[0]
print(f"planted pattern found: 5d excess {row['mean']*100:+.2f}% n_eff={row.n_eff} t={row.t:.1f} validated={row.validated}")
assert row["mean"] < -0.025 and row["validated"] == 1, "pattern finder missed the planted pattern"
noise = table[(table.kind == "shareholder_vote") & (table.horizon == 5)].iloc[0]
print(f"noise event: {noise['mean']*100:+.2f}% t={noise.t:.1f} validated={noise.validated}")
assert noise["validated"] == 0, "noise was wrongly validated"

extras = events.build_event_features(ev, idx, stocks)
feats = features.build(px, 5, 20, extras)
print("features:", feats.shape, "| news_legal_5d non-null:", int(feats["news_legal_5d"].notna().sum()))
as_of = close.index[-1]
preds, info = model.fit_predict(feats, 5, as_of, cfg)
print("model info:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
assert (preds.q10 <= preds.q90).all() and preds.p_beat.between(0, 1).all()
bt = model.backtest(feats, 5, 12); print("backtest:", bt)

# classification / relevance
assert events.classify("Analyst downgrades Acme, cuts price target") == "downgrade"
assert events.classify("Acme faces SEC investigation") == "legal_regulatory"
assert events.is_relevant("NVDA", "NVIDIA CORP", "Nvidia unveils new chip") is True
assert events.is_relevant("NVDA", "NVIDIA CORP", "Top 10 dividend stocks for 2027") is False
print("classifier + relevance OK")

# memory / scoring / firing
conn = db.connect(pathlib.Path(tempfile.mkdtemp()) / "t.db")
old = close.index[-12]
rows = [{"ticker": t, "horizon": 5, "entry_price": float(close[t].loc[old]), "exp_excess": 0.01, "p_beat": 0.56,
         "q10": -0.05, "q90": 0.08, "exp_long": 0.02, "verdict": "Invest", "is_pick": 1, "news_tone": 0.1,
         "patterns": None} for t in tick[:5]]
tracker.save_predictions(conn, old.date().isoformat(), rows)
print("resolved:", tracker.resolve(conn, close, spy, 5), "| scoreboard:", tracker.scoreboard(conn))
fresh = {"T01": [{"source": "news", "kind": "legal_regulatory", "tone": -0.6, "detail": "lawsuit"}]}
fires = patterns.firing(fresh, table, 5, 0.01)
print("firing:", {t: [patterns.describe(f) for f in v] for t, v in fires.items()})
assert "T01" in fires
pc = cfg["picks"]
r = pd.Series({"p_beat": .6, "exp_excess": .02, "q10": -.05})
assert decide(r, pc, None, fires["T01"])[0] == "Watch" and decide(r, pc, 0.1, [])[0] == "Invest"
conn.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?)", [tuple(e.values()) for e in ev_rows[:3]]); conn.commit()
tracker.save_patterns(conn, "2026-12-04", table)

top = preds.assign(score=preds.exp_excess + .25 * preds.q10).sort_values("score", ascending=False).head(3)
picks = []
for t, rr in top.iterrows():
    rr = rr.copy(); rr["verdict"], rr["note"] = "Invest", None; picks.append((t, rr))
msg = report.weekly_message("2026-12-07", "2026-12-04", 5, picks, [], feats.xs(as_of, level="date"),
        {picks[0][0]: [{"source": "news", "kind": "general", "tone": -0.3, "detail": "Fake headline", "date": "x"}]},
        fires and {picks[0][0]: fires["T01"]}, {}, {}, tracker.scoreboard(conn), bt, info, None, 0.8,
        patterns.top_discoveries(table), {"all": 61, "sp500": 40, "screened": 15, "extras": 5}, 0.002, {"sec": 500, "news": 500})
print("\n" + msg)
print("\nSMOKE TEST PASSED")
