"""Offline integration smoke test. Run: python tests/test_smoke.py

Uses synthetic daily prices and dated index membership. It makes no network calls and
never sends a Discord message.
"""
from pathlib import Path
import sqlite3
import sys
import tempfile
import types

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockbot import db, events, features, model, patterns, portfolio, prices as price_module, tracker, universe
from stockbot.prices import PriceDataError
from stockbot.main import decide


rng = np.random.default_rng(41)
N = 850
stocks = [f"T{i:02d}" for i in range(60)]
tickers = stocks + ["SPY", "XLK"]
index = pd.bdate_range(end="2026-12-15", periods=N)
returns = rng.normal(0.0003, 0.014, (N, len(tickers)))

# Plant repeated, dated negative-news effects into future stock returns.
event_rows = []
for i in range(220):
    ticker_no = i % 30
    day = 100 + i * 2
    if day + 22 >= N:
        break
    returns[day + 1:day + 21, ticker_no] -= 0.0035
    event_rows.append({
        "ticker": stocks[ticker_no], "date": index[day], "source": "news",
        "kind": "legal_regulatory", "tone": -0.7, "relevant": 1,
        "detail": "Company faces lawsuit",
    })

close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=index, columns=tickers)
volume = pd.DataFrame(rng.lognormal(14, 0.35, (N, len(tickers))), index=index, columns=tickers)
prices = {
    "close": close,
    "volume": volume,
    "high": close * 1.01,
    "low": close * 0.99,
}

# Point-in-time membership: all 60 are members first; T30-T59 leave later.
snapshots = [
    (index[0], set(stocks)),
    (index[300], set(stocks[:30])),
]
membership = universe.membership_frame(index, stocks, snapshots, current_members=stocks[:35])
assert bool(membership.loc[index[250], "T59"])
assert not bool(membership.loc[index[350], "T59"])
assert bool(membership.loc[index[-1], "T34"])
assert not bool(membership.loc[index[-1], "T59"])

# Forward benchmark labels must use the benchmark's FUTURE return, not its trailing return.
flat = pd.DataFrame({
    "AAA": np.r_[np.ones(40) * 100, np.ones(20) * 110],
    "SPY": np.ones(60) * 100,
    "XLK": np.ones(60) * 100,
}, index=pd.bdate_range("2025-01-01", periods=60))
flat_prices = {
    "close": flat,
    "volume": flat * 10000,
    "high": flat * 1.01,
    "low": flat * 0.99,
}
flat_members = pd.DataFrame(True, index=flat.index, columns=["AAA"])
flat_feats = features.build(flat_prices, 20, 30, sectors={"AAA": "XLK"}, pit_membership=flat_members)
assert abs(float(flat_feats.loc[(flat.index[20], "AAA"), "target"]) - 0.10) < 1e-9

# Feature creation and a dated pattern scan.
events_frame = pd.DataFrame(event_rows)
events_frame["date"] = pd.to_datetime(events_frame["date"])
extras = events.build_event_features(events_frame, index, stocks)
feature_set = features.build(
    prices, horizon=20, long_horizon=60, extras=extras,
    sectors={ticker: "XLK" for ticker in stocks}, pit_membership=membership,
)
assert "target_rank" in feature_set and "target_long_rank" in feature_set
assert not any("reddit" in column.lower() for column in feature_set.columns)

pattern_table = patterns.build_table(
    events_frame,
    close[stocks],
    close,
    horizons=[20, 60],
    shrink_k=20,
    min_events=20,
    min_abs_t=2.0,
    benchmark_map={ticker: "XLK" for ticker in stocks},
)
assert pattern_table.empty or set(pattern_table["horizon"]).issubset({20, 60})

# Fit the rank model and run multiple chronological walk-forward folds.
config = {
    "model": {
        "max_train_rows": 50000,
        "calibration_days": 120,
        "min_train_rows": 3000,
        "min_train_days": 250,
        "backtest_years": 1,
        "backtest_fold_months": 4,
    }
}
as_of = index[-1]
predictions, model_info = model.fit_predict(feature_set, 20, as_of, config)
assert not predictions.empty
assert predictions["rank_pct"].between(0, 1).all()
assert predictions["p_beat"].between(0, 1).all()
assert (predictions["q10"] <= predictions["q90"]).all()
backtest_result = model.backtest(
    feature_set, 20, years=1, fold_months=4, topn=5,
    min_train_days=250, min_train_rows=3000,
)
assert backtest_result is None or backtest_result["folds"] >= 1


# The session resolver uses the NYSE calendar, not the machine's calendar date.
assert price_module.last_completed_session("2026-12-16T12:30:00+00:00").date().isoformat() == "2026-12-15"

# Stub yfinance to test both a fresh close and the stale-price fail-closed path.
class FakeYahoo:
    frame = None

    @classmethod
    def download(cls, tickers, **kwargs):
        return cls.frame.copy()


def yahoo_frame(dates):
    cols = pd.MultiIndex.from_product(
        [["Close", "Volume", "High", "Low"], ["AAA", "SPY"]]
    )
    values = np.ones((len(dates), len(cols)), dtype=float) * 100.0
    for col_no, (field, ticker) in enumerate(cols):
        if field == "Volume":
            values[:, col_no] = 100000
    return pd.DataFrame(values, index=dates, columns=cols)

sys.modules["yfinance"] = FakeYahoo
price_dates = pd.to_datetime(["2026-12-14", "2026-12-15"])
FakeYahoo.frame = yahoo_frame(price_dates)
fresh = price_module.download(
    ["AAA", "SPY"], min_rows=1, min_latest_coverage=1.0,
    expected_session="2026-12-15", required_tickers=["AAA"],
)
assert fresh["meta"]["expected_session"] == "2026-12-15"
assert fresh["meta"]["current_ticker_coverage"] == 1.0
FakeYahoo.frame = yahoo_frame(pd.to_datetime(["2026-12-11"]))   # two sessions behind 12-15
try:
    price_module.download(
        ["AAA", "SPY"], min_rows=1, min_latest_coverage=1.0,
        expected_session="2026-12-15", required_tickers=["AAA"],
    )
    raise AssertionError("stale SPY data should stop the run")
except PriceDataError as exc:
    assert "2026-12-15" in str(exc) and "stale" in str(exc).lower()

# Database migration, prediction scoring, and one score record per scan.
temp_root = Path(tempfile.mkdtemp())
legacy_path = temp_root / "legacy.db"
legacy = sqlite3.connect(legacy_path)
legacy.execute(
    "CREATE TABLE predictions (run_date TEXT, ticker TEXT, horizon INTEGER, entry_price REAL, "
    "exp_excess REAL, p_beat REAL, q10 REAL, q90 REAL, exp_long REAL, verdict TEXT, "
    "is_pick INTEGER DEFAULT 0, news_tone REAL, patterns TEXT, resolved INTEGER DEFAULT 0, "
    "exit_date TEXT, actual_return REAL, bench_return REAL, PRIMARY KEY (run_date,ticker))"
)
legacy.execute("INSERT INTO predictions(run_date,ticker,horizon,entry_price) VALUES('2026-01-01','OLD',5,100)")
legacy.commit()
legacy.close()
migrated = db.connect(legacy_path)
columns = {row[1] for row in migrated.execute("PRAGMA table_info(predictions)")}
assert {"rank_pct", "rank_long_pct", "benchmark_ticker"}.issubset(columns)
assert migrated.execute("SELECT ticker FROM predictions").fetchone()[0] == "OLD"
migrated.close()

connection = db.connect(temp_root / "smoke.db")
assert connection.execute(
    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='social'"
).fetchone()[0] == 0
old_date = index[-30]
first_ticker = predictions.index[0]
prediction_row = {
    "ticker": first_ticker,
    "horizon": 5,  # simulate an unresolved legacy signal for the same as-of date
    "entry_price": float(close.loc[old_date, first_ticker]),
    "p_beat": 0.48,
    "q10": -0.20,
    "q90": 0.10,
    "rank_pct": 0.51,
    "rank_long_pct": 0.5,
    "benchmark_ticker": "SPY",
    "verdict": "Watch",
    "is_pick": 0,
}
tracker.save_predictions(connection, old_date.date().isoformat(), [prediction_row])
prediction_row.update({
    "horizon": 20,
    "p_beat": float(predictions.loc[first_ticker, "p_beat"]),
    "q10": float(predictions.loc[first_ticker, "q10"]),
    "q90": float(predictions.loc[first_ticker, "q90"]),
    "rank_pct": float(predictions.loc[first_ticker, "rank_pct"]),
    "benchmark_ticker": "XLK",
    "verdict": "Invest",
    "is_pick": 1,
})
tracker.save_predictions(connection, old_date.date().isoformat(), [prediction_row])
stored_prediction = connection.execute(
    "SELECT horizon,p_beat,benchmark_ticker FROM predictions WHERE run_date=? AND ticker=?",
    (old_date.date().isoformat(), first_ticker),
).fetchone()
assert stored_prediction["horizon"] == 20 and stored_prediction["benchmark_ticker"] == "XLK"
resolved = tracker.resolve(connection, close)
assert resolved == 1
assert tracker.scoreboard(connection) is not None
run_at = "2026-12-16T12:00:00+00:00"
tracker.save_model_run(connection, run_at, as_of.date().isoformat(), 20, model_info, {"coverage": 1.0})
tracker.save_model_run(connection, run_at, as_of.date().isoformat(), 20, model_info, {"coverage": 1.0}, backtest_result)
assert connection.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0] == 1
assert connection.execute("SELECT backtest_json FROM model_runs").fetchone()[0] is not None or backtest_result is None

# The paper account retains qualifying positions, then exits when they leave the list.
initial_date = index[-45]
keep_date = index[-25]
exit_date = index[-1]
paper_picks = []
for ticker in stocks[:2]:
    row = predictions.loc[ticker].copy()
    row["benchmark_ticker"] = "XLK"
    paper_picks.append((ticker, row))
first = portfolio.update(connection, close, initial_date.date().isoformat(), paper_picks, max_positions=5)
second = portfolio.update(connection, close, keep_date.date().isoformat(), paper_picks, max_positions=5)
assert first["holdings_count"] == 2 and second["holdings_count"] == 2
stale_date = index[-20]
stale_close = close.copy()
stale_close.loc[stale_date, stocks[0]] = np.nan
third = portfolio.update(connection, stale_close, stale_date.date().isoformat(), [], max_positions=5)
assert third["holdings_count"] == 1
assert "sale deferred" in third["trades"]
fourth = portfolio.update(connection, close, exit_date.date().isoformat(), [], max_positions=5)
assert fourth["holdings_count"] == 0
assert "SELL" in fourth["trades"]
assert fourth["spy_value"] > 0

# Verdict logic should allow qualified strong ranks and block low-confidence names.
pick_cfg = {
    "min_rank_percentile": 0.90,
    "watch_rank_percentile": 0.80,
    "min_prob_beat": 0.53,
    "max_downside_q10": -0.12,
    "pattern_block": 0.02,
    "news_block_threshold": -0.25,
}
strong = pd.Series({"rank_pct": 0.95, "p_beat": 0.60, "q10": -0.05})
assert decide(strong, pick_cfg, None, [])[0] == "Invest"
assert decide(strong, pick_cfg, None, [{"shrunk5": -0.03, "kind": "legal_regulatory"}])[0] == "Watch"

assert events.classify("Analyst downgrades Acme and cuts its price target") == "downgrade"
assert events.classify("Acme faces SEC investigation") == "legal_regulatory"
assert events.is_relevant("NVDA", "NVIDIA CORP", "Nvidia unveils new chip") is True
assert events.is_relevant("NVDA", "NVIDIA CORP", "Top 10 dividend stocks for 2027") is False
assert patterns.describe({
    "source": "news", "tone": "negative", "kind": "legal_regulatory",
    "mean5": -0.04, "mean20": -0.06, "hit5": 0.8, "n": 25,
}) .startswith("negative headlines")

print("SMOKE TEST PASSED")
print(f"Predictions: {len(predictions)} | training rows: {model_info['n_train']} | walk-forward folds: "
      f"{backtest_result['folds'] if backtest_result else 0}")
