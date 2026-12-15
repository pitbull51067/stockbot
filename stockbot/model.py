"""Models that predict how a stock will do RELATIVE TO THE MARKET over the next week (and month),
plus 'bad week' / 'good week' ranges. Confidence is measured on recent held-out days and shrunk
if the model turns out to be overconfident."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .features import FEATURES

PARAMS = dict(max_iter=150, learning_rate=0.05, max_depth=4,
              min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def _logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def usable_features(df):
    """Features with at least 2 distinct real values (e.g. Reddit columns are empty without Reddit keys)."""
    return [f for f in FEATURES if df[f].nunique(dropna=True) >= 2]


def _reg(X, y, **kw):
    return HistGradientBoostingRegressor(**PARAMS, **kw).fit(X, y)


def fit_predict(feats, horizon, as_of, cfg):
    d = feats.index.get_level_values("date")
    train = feats[(d <= as_of) & feats["target"].notna()].sort_index(level="date")
    if len(train) > cfg["model"]["max_train_rows"]:
        train = train.iloc[-cfg["model"]["max_train_rows"]:]
    if len(train) < 5000:
        raise ValueError(f"Not enough training rows ({len(train)}).")
    dates = train.index.get_level_values("date").unique().sort_values()
    td = train.index.get_level_values("date")
    cols = usable_features(train)
    info = {"slope": 0.5, "holdout_corr": None, "calibrated": False, "n_train": len(train), "n_features": len(cols)}
    platt = None

    # ---- Step 1: measure overconfidence on the most recent days the model did NOT train on ----
    cal_days = cfg["model"]["calibration_days"]
    if len(dates) > cal_days + 300:
        tr = train[td <= dates[-cal_days - horizon]]          # embargo so no overlap with holdout
        ho = train[td >= dates[-cal_days]]
        m = _reg(tr[cols], tr["target"].clip(-0.4, 0.4))
        clf = HistGradientBoostingClassifier(**PARAMS).fit(tr[cols], (tr["target"] > 0).astype(int))
        ph, y = m.predict(ho[cols]), ho["target"].to_numpy()
        if np.var(ph) > 0:
            info["slope"] = float(np.clip(np.cov(ph, y)[0, 1] / np.var(ph), 0.0, 1.0))
            info["holdout_corr"] = float(np.corrcoef(ph, y)[0, 1])
        pr = clf.predict_proba(ho[cols])[:, 1]
        yb = (y > 0).astype(int)
        if 0 < yb.mean() < 1:
            platt = LogisticRegression().fit(_logit(pr).reshape(-1, 1), yb)
        info["calibrated"] = True

    # ---- Step 2: final models on all data ----
    X = train[cols]
    mean_m = _reg(X, train["target"].clip(-0.4, 0.4))
    clf = HistGradientBoostingClassifier(**PARAMS).fit(X, (train["target"] > 0).astype(int))
    ya = train["target_abs"].clip(-0.5, 0.6)
    q10_m = _reg(X, ya, loss="quantile", quantile=0.10)
    q90_m = _reg(X, ya, loss="quantile", quantile=0.90)
    tl = train[train["target_long"].notna()]
    long_m = _reg(tl[cols], tl["target_long"].clip(-0.6, 0.8)) if len(tl) > 5000 else None

    latest = feats.xs(as_of, level="date")
    latest = latest[latest["ret_20d"].notna()]
    Xl = latest[cols]
    raw = mean_m.predict(Xl)
    p_raw = clf.predict_proba(Xl)[:, 1]
    p = platt.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1] if platt is not None else 0.5 + 0.5 * (p_raw - 0.5)
    q = np.sort(np.column_stack([q10_m.predict(Xl), q90_m.predict(Xl)]), axis=1)
    out = pd.DataFrame({
        "raw_excess": raw,
        "exp_excess": raw * info["slope"],          # shrunk toward zero if the model proved overconfident
        "p_beat": p,
        "q10": q[:, 0], "q90": q[:, 1],
        "exp_long": (long_m.predict(Xl) * info["slope"]) if long_m is not None else np.nan,
    }, index=latest.index)
    return out, info


def backtest(feats, horizon, weeks, topn=5):
    """Honest check: train only on the past, then see how top picks did on later weeks the model never saw."""
    dates = feats.index.get_level_values("date").unique().sort_values()
    span = weeks * 5 + horizon
    if len(dates) < 300 + span:
        return None
    test_dates = dates[-span:-horizon]
    weekly = pd.Series(test_dates, index=test_dates).groupby(test_dates.to_period("W")).first().tolist()
    if len(weekly) < 4:
        return None
    train_end = dates[dates.get_loc(weekly[0]) - horizon]
    d = feats.index.get_level_values("date")
    train = feats[(d <= train_end) & feats["target"].notna()].sort_index(level="date").iloc[-300000:]
    cols = usable_features(train)
    m = _reg(train[cols], train["target"].clip(-0.4, 0.4))
    ex, ab, uni_ab, hits = [], [], [], []
    for day in weekly:
        rows = feats.xs(day, level="date")
        rows = rows[rows["target"].notna()]
        if len(rows) < 30:
            continue
        pred = pd.Series(m.predict(rows[cols]), index=rows.index)
        top = pred.sort_values(ascending=False).head(topn).index
        ex.append(rows.loc[top, "target"].mean())
        ab.append(rows.loc[top, "target_abs"].mean())
        uni_ab.append(rows["target_abs"].mean())
        hits.append((rows.loc[top, "target"] > 0).mean())
    if not ex:
        return None
    return {"weeks": len(ex), "avg_pick_excess": float(np.mean(ex)), "avg_pick_abs": float(np.mean(ab)),
            "avg_universe_abs": float(np.mean(uni_ab)), "hit_rate": float(np.mean(hits)),
            "beat_weeks": int(np.sum(np.array(ex) > 0))}
