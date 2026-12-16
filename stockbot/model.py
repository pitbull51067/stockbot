"""Predict 20-day cross-sectional ranks, probability of beating the sector, and downside risk."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .features import FEATURES

PARAMS = dict(max_iter=140, learning_rate=0.05, max_depth=4,
              min_samples_leaf=150, l2_regularization=1.0, random_state=0)


def _logit(probability):
    probability = np.clip(probability, 0.01, 0.99)
    return np.log(probability / (1 - probability))


def usable_features(frame):
    """Keep only real-valued features declared in the feature module."""
    return [name for name in FEATURES if name in frame and frame[name].nunique(dropna=True) >= 2]


def _reg(x, y, **kwargs):
    return HistGradientBoostingRegressor(**PARAMS, **kwargs).fit(x, y)


def _rank_skill(predicted, actual):
    p = np.asarray(predicted, dtype=float)
    y = np.asarray(actual, dtype=float)
    valid = np.isfinite(p) & np.isfinite(y)
    p, y = p[valid], y[valid]
    if len(p) < 30 or np.std(p) < 1e-10 or np.std(y) < 1e-10:
        return 0.0, 0.0
    corr = float(pd.Series(p).corr(pd.Series(y), method="spearman"))
    centered = p - 0.5
    slope = float(np.cov(centered, y - 0.5, ddof=0)[0, 1] / max(np.var(centered), 1e-12))
    return (corr if np.isfinite(corr) else 0.0), float(np.clip(slope, 0.0, 1.0))


def fit_predict(feats, horizon, as_of, cfg):
    dates_all = feats.index.get_level_values("date")
    train = feats[(dates_all <= as_of) & feats["target_rank"].notna()].sort_index(level="date")
    max_rows = int(cfg["model"].get("max_train_rows", 500000))
    if len(train) > max_rows:
        train = train.iloc[-max_rows:]
    dates = train.index.get_level_values("date").unique().sort_values()
    minimum = int(cfg["model"].get("min_train_rows", 5000))
    if len(train) < minimum:
        raise ValueError(f"Not enough point-in-time training rows ({len(train)}; need {minimum}).")
    min_days = int(cfg["model"].get("min_train_days", 300))
    if len(dates) < min_days:
        raise ValueError(f"Not enough point-in-time training days ({len(dates)}; need {min_days}).")

    cols = usable_features(train)
    if not cols:
        raise ValueError("No usable model features were found.")
    td = train.index.get_level_values("date")
    info = {
        "rank_slope": 0.0,
        "holdout_corr": None,
        "holdout_days": 0,
        "calibrated": False,
        "n_train": int(len(train)),
        "n_features": len(cols),
        "rank_label": "20-day sector-relative cross-sectional percentile",
    }
    platt = None

    # Hold out the newest complete period. The embargo keeps 20-day future labels
    # from bleeding from the holdout into the training set.
    calibration_days = int(cfg["model"].get("calibration_days", 180))
    if len(dates) > calibration_days + min_days + horizon:
        train_cutoff = dates[-calibration_days - horizon - 1]
        holdout_start = dates[-calibration_days]
        fit_rows = train[td <= train_cutoff]
        holdout_rows = train[td >= holdout_start]
        if len(fit_rows) >= minimum and holdout_rows["target_rank"].nunique() > 1:
            rank_model = _reg(fit_rows[cols], fit_rows["target_rank"])
            rank_predictions = rank_model.predict(holdout_rows[cols])
            corr, slope = _rank_skill(rank_predictions, holdout_rows["target_rank"])
            info["holdout_corr"] = corr
            info["rank_slope"] = slope
            info["holdout_days"] = int(holdout_rows.index.get_level_values("date").nunique())

            classes = fit_rows["target"].gt(0).astype(int)
            if classes.nunique() == 2:
                classifier = HistGradientBoostingClassifier(**PARAMS).fit(fit_rows[cols], classes)
                raw_probability = classifier.predict_proba(holdout_rows[cols])[:, 1]
                outcomes = holdout_rows["target"].gt(0).astype(int).to_numpy()
                if np.unique(outcomes).size == 2:
                    platt = LogisticRegression(max_iter=300).fit(_logit(raw_probability).reshape(-1, 1), outcomes)
            info["calibrated"] = platt is not None

    # The 20-day rank is the primary score. The model's unvalidated strength is
    # shrunk toward the neutral 50th percentile, not converted into a return forecast.
    features_x = train[cols]
    rank_model = _reg(features_x, train["target_rank"])

    class_labels = train["target"].gt(0).astype(int)
    if class_labels.nunique() < 2:
        raise ValueError("Training history contains only one class for sector-relative outperformance.")
    classifier = HistGradientBoostingClassifier(**PARAMS).fit(features_x, class_labels)

    risk_rows = train[train["target"].notna()]
    q10_model = _reg(risk_rows[cols], risk_rows["target"], loss="quantile", quantile=0.10)
    q90_model = _reg(risk_rows[cols], risk_rows["target"], loss="quantile", quantile=0.90)

    long_rows = train[train["target_long_rank"].notna()]
    long_model = _reg(long_rows[cols], long_rows["target_long_rank"]) if len(long_rows) >= minimum else None

    latest = feats.xs(as_of, level="date")
    latest = latest[latest["ret_20d"].notna()]
    if latest.empty:
        raise ValueError(f"No stocks have valid features for {pd.Timestamp(as_of).date()}.")
    latest_x = latest[cols]
    raw_rank = rank_model.predict(latest_x)
    slope = float(info["rank_slope"])
    rank = np.clip(0.5 + (raw_rank - 0.5) * slope, 0.0, 1.0)

    raw_prob = classifier.predict_proba(latest_x)[:, 1]
    if platt is not None:
        probability = platt.predict_proba(_logit(raw_prob).reshape(-1, 1))[:, 1]
    else:
        probability = 0.5 + 0.5 * (raw_prob - 0.5)

    q10 = q10_model.predict(latest_x)
    q90 = q90_model.predict(latest_x)
    q = np.sort(np.column_stack([q10, q90]), axis=1)
    rank_long = long_model.predict(latest_x) if long_model is not None else np.full(len(latest), np.nan)

    output = pd.DataFrame({
        "rank_raw": raw_rank,
        "rank_pct": rank,
        "p_beat": probability,
        "q10": q[:, 0],
        "q90": q[:, 1],
        "rank_long_pct": np.clip(rank_long, 0.0, 1.0),
    }, index=latest.index)
    return output, info


def backtest(feats, horizon, years=3, fold_months=6, topn=5, min_train_days=300, min_train_rows=5000):
    """Expanding-window walk-forward test, with several chronological test periods.

    Each test period is ranked using a model fit only on matured labels before that
    period. One observation is taken at the last completed trading close each week,
    matching the data available to the bot's Monday-morning report.
    """
    dates = feats.index.get_level_values("date").unique().sort_values()
    if len(dates) < min_train_days + 252:
        return None
    evaluation_days = min(int(years * 252), len(dates) - min_train_days)
    evaluation_start_pos = len(dates) - evaluation_days
    fold_width = max(42, int(fold_months * 21))
    folds = []
    all_pick_excess, all_hits, all_week_means, all_realized_ranks = [], [], [], []
    fold_start_pos = evaluation_start_pos

    while fold_start_pos < len(dates):
        fold_end_pos = min(fold_start_pos + fold_width, len(dates))
        test_start = dates[fold_start_pos]
        test_end = dates[fold_end_pos - 1]
        train_end_pos = fold_start_pos - horizon
        if train_end_pos <= 0:
            fold_start_pos = fold_end_pos
            continue
        train_end = dates[train_end_pos]
        date_index = feats.index.get_level_values("date")
        training = feats[(date_index <= train_end) & feats["target_rank"].notna()]
        training = training.sort_index(level="date").iloc[-500000:]
        train_dates = training.index.get_level_values("date").nunique()
        cols = usable_features(training)
        if len(training) < min_train_rows or train_dates < min_train_days or not cols:
            fold_start_pos = fold_end_pos
            continue

        rank_model = _reg(training[cols], training["target_rank"])
        test_dates = dates[fold_start_pos:fold_end_pos]
        weekly_days = (
            pd.Series(test_dates, index=test_dates)
            .groupby(test_dates.to_period("W-FRI"))
            .last()
            .tolist()
        )
        fold_excess, fold_hits, fold_ranks = [], [], []
        for day in weekly_days:
            try:
                rows = feats.xs(day, level="date")
            except KeyError:
                continue
            rows = rows[rows["target_rank"].notna()]
            if len(rows) < topn:
                continue
            predicted = pd.Series(rank_model.predict(rows[cols]), index=rows.index)
            selected = predicted.nlargest(topn).index
            realized = rows.loc[selected, "target"]
            ranks = rows.loc[selected, "target_rank"]
            fold_excess.append(float(realized.mean()))
            fold_hits.append(float((realized > 0).mean()))
            fold_ranks.append(float(ranks.mean()))

        if fold_excess:
            weeks_count = len(fold_excess)
            folds.append({
                "start": pd.Timestamp(test_start).date().isoformat(),
                "end": pd.Timestamp(test_end).date().isoformat(),
                "weeks": weeks_count,
                "avg_pick_excess": float(np.mean(fold_excess)),
                "hit_rate": float(np.mean(fold_hits)),
                "avg_realized_rank": float(np.mean(fold_ranks)),
                "beat_weeks": int(np.sum(np.asarray(fold_excess) > 0)),
            })
            all_pick_excess.extend(fold_excess)
            all_hits.extend(fold_hits)
            all_week_means.extend(fold_excess)
            all_realized_ranks.extend(fold_ranks)
        fold_start_pos = fold_end_pos

    if not all_pick_excess:
        return None
    total_beat_weeks = sum(fold["beat_weeks"] for fold in folds)
    return {
        "folds": len(folds),
        "fold_metrics": folds,
        "weeks": len(all_pick_excess),
        "avg_pick_excess": float(np.mean(all_pick_excess)),
        "hit_rate": float(np.mean(all_hits)),
        "avg_realized_rank": float(np.mean(all_realized_ranks)),
        "beat_weeks": int(total_beat_weeks),
        "beat_week_rate": float(total_beat_weeks / len(all_pick_excess)),
    }
