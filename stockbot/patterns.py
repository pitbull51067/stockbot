"""Learn how dated filings/headlines relate to future sector-relative returns."""
import numpy as np
import pandas as pd


def tone_bucket(source, tone):
    if source != "news" or tone is None or pd.isna(tone):
        return "n/a"
    return "negative" if tone < -0.15 else "positive" if tone > 0.15 else "neutral"


def build_table(events, close, spy, horizons, shrink_k=30, min_events=20, min_abs_t=2.5, benchmark_map=None):
    ev = events[(events["source"] == "sec") | (events["relevant"] == 1)].copy()
    ev = ev[ev["ticker"].isin(close.columns)]
    if ev.empty:
        return pd.DataFrame()
    ev["tone_bucket"] = [tone_bucket(src, tone) for src, tone in zip(ev["source"], ev["tone"])]
    index = close.index
    columns = {ticker: i for i, ticker in enumerate(close.columns)}
    values = close.to_numpy()
    benchmark_map = benchmark_map or {}
    bench_values = {}
    for ticker in close.columns:
        benchmark = benchmark_map.get(ticker, "SPY")
        if benchmark not in bench_values:
            # `spy` may be either the SPY Series (legacy behavior) or a price DataFrame.
            if isinstance(spy, pd.DataFrame):
                source = spy[benchmark] if benchmark in spy.columns else spy["SPY"]
            else:
                source = spy
            bench_values[benchmark] = source.reindex(index).to_numpy()
    ev["pos"] = index.searchsorted(pd.DatetimeIndex(ev["date"]), side="left")
    ev["cj"] = ev["ticker"].map(columns)
    ev["tw"] = ev["ticker"] + ev["date"].dt.strftime("%G-%V")
    midpoint = ev["date"].median()
    rows = []
    for horizon in horizons:
        sub = ev[(ev["pos"] + horizon) < len(index)].copy()
        if sub.empty:
            continue
        positions = sub["pos"].to_numpy()
        col_positions = sub["cj"].to_numpy()
        ticker_names = sub["ticker"].to_numpy()
        stock_excess = values[positions + horizon, col_positions] / values[positions, col_positions] - 1
        relative_bench = np.zeros(len(sub), dtype=float)
        for benchmark in set(benchmark_map.get(t, "SPY") for t in ticker_names):
            use = np.array([benchmark_map.get(t, "SPY") == benchmark for t in ticker_names])
            series = bench_values.get(benchmark)
            if series is None or not np.isfinite(series[positions[use]]).all():
                series = bench_values.get("SPY")
            relative_bench[use] = series[positions[use] + horizon] / series[positions[use]] - 1
        sub["ex"] = stock_excess - relative_bench
        sub = sub[np.isfinite(sub["ex"])]
        if sub.empty:
            continue
        sub["late"] = sub["date"] > midpoint
        for (source, kind, tone_bucket_value), group in sub.groupby(["source", "kind", "tone_bucket"]):
            n_eff = group["tw"].nunique()
            if n_eff < min_events:
                continue
            mean, std = group["ex"].mean(), group["ex"].std()
            t_stat = mean / (std / np.sqrt(n_eff)) if std and std > 0 else 0.0
            early = group.loc[~group["late"], "ex"]
            late = group.loc[group["late"], "ex"]
            replicates = bool(len(early) >= 10 and len(late) >= 10 and np.sign(early.mean()) == np.sign(late.mean()) == np.sign(mean))
            rows.append({
                "source": source, "kind": kind, "tone": tone_bucket_value, "horizon": horizon,
                "n": len(group), "n_eff": n_eff, "mean": float(mean),
                "shrunk": float(mean * n_eff / (n_eff + shrink_k)),
                "hit": float((group["ex"] > 0).mean()), "t": float(t_stat),
                "replicates": int(replicates), "validated": int(replicates and abs(t_stat) >= min_abs_t),
            })
    return pd.DataFrame(rows)


def firing(conn_rows_by_ticker, table, recent_days, min_effect, short_h=20, long_h=60):
    out = {}
    if table is None or table.empty:
        return out
    lookup = {(r.source, r.kind, r.tone, r.horizon): r for r in table.itertuples() if r.validated}
    for ticker, event_rows in conn_rows_by_ticker.items():
        seen, hits = set(), []
        for row in event_rows:
            tone = row["tone"]
            tone_group = tone_bucket(row["source"], tone)
            key = (row["source"], row["kind"], tone_group)
            if key in seen:
                continue
            short = lookup.get(key + (short_h,))
            if short is None or abs(short.shrunk) < min_effect:
                continue
            seen.add(key)
            long = lookup.get(key + (long_h,))
            hits.append({
                "source": row["source"], "kind": row["kind"], "tone": tone_group,
                "shrunk5": short.shrunk, "mean5": short.mean, "hit5": short.hit,
                "n": short.n_eff, "mean20": long.mean if long is not None else None,
                "detail": row["detail"],
            })
        if hits:
            out[ticker] = sorted(hits, key=lambda item: -abs(item["shrunk5"]))
    return out


def describe(pattern):
    source = "SEC filing" if pattern["source"] == "sec" else f"{pattern['tone']} headlines"
    kind = pattern["kind"].replace("_", " ")
    fell = pattern["hit5"] < 0.5
    share = (1 - pattern["hit5"]) if fell else pattern["hit5"]
    long_text = f", {pattern['mean20'] * 100:+.1f}% over 60d" if pattern.get("mean20") is not None else ""
    return (
        f"{source} '{kind}': {pattern['mean5'] * 100:+.1f}% vs sector over 20d{long_text}; "
        f"{'fell' if fell else 'rose'} {share * 100:.0f}% of the time (n={pattern['n']}, held in both halves of history)"
    )


def top_discoveries(table, k=3, horizon=20):
    if table is None or table.empty:
        return []
    selected = table[(table["validated"] == 1) & (table["horizon"] == horizon)]
    long_map = {(row.source, row.kind, row.tone): row.mean for row in table[table["horizon"] == 60].itertuples()}
    output = []
    for row in selected.reindex(selected["shrunk"].abs().sort_values(ascending=False).index).head(k).itertuples():
        output.append({
            "source": row.source, "kind": row.kind, "tone": row.tone,
            "mean5": row.mean, "hit5": row.hit, "n": row.n_eff,
            "mean20": long_map.get((row.source, row.kind, row.tone)), "shrunk5": row.shrunk,
        })
    return output
