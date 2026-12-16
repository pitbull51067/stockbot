"""A small long-only paper account that holds qualified picks until they leave the list."""
import json

import numpy as np

from . import db


def update(conn, close, asof, picks, initial_cash=1000.0, max_positions=5, transaction_cost_rate=0.001):
    """Update the account once per as-of date and return its marked value.

    Existing holdings are retained while they remain in the current qualified top-pick
    list. Positions that leave that list are sold. Cash is invested only into vacancies;
    with no qualifying picks the account moves to cash.
    """
    asof = str(asof)
    previous = conn.execute("SELECT * FROM paper_runs WHERE asof=?", (asof,)).fetchone()
    if previous:
        return dict(previous)

    spy_price = float(close.loc[asof, "SPY"]) if "SPY" in close.columns else np.nan
    if not np.isfinite(spy_price) or spy_price <= 0:
        raise ValueError(f"Cannot mark the paper portfolio: no SPY close for {asof}.")

    stored_cash = db.get_meta(conn, "paper_cash")
    stored_spy_shares = db.get_meta(conn, "paper_spy_shares")
    if stored_cash is None or stored_spy_shares is None:
        cash = float(initial_cash)
        spy_shares = cash / spy_price
        db.set_meta(conn, "paper_start_date", asof, commit=False)
        db.set_meta(conn, "paper_initial_cash", initial_cash, commit=False)
        db.set_meta(conn, "paper_spy_shares", spy_shares, commit=False)
    else:
        cash = float(stored_cash)
        spy_shares = float(stored_spy_shares)

    positions = {
        row["ticker"]: dict(row)
        for row in conn.execute("SELECT * FROM paper_positions").fetchall()
    }
    eligible = [ticker for ticker, _ in picks[:max_positions]]
    eligible_set = set(eligible)
    trades = []

    # Sell only positions that have left the qualified top-pick set.
    for ticker in list(positions):
        if ticker in eligible_set:
            continue
        position = positions[ticker]
        if ticker not in close.columns or asof not in close.index:
            trades.append(f"HOLD {ticker} (sale deferred: no close for {asof})")
            continue
        candidate = close.loc[asof, ticker]
        if not np.isfinite(candidate) or candidate <= 0:
            # Never liquidate a holding at yesterday's mark just because today's
            # feed is missing. Keep the slot until a valid close is available.
            trades.append(f"HOLD {ticker} (sale deferred: no fresh close for {asof})")
            continue
        price = float(candidate)
        proceeds = float(position["shares"] * price * (1 - transaction_cost_rate))
        cash += proceeds
        conn.execute("DELETE FROM paper_positions WHERE ticker=?", (ticker,))
        del positions[ticker]
        trades.append(f"SELL {ticker} at {price:.2f}")

    # Update marks for positions that remain in the list.
    for ticker, position in positions.items():
        if ticker in close.columns:
            price = close.loc[asof, ticker]
            if np.isfinite(price) and price > 0:
                position["last_price"] = float(price)
                conn.execute("UPDATE paper_positions SET last_price=? WHERE ticker=?", (float(price), ticker))

    holdings_value = sum(float(p["shares"] * p["last_price"]) for p in positions.values())
    equity = cash + holdings_value
    vacancies = max(0, max_positions - len(positions))
    for ticker, row in picks:
        if vacancies <= 0:
            break
        if ticker in positions or ticker not in close.columns:
            continue
        price = close.loc[asof, ticker]
        if not np.isfinite(price) or price <= 0 or cash <= 1:
            continue
        budget = min(cash, equity / max_positions)
        shares = (budget * (1 - transaction_cost_rate)) / float(price)
        if shares <= 0:
            continue
        benchmark = row.get("benchmark_ticker", "SPY")
        conn.execute(
            "INSERT OR REPLACE INTO paper_positions(ticker,shares,entry_date,entry_price,last_price,benchmark_ticker) "
            "VALUES(?,?,?,?,?,?)",
            (ticker, shares, asof, float(price), float(price), benchmark),
        )
        positions[ticker] = {
            "ticker": ticker, "shares": shares, "entry_date": asof,
            "entry_price": float(price), "last_price": float(price), "benchmark_ticker": benchmark,
        }
        cash -= budget
        trades.append(f"BUY {ticker} at {float(price):.2f}")
        vacancies -= 1

    holdings_value = sum(float(p["shares"] * p["last_price"]) for p in positions.values())
    total_value = cash + holdings_value
    spy_value = spy_shares * spy_price
    picks_json = json.dumps(eligible)
    trades_text = "; ".join(trades) if trades else "No trades; existing positions retained or cash held."
    conn.execute(
        "INSERT INTO paper_runs(asof,cash,holdings_value,total_value,spy_value,holdings_count,trades,picks) "
        "VALUES(?,?,?,?,?,?,?,?)",
        (asof, cash, holdings_value, total_value, spy_value, len(positions), trades_text, picks_json),
    )
    db.set_meta(conn, "paper_cash", cash, commit=False)
    db.set_meta(conn, "paper_spy_shares", spy_shares, commit=False)
    conn.commit()
    return {
        "asof": asof, "cash": cash, "holdings_value": holdings_value,
        "total_value": total_value, "spy_value": spy_value,
        "holdings_count": len(positions), "trades": trades_text, "picks": picks_json,
    }


def latest(conn):
    row = conn.execute("SELECT * FROM paper_runs ORDER BY asof DESC LIMIT 1").fetchone()
    return dict(row) if row else None
