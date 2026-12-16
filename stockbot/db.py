import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    run_date TEXT, ticker TEXT, horizon INTEGER, entry_price REAL,
    exp_excess REAL, p_beat REAL, q10 REAL, q90 REAL, exp_long REAL,
    verdict TEXT, is_pick INTEGER DEFAULT 0, news_tone REAL, patterns TEXT,
    resolved INTEGER DEFAULT 0, exit_date TEXT, actual_return REAL, bench_return REAL,
    rank_pct REAL, rank_long_pct REAL, benchmark_ticker TEXT,
    PRIMARY KEY (run_date, ticker)
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT, ticker TEXT, date TEXT, source TEXT, kind TEXT,
    tone REAL, relevant INTEGER, detail TEXT,
    PRIMARY KEY (id, ticker)
);
CREATE TABLE IF NOT EXISTS patterns (
    asof TEXT, source TEXT, kind TEXT, tone TEXT, horizon INTEGER,
    n INTEGER, n_eff INTEGER, mean REAL, shrunk REAL, hit REAL, t REAL, replicates INTEGER, validated INTEGER,
    PRIMARY KEY (asof, source, kind, tone, horizon)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    holdout_corr REAL,
    rank_slope REAL,
    n_train INTEGER,
    n_features INTEGER,
    backtest_json TEXT,
    price_health_json TEXT
);
CREATE TABLE IF NOT EXISTS paper_positions (
    ticker TEXT PRIMARY KEY,
    shares REAL NOT NULL,
    entry_date TEXT NOT NULL,
    entry_price REAL NOT NULL,
    last_price REAL NOT NULL,
    benchmark_ticker TEXT
);
CREATE TABLE IF NOT EXISTS paper_runs (
    asof TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    holdings_value REAL NOT NULL,
    total_value REAL NOT NULL,
    spy_value REAL NOT NULL,
    holdings_count INTEGER NOT NULL,
    trades TEXT,
    picks TEXT
);
"""


def _migrate_old(path):
    """Keep databases from incompatible early schemas as a backup."""
    if not path.exists():
        return
    try:
        conn = sqlite3.connect(str(path))
        cols = [row[1] for row in conn.execute("PRAGMA table_info(predictions)")]
        conn.close()
    except Exception:
        return
    if cols and "exp_excess" not in cols:
        backup = path.with_suffix(".old-version.bak")
        path.replace(backup)
        print(f"  old database moved to {backup.name}; a new database will be created")


def _ensure_column(conn, table, definition):
    name = definition.split()[0]
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if name not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    _migrate_old(path)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # Existing databases are upgraded in place; historical predictions are retained.
    _ensure_column(conn, "predictions", "rank_pct REAL")
    _ensure_column(conn, "predictions", "rank_long_pct REAL")
    _ensure_column(conn, "predictions", "benchmark_ticker TEXT")
    conn.commit()
    return conn


def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value, commit=True):
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, str(value)))
    if commit:
        conn.commit()
