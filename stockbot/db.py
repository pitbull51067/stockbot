import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    run_date TEXT, ticker TEXT, horizon INTEGER, entry_price REAL,
    exp_excess REAL, p_beat REAL, q10 REAL, q90 REAL, exp_long REAL,
    verdict TEXT, is_pick INTEGER DEFAULT 0, news_tone REAL, patterns TEXT,
    resolved INTEGER DEFAULT 0, exit_date TEXT, actual_return REAL, bench_return REAL,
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
CREATE TABLE IF NOT EXISTS social (
    run_date TEXT, ticker TEXT, mentions INTEGER, sentiment REAL,
    PRIMARY KEY (run_date, ticker)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _migrate_old(path):
    """Databases from the first version have a different predictions table. Keep them as a backup."""
    if not path.exists():
        return
    try:
        c = sqlite3.connect(str(path))
        cols = [r[1] for r in c.execute("PRAGMA table_info(predictions)")]
        c.close()
    except Exception:
        return
    if cols and "exp_excess" not in cols:
        backup = path.with_suffix(".old-version.bak")
        path.replace(backup)
        print(f"  old database from the previous version moved to {backup.name}; starting a fresh one")


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    _migrate_old(path)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value, commit=True):
    conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, str(value)))
    if commit:
        conn.commit()
