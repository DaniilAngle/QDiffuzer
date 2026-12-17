"""SQLite store for deduplicated findings and run statistics. Safe to share
between worker processes."""
from __future__ import annotations

import json
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS findings (
    sig          TEXT PRIMARY KEY,
    backend      TEXT NOT NULL,
    kind         TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'new',  -- new|suspect|approximation|filed|fixed|false-positive|wontfix
    title        TEXT,
    detail       TEXT,
    hint         TEXT,
    configs      TEXT,      -- json {config: outcome kind} on the minimized case
    cross        TEXT,      -- json {"backend/config": outcome kind}
    versions     TEXT,      -- json
    seed         INTEGER,
    compile_seed INTEGER,
    trigger_config TEXT,
    original     TEXT,      -- circuit json
    minimized    TEXT,      -- circuit json
    report_dir   TEXT,
    issue_url    TEXT,
    first_seen   REAL,
    last_seen    REAL,
    hits         INTEGER DEFAULT 1,
    filed_at     REAL,
    fixed_in     TEXT,
    label        TEXT,      -- auto triage: approximation|tolerance-bug|miscompile (mismatches only)
    amplification REAL,     -- error distance / largest near-special angle offset
    label_note   TEXT
);
CREATE TABLE IF NOT EXISTS stats (
    worker   TEXT PRIMARY KEY,
    circuits INTEGER, compiles INTEGER, failures INTEGER, updated REAL
);
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, timeout=60)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self):
        """Add columns introduced after a database was created."""
        have = {r[1] for r in self.db.execute("PRAGMA table_info(findings)")}
        for col, typ in (("label", "TEXT"), ("amplification", "REAL"), ("label_note", "TEXT")):
            if col not in have:
                try:
                    self.db.execute(f"ALTER TABLE findings ADD COLUMN {col} {typ}")
                except sqlite3.OperationalError:
                    pass  # another worker process added it first

    def seen(self, sig: str) -> bool:
        return self.db.execute("SELECT 1 FROM findings WHERE sig=?", (sig,)).fetchone() is not None

    def hit(self, sig: str):
        self.db.execute("UPDATE findings SET hits=hits+1, last_seen=? WHERE sig=?", (time.time(), sig))
        self.db.commit()

    def add(self, **f):
        now = time.time()
        f.setdefault("first_seen", now)
        f.setdefault("last_seen", now)
        for k in ("configs", "cross", "versions"):
            if k in f and not isinstance(f[k], str):
                f[k] = json.dumps(f[k], sort_keys=True)
        cols = ",".join(f)
        self.db.execute(f"INSERT OR IGNORE INTO findings ({cols}) VALUES ({','.join('?' * len(f))})",
                        tuple(f.values()))
        self.db.commit()

    def update(self, sig: str, **f):
        sets = ",".join(f"{k}=?" for k in f)
        self.db.execute(f"UPDATE findings SET {sets} WHERE sig=?", (*f.values(), sig))
        self.db.commit()

    def get(self, sig: str):
        row = self.db.execute("SELECT * FROM findings WHERE sig LIKE ?", (sig + "%",)).fetchall()
        if len(row) != 1:
            return None
        return _decode(row[0])

    def list(self, status: str | None = None):
        q = "SELECT * FROM findings"
        args: tuple = ()
        if status:
            q += " WHERE status=?"
            args = (status,)
        return [_decode(r) for r in self.db.execute(q + " ORDER BY first_seen", args)]

    def filed_since(self, t: float) -> int:
        return self.db.execute("SELECT COUNT(*) FROM findings WHERE filed_at>?", (t,)).fetchone()[0]

    def put_stats(self, worker, circuits, compiles, failures):
        self.db.execute("INSERT OR REPLACE INTO stats VALUES (?,?,?,?,?)",
                        (worker, circuits, compiles, failures, time.time()))
        self.db.commit()

    def totals(self):
        r = self.db.execute("SELECT SUM(circuits), SUM(compiles), SUM(failures) FROM stats").fetchone()
        return tuple(x or 0 for x in r)


def _decode(row) -> dict:
    d = dict(row)
    for k in ("configs", "cross", "versions"):
        if d.get(k):
            d[k] = json.loads(d[k])
    return d
