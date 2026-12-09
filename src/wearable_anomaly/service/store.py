"""SQLite storage for each user's daily features.

One row per user and day. Scores are not stored; they are recomputed from
the stored history on every request, so a model or threshold update applies
to old days as well.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pandas as pd

from ..features import FEATURE_COLUMNS

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS days (
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    {", ".join(f"{c} REAL" for c in FEATURE_COLUMNS)},
    ingested_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, date)
);
CREATE INDEX IF NOT EXISTS days_ingested ON days (ingested_at);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.executescript(SCHEMA)

    def upsert_days(self, user_id: str, days: pd.DataFrame) -> int:
        cols = ["user_id", "date", *FEATURE_COLUMNS]
        rows = []
        for date, row in days.iterrows():
            vals = [None if pd.isna(row.get(c)) else float(row.get(c)) for c in FEATURE_COLUMNS]
            rows.append([user_id, pd.Timestamp(date).strftime("%Y-%m-%d"), *vals])
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in FEATURE_COLUMNS)
        sql = (f"INSERT INTO days ({', '.join(cols)}) VALUES ({placeholders}) "
               f"ON CONFLICT(user_id, date) DO UPDATE SET {updates}, "
               "ingested_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now')")
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()
        return len(rows)

    def history(self, user_id: str, max_days: int = 400) -> pd.DataFrame:
        with self._lock:
            df = pd.read_sql_query(
                f"SELECT date, {', '.join(FEATURE_COLUMNS)} FROM days WHERE user_id=? "
                "ORDER BY date DESC LIMIT ?", self._conn, params=(user_id, max_days))
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date").sort_index().astype(float)

    def recent(self, limit: int) -> pd.DataFrame:
        with self._lock:
            df = pd.read_sql_query(
                f"SELECT user_id, date, {', '.join(FEATURE_COLUMNS)} FROM days "
                "ORDER BY ingested_at DESC LIMIT ?", self._conn, params=(limit,))
        df["date"] = pd.to_datetime(df["date"])
        return df

    def delete_user(self, user_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM days WHERE user_id=?", (user_id,))
            self._conn.commit()
        return cur.rowcount

    def users(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT DISTINCT user_id FROM days")]
