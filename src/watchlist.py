"""Watchlist CRUD — per-user ticker watchlist stored in SQLite."""
import os
import sqlite3
from datetime import datetime


def _db_path() -> str:
    return os.getenv("SQLITE_DB_PATH", "./data/memory.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    return conn


def add_ticker(user_id: str, ticker: str):
    """Add ticker to user's watchlist (no-op if already present)."""
    ticker = ticker.upper()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO watchlist (user_id, ticker, added_at)
            VALUES (?, ?, ?)
            """,
            (str(user_id), ticker, datetime.utcnow()),
        )
        conn.commit()


def remove_ticker(user_id: str, ticker: str) -> bool:
    """Remove ticker from watchlist. Returns True if it was present."""
    ticker = ticker.upper()
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND ticker = ?",
            (str(user_id), ticker),
        )
        conn.commit()
        return cur.rowcount > 0


def get_watchlist(user_id: str) -> list[str]:
    """Return sorted list of tickers for a user."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT ticker FROM watchlist WHERE user_id = ? ORDER BY added_at",
            (str(user_id),),
        ).fetchall()
    return [r["ticker"] for r in rows]


def get_all_watchlists() -> dict[str, list[str]]:
    """Return {user_id: [tickers]} for all users that have a watchlist."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT user_id, ticker FROM watchlist ORDER BY user_id, added_at"
        ).fetchall()
    result: dict[str, list[str]] = {}
    for r in rows:
        result.setdefault(r["user_id"], []).append(r["ticker"])
    return result
