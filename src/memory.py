"""SQLite-backed conversation memory, per Telegram user."""
import os
import sqlite3
from datetime import datetime


def _db_path() -> str:
    return os.getenv("SQLITE_DB_PATH", "./data/memory.db")


def _connect() -> sqlite3.Connection:
    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    TEXT NOT NULL,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                user_id    TEXT NOT NULL,
                ticker     TEXT NOT NULL,
                added_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, ticker)
            )
        """)
        conn.commit()


def save_message(user_id: str, role: str, content: str):
    """Persist a single message (role: 'user' or 'assistant')."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations (user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (str(user_id), role, content, datetime.utcnow()),
        )
        conn.commit()


def get_history(user_id: str, limit: int = 10) -> list[dict]:
    """Return the last `limit` messages for a user, oldest first."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM conversations
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (str(user_id), limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_history(user_id: str):
    """Delete all conversation history for a user."""
    with _connect() as conn:
        conn.execute("DELETE FROM conversations WHERE user_id = ?", (str(user_id),))
        conn.commit()
