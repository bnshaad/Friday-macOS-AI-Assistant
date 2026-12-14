"""
Persistent SQLite memory for Friday (facts/preferences + conversation history).
Inspired by local-voice-assistant & Finn.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from pathlib import Path

logger = logging.getLogger("friday.memory")

_IGNORED_MEMORY_KEYS = {
    "volume", "sound", "audio", "screen", "display", "battery", "disk", "storage",
    "wifi", "wi-fi", "calendar", "schedule", "mail", "email", "inbox", "files",
    "downloads", "desktop", "documents", "window", "app", "time", "date", "weather",
    "question", "command", "computer", "mac", "macbook", "browser",
}


class MemoryStore:
    """Stores persistent user facts and recent conversation turns in SQLite with RAM cache & FTS5."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._facts_cache: dict[str, str] | None = None
        self._has_fts5 = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            try:
                conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(key, value)")
                existing_fts = conn.execute("SELECT COUNT(*) FROM facts_fts").fetchone()[0]
                existing_facts = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
                if existing_fts == 0 and existing_facts > 0:
                    conn.execute("INSERT INTO facts_fts(key, value) SELECT key, value FROM facts")
                self._has_fts5 = True
            except sqlite3.OperationalError:
                self._has_fts5 = False
        self._refresh_cache()

    def _refresh_cache(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM facts ORDER BY updated_at DESC").fetchall()
        self._facts_cache = {str(k): str(v) for k, v in rows}
        return self._facts_cache

    def remember(self, key: str, value: str) -> None:
        k = key.strip().lower()
        v = value.strip()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (k, v, time.time()),
            )
            if self._has_fts5:
                conn.execute("DELETE FROM facts_fts WHERE key = ?", (k,))
                conn.execute("INSERT INTO facts_fts(key, value) VALUES (?, ?)", (k, v))
        if self._facts_cache is not None:
            # Re-insert so most recent stays first in dict ordering
            self._facts_cache.pop(k, None)
            self._facts_cache = {k: v, **self._facts_cache}
        logger.info(f"Remembered: {k} = {v}")

    def forget(self, key: str) -> bool:
        k = key.strip().lower()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE key = ?", (k,))
            if self._has_fts5:
                conn.execute("DELETE FROM facts_fts WHERE key = ?", (k,))
            removed = cur.rowcount > 0
        if removed and self._facts_cache is not None:
            self._facts_cache.pop(k, None)
        return removed

    def get_all_facts(self) -> dict[str, str]:
        if self._facts_cache is not None:
            return dict(self._facts_cache)
        return dict(self._refresh_cache())

    def search_facts(self, query: str, limit: int = 8) -> list[tuple[str, str]]:
        """Sub-millisecond FTS5 lookup over stored facts without loading embedding models."""
        tokens = [
            t for t in re.findall(r"[a-z0-9]+", (query or "").lower())
            if t not in {"and", "or", "not", "near"}
        ]
        if not tokens:
            return []
        if self._has_fts5:
            fts_q = " OR ".join(f'"{t}"*' for t in tokens[:6])
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT key, value FROM facts_fts WHERE facts_fts MATCH ? ORDER BY rank LIMIT ?",
                        (fts_q, limit),
                    ).fetchall()
                if rows:
                    return [(str(k), str(v)) for k, v in rows]
            except sqlite3.OperationalError:
                pass
        facts = self.get_all_facts()
        hits: list[tuple[str, str]] = []
        for k, v in facts.items():
            hay = f"{k} {v}".lower()
            if any(t in hay for t in tokens):
                hits.append((k, v))
                if len(hits) >= limit:
                    break
        return hits

    def format_facts_for_prompt(self, query: str = "") -> str:
        facts = self.get_all_facts()
        if not facts:
            return ""
        selected: dict[str, str] = {}
        if query:
            for k, v in self.search_facts(query, limit=10):
                selected[k] = v
        for k, v in list(facts.items())[:20]:
            if len(selected) >= 20:
                break
            selected.setdefault(k, v)
        lines = [f"- {k}: {v}" for k, v in selected.items()]
        return "\nUser memory/preferences:\n" + "\n".join(lines)

    def add_turn(self, role: str, content: str, max_turns: int = 12) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversation (role, content, ts) VALUES (?, ?, ?)",
                (role, content, time.time()),
            )
            # Keep only the latest max_turns * 2 rows
            conn.execute(
                """
                DELETE FROM conversation
                WHERE id NOT IN (
                    SELECT id FROM conversation ORDER BY id DESC LIMIT ?
                )
                """,
                (max_turns * 2,),
            )

    def get_recent_turns(self, limit: int = 10) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM conversation ORDER BY id DESC LIMIT ?",
                (limit * 2,),
            ).fetchall()
        return [{"role": str(r), "content": str(c)} for r, c in reversed(rows)]

    def clear_conversation(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversation")

    def extract_and_save_implicit_facts(self, user_text: str) -> list[tuple[str, str]]:
        """Passively capture personal facts stated naturally in speech (zero LLM cost)."""
        text = (user_text or "").strip().rstrip(".!?")
        lower = text.lower()
        if not text or lower.startswith(("what", "who", "where", "when", "why", "how", "is ", "are ", "can ", "remember ", "forget ")):
            return []

        saved: list[tuple[str, str]] = []
        patterns = [
            (re.compile(r"\bmy\s+([a-z][a-z0-9\s]{1,28}?)\s+(?:is|are)\s+([^,.!?]{2,80})$", re.I), None),
            (re.compile(r"\bcall\s+me\s+([a-z][a-z\s]{1,30})$", re.I), "name"),
            (re.compile(r"\bi\s+live\s+in\s+([^,.!?]{2,50})$", re.I), "location"),
            (re.compile(r"\bi\s+(?:study|work)\s+at\s+([^,.!?]{2,60})$", re.I), "affiliation"),
        ]
        for pat, fixed_key in patterns:
            m = pat.search(text)
            if not m:
                continue
            if fixed_key:
                k, v = fixed_key, m.group(1).strip()
            else:
                k, v = m.group(1).strip().lower(), m.group(2).strip()
                if any(word in _IGNORED_MEMORY_KEYS for word in k.split()):
                    continue
            if k and v and len(k.split()) <= 4:
                self.remember(k, v)
                saved.append((k, v))
        return saved

