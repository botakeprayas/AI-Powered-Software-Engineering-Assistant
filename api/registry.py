"""The list of repositories the API knows about (a tiny SQLite file)."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    id            TEXT PRIMARY KEY,
    path          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    added_at      TEXT NOT NULL,
    indexed_at    TEXT,
    version_label TEXT
);
"""


@dataclass(frozen=True)
class RepoEntry:
    id: str
    path: Path
    name: str
    added_at: str
    indexed_at: str | None
    version_label: str | None


def repo_id_for(path: Path) -> str:
    """The same 10 hex characters Phase 8 uses in the memory database file name."""
    text = str(Path(path).resolve()).lower()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _entry(row: sqlite3.Row) -> RepoEntry:
    return RepoEntry(
        row["id"], Path(row["path"]), row["name"], row["added_at"], row["indexed_at"],
        row["version_label"],
    )


class ApiRegistry:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def add(self, path: Path) -> tuple[RepoEntry, bool]:
        """Register a folder. Returns (entry, created). Registering twice is harmless."""
        resolved = Path(path).resolve()
        repo_id = repo_id_for(resolved)
        with self._lock:
            row = self._conn.execute("SELECT * FROM repos WHERE id = ?", (repo_id,)).fetchone()
            created = row is None
            if created:
                self._conn.execute(
                    "INSERT INTO repos (id, path, name, added_at) VALUES (?, ?, ?, ?)",
                    (repo_id, str(resolved), resolved.name or str(resolved), _now()),
                )
                self._conn.commit()
                row = self._conn.execute(
                    "SELECT * FROM repos WHERE id = ?", (repo_id,)
                ).fetchone()
        return _entry(row), created

    def get(self, repo_id: str) -> RepoEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM repos WHERE id = ?", (repo_id,)).fetchone()
        return None if row is None else _entry(row)

    def list(self) -> list[RepoEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM repos ORDER BY name, id").fetchall()
        return [_entry(row) for row in rows]

    def mark_indexed(self, repo_id: str, version_label: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE repos SET indexed_at = ?, version_label = ? WHERE id = ?",
                (_now(), version_label, repo_id),
            )
            self._conn.commit()

    def remove(self, repo_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM repos WHERE id = ?", (repo_id,))
            self._conn.commit()
        return cursor.rowcount > 0