"""Executor simples de migrações SQL versionadas com suporte a reversão (T05)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def _ensure_tracking_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def apply_migrations(
    conn: sqlite3.Connection,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> list[str]:
    """Aplica todas as migrações `*_up.sql` ainda não registradas em ordem lexical."""
    _ensure_tracking_table(conn)
    applied = {
        row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: list[str] = []

    for up_file in sorted(migrations_dir.glob("*_up.sql")):
        version = up_file.name.removesuffix("_up.sql")
        if version in applied:
            continue
        sql = up_file.read_text(encoding="utf-8")
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (version, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        newly_applied.append(version)

    return newly_applied


def rollback_migrations(
    conn: sqlite3.Connection,
    steps: int = 1,
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> list[str]:
    """Reverte as últimas `steps` migrações aplicadas usando os arquivos `*_down.sql`."""
    _ensure_tracking_table(conn)
    rows = conn.execute(
        "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT ?",
        (steps,),
    ).fetchall()
    rolled_back: list[str] = []

    for (version,) in rows:
        down_file = migrations_dir / f"{version}_down.sql"
        if not down_file.exists():
            raise FileNotFoundError(f"Arquivo de reversão ausente: {down_file}")
        sql = down_file.read_text(encoding="utf-8")
        conn.executescript(sql)
        conn.execute("DELETE FROM schema_migrations WHERE version = ?", (version,))
        conn.commit()
        rolled_back.append(version)

    return rolled_back
