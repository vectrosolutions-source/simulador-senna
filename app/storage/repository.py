"""Repositório transacional para contatos, conversas, turnos, inbox e outbox (T05)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from app.clock import Clock, SystemClock


@dataclass(frozen=True)
class InboxJob:
    instance: str
    event_id: str
    status: str
    lease_until: str | None
    attempts: int
    payload_ref: str


@dataclass(frozen=True)
class OutboxIntent:
    instance: str
    event_id: str
    parte: int
    status: str
    provider_ref: str | None
    payload_text: str
    attempts: int


class StorageRepository:
    """Controla transações de inbox/outbox, reserva com expiração e estados incertos."""

    def __init__(self, db_path: str | Path, clock: Clock | None = None) -> None:
        self._db_path = str(db_path)
        self._clock = clock or SystemClock()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def upsert_contact_and_conversation(
        self,
        contact_id: str,
        instance: str,
        external_ref_protected: str,
        allowed: bool,
        conversation_id: str,
        character_id: str = "senna",
        version: str = "v1",
    ) -> None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO contacts
                        (id, instance, external_ref_protected, allowed, memory_opt_in)
                    VALUES (?, ?, ?, ?, 0)
                    """,
                    (contact_id, instance, external_ref_protected, 1 if allowed else 0),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO conversations
                        (id, contact_id, character_id, version)
                    VALUES (?, ?, ?, ?)
                    """,
                    (conversation_id, contact_id, character_id, version),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def persist_inbox_event(
        self,
        instance: str,
        event_id: str,
        payload_ref: str,
    ) -> bool:
        """Persiste evento válido na inbox. Retorna True se novo, False se duplicado."""
        now_iso = self._clock.now().isoformat()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO inbox
                        (instance, event_id, status, lease_until, attempts, payload_ref, created_at)
                    VALUES (?, ?, 'pending', NULL, 0, ?, ?)
                    """,
                    (instance, event_id, payload_ref, now_iso),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim_next_inbox_job(self, lease_seconds: int = 30) -> InboxJob | None:
        """Reserva o próximo trabalho pendente ou com reserva vencida (retomada pós-reinício)."""
        now = self._clock.now()
        now_iso = now.isoformat()
        lease_until_iso = (now + timedelta(seconds=lease_seconds)).isoformat()

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """
                    SELECT instance, event_id, status, lease_until, attempts, payload_ref
                    FROM inbox
                    WHERE status = 'pending'
                       OR (status = 'leased' AND lease_until IS NOT NULL AND lease_until <= ?)
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (now_iso,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None

                new_attempts = int(row["attempts"]) + 1
                conn.execute(
                    """
                    UPDATE inbox
                    SET status = 'leased', lease_until = ?, attempts = ?
                    WHERE instance = ? AND event_id = ?
                    """,
                    (lease_until_iso, new_attempts, row["instance"], row["event_id"]),
                )
                conn.execute("COMMIT")
                return InboxJob(
                    instance=row["instance"],
                    event_id=row["event_id"],
                    status="leased",
                    lease_until=lease_until_iso,
                    attempts=new_attempts,
                    payload_ref=row["payload_ref"],
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_response_and_outbox(
        self,
        *,
        instance: str,
        event_id: str,
        conversation_id: str,
        turn_id: str,
        channel: str,
        response_text: str,
        parte: int = 0,
        expires_at: datetime | None = None,
        before_commit: Callable[[], None] | None = None,
    ) -> bool:
        """Grava turno de resposta, intenção de saída (outbox) e fecha inbox em UMA transação."""
        now_iso = self._clock.now().isoformat()
        exp_iso = expires_at.isoformat() if expires_at else None

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO outbox
                        (instance, event_id, parte, status, provider_ref, payload_text, attempts, updated_at)
                    VALUES (?, ?, ?, 'pending', NULL, ?, 0, ?)
                    """,
                    (instance, event_id, parte, response_text, now_iso),
                )
                created = cur.rowcount == 1
                if created:
                    conn.execute(
                        """
                        INSERT INTO turns
                            (id, conversation_id, channel, role, text, status, occurred_at, expires_at)
                        VALUES (?, ?, ?, 'assistant', ?, 'completed', ?, ?)
                        """,
                        (turn_id, conversation_id, channel, response_text, now_iso, exp_iso),
                    )
                conn.execute(
                    """
                    UPDATE inbox
                    SET status = 'done', lease_until = NULL
                    WHERE instance = ? AND event_id = ?
                    """,
                    (instance, event_id),
                )
                if before_commit is not None:
                    before_commit()
                conn.execute("COMMIT")
                return created
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_outbox_sent(
        self, instance: str, event_id: str, parte: int, provider_ref: str
    ) -> None:
        now_iso = self._clock.now().isoformat()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE outbox
                    SET status = 'sent', provider_ref = ?, attempts = attempts + 1, updated_at = ?
                    WHERE instance = ? AND event_id = ? AND parte = ?
                    """,
                    (provider_ref, now_iso, instance, event_id, parte),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_outbox_uncertain(self, instance: str, event_id: str, parte: int) -> None:
        """Marca envio como incerto após timeout sem confirmação (exige reconciliação)."""
        now_iso = self._clock.now().isoformat()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    UPDATE outbox
                    SET status = 'uncertain', attempts = attempts + 1, updated_at = ?
                    WHERE instance = ? AND event_id = ? AND parte = ?
                    """,
                    (now_iso, instance, event_id, parte),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_user_turn(
        self,
        *,
        conversation_id: str,
        turn_id: str,
        channel: str,
        text: str,
        occurred_at: datetime | None = None,
    ) -> None:
        ts_iso = (occurred_at or self._clock.now()).isoformat()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO turns
                        (id, conversation_id, channel, role, text, status, occurred_at, expires_at)
                    VALUES (?, ?, ?, 'user', ?, 'completed', ?, NULL)
                    """,
                    (turn_id, conversation_id, channel, text, ts_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_turns(self, conversation_id: str) -> list[dict[str, str | None]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, channel, role, text, status, occurred_at, expires_at
                FROM turns
                WHERE conversation_id = ?
                ORDER BY occurred_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_outbox(self, status: str | None = None) -> list[OutboxIntent]:
        with self.connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT instance, event_id, parte, status, provider_ref, payload_text, attempts FROM outbox"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT instance, event_id, parte, status, provider_ref, payload_text, attempts FROM outbox WHERE status = ?",
                    (status,),
                ).fetchall()
            return [
                OutboxIntent(
                    instance=r["instance"],
                    event_id=r["event_id"],
                    parte=int(r["parte"]),
                    status=r["status"],
                    provider_ref=r["provider_ref"],
                    payload_text=r["payload_text"],
                    attempts=int(r["attempts"]),
                )
                for r in rows
            ]
