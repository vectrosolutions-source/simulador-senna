"""Serviço de memória opcional com consentimento, retenção, correção, expiração e exclusão (T15)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import timedelta

from app.clock import Clock, SystemClock
from app.storage.repository import StorageRepository

DEFAULT_RETENTION_DAYS = 30


@dataclass(frozen=True)
class MemoryItem:
    id: str
    contact_id: str
    character_id: str
    source_turn_id: str | None
    content: str
    created_at: str
    updated_at: str
    expires_at: str


class MemoryService:
    """Gerencia memórias persistentes estritamente sob consentimento (memory_opt_in=1)."""

    def __init__(
        self,
        repository: StorageRepository,
        clock: Clock | None = None,
        default_retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        if default_retention_days <= 0:
            raise ValueError("default_retention_days deve ser positivo")
        self._repo = repository
        self._clock = clock or SystemClock()
        self._default_retention_days = default_retention_days
        # Cache local de derivados (sempre invalidado em correção, expiração e exclusão)
        self._cache: dict[tuple[str, str], list[MemoryItem]] = {}

    def set_consent(self, contact_id: str, opt_in: bool) -> None:
        with self._repo.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE contacts SET memory_opt_in = ? WHERE id = ? AND deleted_at IS NULL",
                    (1 if opt_in else 0, contact_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._invalidate_contact_cache(contact_id)

    def has_consent(self, contact_id: str) -> bool:
        with self._repo.connect() as conn:
            row = conn.execute(
                "SELECT memory_opt_in, deleted_at FROM contacts WHERE id = ?",
                (contact_id,),
            ).fetchone()
            if row is None or row["deleted_at"] is not None:
                return False
            return bool(row["memory_opt_in"])

    def save_session_summary(
        self,
        *,
        contact_id: str,
        character_id: str,
        content: str,
        source_turn_id: str | None = None,
        retention_days: int | None = None,
        memory_id: str | None = None,
    ) -> MemoryItem | None:
        """Persiste resumo/memória APENAS se o contato tiver consentimento ativo."""
        if not self.has_consent(contact_id):
            return None

        days = self._default_retention_days if retention_days is None else retention_days
        if days <= 0:
            raise ValueError("retention_days deve ser positivo")

        now = self._clock.now()
        now_iso = now.isoformat()
        exp_iso = (now + timedelta(days=days)).isoformat()
        mid = memory_id or f"mem-{uuid.uuid4().hex[:12]}"

        with self._repo.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO memories
                        (id, contact_id, character_id, source_turn_id, content, created_at, updated_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (mid, contact_id, character_id, source_turn_id, content.strip(), now_iso, now_iso, exp_iso),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        item = MemoryItem(
            id=mid,
            contact_id=contact_id,
            character_id=character_id,
            source_turn_id=source_turn_id,
            content=content.strip(),
            created_at=now_iso,
            updated_at=now_iso,
            expires_at=exp_iso,
        )
        self._invalidate_contact_cache(contact_id)
        return item

    def list_active_memories(self, contact_id: str, character_id: str) -> list[MemoryItem]:
        """Retorna memórias ativas (não expiradas) isoladas por (contact_id, character_id)."""
        if not self.has_consent(contact_id):
            return []

        now_iso = self._clock.now().isoformat()
        with self._repo.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, contact_id, character_id, source_turn_id, content, created_at, updated_at, expires_at
                FROM memories
                WHERE contact_id = ? AND character_id = ? AND expires_at > ?
                ORDER BY created_at ASC
                """,
                (contact_id, character_id, now_iso),
            ).fetchall()

        items = [
            MemoryItem(
                id=r["id"],
                contact_id=r["contact_id"],
                character_id=r["character_id"],
                source_turn_id=r["source_turn_id"],
                content=r["content"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                expires_at=r["expires_at"],
            )
            for r in rows
        ]
        self._cache[(contact_id, character_id)] = items
        return list(items)

    def correct_memory(self, *, contact_id: str, memory_id: str, new_content: str) -> bool:
        """Permite ao próprio contato corrigir uma memória existente (isolado por contact_id)."""
        now_iso = self._clock.now().isoformat()
        with self._repo.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, updated_at = ?
                    WHERE id = ? AND contact_id = ?
                    """,
                    (new_content.strip(), now_iso, memory_id, contact_id),
                )
                conn.execute("COMMIT")
                updated = cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if updated:
            self._invalidate_contact_cache(contact_id)
        return updated

    def purge_expired(self) -> int:
        """Remove memórias expiradas do banco e invalida caches."""
        now_iso = self._clock.now().isoformat()
        with self._repo.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("DELETE FROM memories WHERE expires_at <= ?", (now_iso,))
                conn.execute("COMMIT")
                deleted = cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if deleted > 0:
            self._cache.clear()
        return deleted

    def delete_user_memories(
        self,
        contact_id: str,
        *,
        character_id: str | None = None,
        revoke_consent: bool = False,
    ) -> int:
        """Exclui memórias e derivados em cache do contato (e opcionalmente revoga consentimento)."""
        with self._repo.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if character_id is None:
                    cur = conn.execute("DELETE FROM memories WHERE contact_id = ?", (contact_id,))
                else:
                    cur = conn.execute(
                        "DELETE FROM memories WHERE contact_id = ? AND character_id = ?",
                        (contact_id, character_id),
                    )
                if revoke_consent:
                    conn.execute("UPDATE contacts SET memory_opt_in = 0 WHERE id = ?", (contact_id,))
                conn.execute("COMMIT")
                deleted = cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._invalidate_contact_cache(contact_id)
        return deleted

    def _invalidate_contact_cache(self, contact_id: str) -> None:
        for key in [k for k in self._cache if k[0] == contact_id]:
            del self._cache[key]
