"""Camada de persistência transacional, migrações e inbox/outbox (CONTRATOS.md / T05)."""

from app.storage.migrations import apply_migrations, rollback_migrations
from app.storage.repository import InboxJob, OutboxIntent, StorageRepository

__all__ = [
    "InboxJob",
    "OutboxIntent",
    "StorageRepository",
    "apply_migrations",
    "rollback_migrations",
]
