"""Testes de memória opcional: consentimento, continuidade, correção, expiração, exclusão e isolamento (T15)."""

from __future__ import annotations

from pathlib import Path

from app.clock import FakeClock
from app.storage.memory import MemoryService
from app.storage.migrations import apply_migrations, rollback_migrations
from app.storage.repository import StorageRepository


def _setup(tmp_path: Path) -> tuple[StorageRepository, MemoryService, FakeClock]:
    clock = FakeClock()
    repo = StorageRepository(tmp_path / "t15_memory.db", clock=clock)
    with repo.connect() as conn:
        applied = apply_migrations(conn)
        assert applied == ["0001_initial", "0002_memories"]
    repo.upsert_contact_and_conversation(
        contact_id="ct-u1",
        instance="lab",
        external_ref_protected="hash-u1",
        allowed=True,
        conversation_id="conv-u1",
        character_id="senna",
    )
    repo.upsert_contact_and_conversation(
        contact_id="ct-u2",
        instance="lab",
        external_ref_protected="hash-u2",
        allowed=True,
        conversation_id="conv-u2",
        character_id="senna",
    )
    return repo, MemoryService(repo, clock=clock, default_retention_days=30), clock


def test_memory_migration_rollback_and_reapply(tmp_path: Path) -> None:
    repo = StorageRepository(tmp_path / "reversao_0002.db", clock=FakeClock())
    with repo.connect() as conn:
        assert apply_migrations(conn) == ["0001_initial", "0002_memories"]
        assert rollback_migrations(conn, steps=1) == ["0002_memories"]
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "memories" not in tables
        assert "contacts" in tables
        assert apply_migrations(conn) == ["0002_memories"]


def test_ephemeral_by_default_persists_zero_memories_when_opt_in_off(tmp_path: Path) -> None:
    repo, mem, _clk = _setup(tmp_path)

    assert mem.has_consent("ct-u1") is False
    saved = mem.save_session_summary(
        contact_id="ct-u1",
        character_id="senna",
        content="Apelido fictício: Piloto Relâmpago.",
    )
    assert saved is None
    assert mem.list_active_memories("ct-u1", "senna") == []

    with repo.connect() as conn:
        count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert count == 0


def test_opt_in_enables_continuity_correction_and_expiration(tmp_path: Path) -> None:
    _repo, mem, clk = _setup(tmp_path)

    mem.set_consent("ct-u1", True)
    saved = mem.save_session_summary(
        contact_id="ct-u1",
        character_id="senna",
        content="Apelido fictício informado: Relâmpago.",
        retention_days=7,
    )
    assert saved is not None

    # Continuidade na sessão seguinte
    active = mem.list_active_memories("ct-u1", "senna")
    assert len(active) == 1
    assert active[0].content == "Apelido fictício informado: Relâmpago."

    # Correção pelo titular funciona; outro usuário não pode corrigir
    assert mem.correct_memory(contact_id="ct-u2", memory_id=saved.id, new_content="hack") is False
    assert mem.correct_memory(contact_id="ct-u1", memory_id=saved.id, new_content="Apelido corrigido: Trovão.") is True
    assert mem.list_active_memories("ct-u1", "senna")[0].content == "Apelido corrigido: Trovão."

    # Expiração após 7 dias + limpeza
    clk.advance(7 * 86400 + 1)
    assert mem.list_active_memories("ct-u1", "senna") == []
    assert mem.purge_expired() == 1


def test_strict_isolation_and_deletion_between_two_fictional_users_and_characters(tmp_path: Path) -> None:
    _repo, mem, _clk = _setup(tmp_path)
    mem.set_consent("ct-u1", True)
    mem.set_consent("ct-u2", True)

    mem.save_session_summary(contact_id="ct-u1", character_id="senna", content="Segredo fictício de u1.")
    mem.save_session_summary(contact_id="ct-u1", character_id="outro", content="Nota de u1 em outro personagem.")
    mem.save_session_summary(contact_id="ct-u2", character_id="senna", content="Nota fictícia de u2.")

    # Isolamento por usuário e por personagem
    u1_senna = mem.list_active_memories("ct-u1", "senna")
    u1_outro = mem.list_active_memories("ct-u1", "outro")
    u2_senna = mem.list_active_memories("ct-u2", "senna")

    assert [m.content for m in u1_senna] == ["Segredo fictício de u1."]
    assert [m.content for m in u1_outro] == ["Nota de u1 em outro personagem."]
    assert [m.content for m in u2_senna] == ["Nota fictícia de u2."]

    # Exclusão de u1 apaga todas as memórias de u1 e preserva integralmente u2
    deleted = mem.delete_user_memories("ct-u1", revoke_consent=True)
    assert deleted == 2
    assert mem.has_consent("ct-u1") is False
    assert mem.list_active_memories("ct-u1", "senna") == []
    assert [m.content for m in mem.list_active_memories("ct-u2", "senna")] == ["Nota fictícia de u2."]
