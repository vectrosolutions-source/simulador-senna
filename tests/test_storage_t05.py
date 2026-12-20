"""Testes de persistência, idempotência 10x paralela, reserva vencida, timeout incerto e reversão (T05)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from app.clock import FakeClock
from app.storage.migrations import apply_migrations, rollback_migrations
from app.storage.repository import StorageRepository


def _setup_repo(tmp_path: Path, clock: FakeClock | None = None) -> StorageRepository:
    db_file = tmp_path / "senna_test.db"
    repo = StorageRepository(db_file, clock=clock or FakeClock())
    with repo.connect() as conn:
        applied = apply_migrations(conn)
        assert "0001_initial" in applied
    repo.upsert_contact_and_conversation(
        contact_id="c-u1",
        instance="lab",
        external_ref_protected="hash-u1",
        allowed=True,
        conversation_id="conv-u1",
    )
    return repo


def test_migration_up_down_up_reversibility(tmp_path: Path) -> None:
    db_file = tmp_path / "reversao.db"
    repo = StorageRepository(db_file, clock=FakeClock())
    expected_tables = {"contacts", "conversations", "turns", "inbox", "outbox", "calls"}

    with repo.connect() as conn:
        applied = apply_migrations(conn)
        assert "0001_initial" in applied
        # Idempotente ao reaplicar
        assert apply_migrations(conn) == []

        tables_after_up = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert expected_tables.issubset(tables_after_up)

        # Reversão ensaiada (DOWN completo)
        assert rollback_migrations(conn, steps=len(applied)) == list(reversed(applied))
        tables_after_down = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert expected_tables.isdisjoint(tables_after_down)

        # Reaplicação limpa após reversão (UP novamente)
        assert apply_migrations(conn) == applied


def test_ten_parallel_duplicate_events_produce_single_outbox_intent(tmp_path: Path) -> None:
    repo = _setup_repo(tmp_path)

    def _ingest_and_process(worker_idx: int) -> tuple[bool, bool]:
        inserted = repo.persist_inbox_event("lab", "evt-dup-1", f"ref://{worker_idx}")
        job = repo.claim_next_inbox_job(lease_seconds=30)
        created_outbox = False
        if job is not None:
            created_outbox = repo.record_response_and_outbox(
                instance=job.instance,
                event_id=job.event_id,
                conversation_id="conv-u1",
                turn_id=f"turn-{worker_idx}",
                channel="text",
                response_text="Olá! Sou uma simulação por IA inspirada em Ayrton Senna.",
            )
        return inserted, created_outbox

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(_ingest_and_process, range(10)))

    assert sum(1 for inserted, _ in results if inserted) == 1
    assert sum(1 for _, created in results if created) == 1

    outbox_items = repo.list_outbox()
    assert len(outbox_items) == 1
    assert outbox_items[0].instance == "lab"
    assert outbox_items[0].event_id == "evt-dup-1"
    assert outbox_items[0].parte == 0
    assert outbox_items[0].status == "pending"

    with repo.connect() as conn:
        inbox_count = conn.execute("SELECT COUNT(*) FROM inbox").fetchone()[0]
        turns_count = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
    assert inbox_count == 1
    assert turns_count == 1


def test_restart_reclaims_expired_lease(tmp_path: Path) -> None:
    clock = FakeClock()
    repo = _setup_repo(tmp_path, clock=clock)
    assert repo.persist_inbox_event("lab", "evt-lease-1", "ref://1") is True

    # Worker 1 reserva e "cai" antes de concluir
    first_claim = repo.claim_next_inbox_job(lease_seconds=30)
    assert first_claim is not None
    assert first_claim.attempts == 1

    # Antes de vencer o prazo, outro worker não pode pegar
    clock.advance(29.0)
    assert repo.claim_next_inbox_job(lease_seconds=30) is None

    # Após reinício e expiração do lease, novo repositório retoma o trabalho
    clock.advance(2.0)
    restarted_repo = StorageRepository(tmp_path / "senna_test.db", clock=clock)
    reclaimed = restarted_repo.claim_next_inbox_job(lease_seconds=30)
    assert reclaimed is not None
    assert reclaimed.event_id == "evt-lease-1"
    assert reclaimed.attempts == 2


def test_timeout_after_send_marks_outbox_uncertain_and_atomic_rollback(tmp_path: Path) -> None:
    clock = FakeClock()
    repo = _setup_repo(tmp_path, clock=clock)
    repo.persist_inbox_event("lab", "evt-timeout-1", "ref://t1")
    job = repo.claim_next_inbox_job(lease_seconds=30)
    assert job is not None

    # Falha simulada antes do commit reverte turno e outbox juntos
    def _boom() -> None:
        raise RuntimeError("falha simulada antes do commit")

    with pytest.raises(RuntimeError):
        repo.record_response_and_outbox(
            instance=job.instance,
            event_id=job.event_id,
            conversation_id="conv-u1",
            turn_id="turn-rollback",
            channel="text",
            response_text="não deve persistir",
            before_commit=_boom,
        )
    assert repo.list_outbox() == []

    # Commit bem-sucedido grava resposta + outbox
    assert (
        repo.record_response_and_outbox(
            instance=job.instance,
            event_id=job.event_id,
            conversation_id="conv-u1",
            turn_id="turn-ok",
            channel="text",
            response_text="resposta de teste",
        )
        is True
    )

    # Timeout durante envio sem confirmação do provedor → status = uncertain
    repo.mark_outbox_uncertain("lab", "evt-timeout-1", parte=0)
    uncertain = repo.list_outbox(status="uncertain")
    pending = repo.list_outbox(status="pending")
    assert len(uncertain) == 1
    assert uncertain[0].attempts == 1
    assert pending == []
