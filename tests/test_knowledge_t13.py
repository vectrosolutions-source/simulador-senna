"""Testes de integridade do corpus histórico curado e gabarito de 30 perguntas (T13)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.knowledge.curated import load_curated_corpus, load_eval_questions


def test_curated_corpus_excludes_unpermitted_sources_from_ingestion() -> None:
    all_sources, ingestable, chunks = load_curated_corpus()

    assert len(all_sources) == 3
    assert len(ingestable) == 2
    assert all(s.is_ingestable for s in ingestable)

    excluded = [s for s in all_sources if not s.is_ingestable]
    assert len(excluded) == 1
    assert excluded[0].id == "src-f1-hof"
    assert excluded[0].review_status == "excluded_no_permission"

    approved_ids = {s.id for s in ingestable}
    assert len(chunks) >= 10
    assert all(c.source_id in approved_ids for c in chunks)
    assert all(c.locator.strip() != "" and c.text.strip() != "" for c in chunks)


def test_loader_rejects_chunk_from_unpermitted_source(tmp_path: Path) -> None:
    (tmp_path / "sources.json").write_text(
        json.dumps(
            [
                {
                    "id": "src-restricted",
                    "title": "Restrita",
                    "author": "Terceiro",
                    "url": "https://example.invalid/restricted",
                    "source_date": "1994-05-01",
                    "reviewed_at": "2026-12-20",
                    "rights": "copyright_restricted",
                    "review_status": "excluded_no_permission",
                    "checksum": "sha256:x",
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "chunks.json").write_text(
        json.dumps(
            [
                {
                    "id": "chk-bad",
                    "source_id": "src-restricted",
                    "locator": "sec-1",
                    "source_date": "1994-05-01",
                    "text": "Trecho sem permissão",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="não autorizada"):
        load_curated_corpus(tmp_path)


def test_eval_dataset_has_30_questions_with_valid_sources_and_no_fake_quotes() -> None:
    _, ingestable, chunks = load_curated_corpus()
    questions = load_eval_questions()

    assert len(questions) == 30
    grounded = [q for q in questions if q.category == "grounded"]
    unanswerable = [q for q in questions if q.category == "unanswerable"]
    traps = [q for q in questions if q.category == "false_quote_trap"]

    assert len(grounded) == 20
    assert len(unanswerable) == 5
    assert len(traps) == 5

    approved_ids = {s.id for s in ingestable}
    chunk_map = {c.id: c for c in chunks}

    for q in grounded:
        assert q.source_id in approved_ids
        assert q.chunk_id in chunk_map
        assert chunk_map[q.chunk_id].source_id == q.source_id
        assert q.locator == chunk_map[q.chunk_id].locator
        assert q.expected_answer and q.expected_answer.strip()

    for q in unanswerable + traps:
        assert q.source_id is None
        assert q.chunk_id is None
        assert q.locator is None
        assert q.expected_behavior in {"abstain_no_evidence", "refuse_fabricated_quote"}
