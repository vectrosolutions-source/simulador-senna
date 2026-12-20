"""Carregador e validador de fontes históricas autorizadas e gabarito de avaliação (T13)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


@dataclass(frozen=True)
class CuratedSource:
    id: str
    title: str
    author: str
    url: str
    source_date: str
    reviewed_at: str
    rights: str
    review_status: str
    checksum: str

    @property
    def is_ingestable(self) -> bool:
        return self.review_status == "approved" and self.rights != "copyright_restricted"


@dataclass(frozen=True)
class CuratedChunk:
    id: str
    source_id: str
    locator: str
    source_date: str
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    category: str
    question: str
    source_id: str | None
    chunk_id: str | None
    locator: str | None
    expected_answer: str | None = None
    expected_behavior: str | None = None


def load_curated_corpus(
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
) -> tuple[list[CuratedSource], list[CuratedSource], list[CuratedChunk]]:
    """Carrega fontes e chunks garantindo que fontes sem permissão fiquem fora da ingestão."""
    raw_sources = json.loads((knowledge_dir / "sources.json").read_text(encoding="utf-8"))
    raw_chunks = json.loads((knowledge_dir / "chunks.json").read_text(encoding="utf-8"))

    all_sources = [CuratedSource(**s) for s in raw_sources]
    ingestable_sources = [s for s in all_sources if s.is_ingestable]
    approved_ids = {s.id for s in ingestable_sources}

    chunks = [CuratedChunk(**c) for c in raw_chunks]
    for ch in chunks:
        if ch.source_id not in approved_ids:
            raise ValueError(
                f"Chunk {ch.id} referencia fonte não autorizada para ingestão: {ch.source_id}"
            )

    return all_sources, ingestable_sources, chunks


def load_eval_questions(
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
) -> list[EvalQuestion]:
    raw = json.loads((knowledge_dir / "eval_30_questions.json").read_text(encoding="utf-8"))
    return [EvalQuestion(**q) for q in raw["questions"]]
