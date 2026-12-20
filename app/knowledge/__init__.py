"""Módulo de fontes históricas curadas, persona versionada e busca textual (T13/T14)."""

from app.knowledge.curated import (
    CuratedChunk,
    CuratedSource,
    EvalQuestion,
    load_curated_corpus,
    load_eval_questions,
)
from app.knowledge.persona import (
    CORPUS_VERSION,
    DEFAULT_PERSONA,
    PERSONA_VERSION,
    PersonaSpec,
    build_grounded_system_prompt,
)
from app.knowledge.search import (
    GroundedAnswer,
    HistoricalTextIndex,
    SearchHit,
    SourceCitation,
)

__all__ = [
    "CORPUS_VERSION",
    "CuratedChunk",
    "CuratedSource",
    "DEFAULT_PERSONA",
    "EvalQuestion",
    "GroundedAnswer",
    "HistoricalTextIndex",
    "PERSONA_VERSION",
    "PersonaSpec",
    "SearchHit",
    "SourceCitation",
    "build_grounded_system_prompt",
    "load_curated_corpus",
    "load_eval_questions",
]
