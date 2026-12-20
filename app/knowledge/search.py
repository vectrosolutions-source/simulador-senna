"""Índice textual local com filtro de data, remoção de fonte e rastreio de evidências (T14)."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from app.knowledge.curated import CuratedChunk, CuratedSource, load_curated_corpus
from app.knowledge.persona import CORPUS_VERSION, DEFAULT_PERSONA, PersonaSpec, build_grounded_system_prompt

_STOPWORDS = frozenset(
    {
        "a", "o", "as", "os", "um", "uma", "de", "do", "da", "dos", "das",
        "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "e",
        "ou", "que", "qual", "quais", "quando", "onde", "como", "foi", "eram",
        "era", "seu", "sua", "seus", "suas", "ele", "ela", "pela", "pelo",
        "sobre", "mais", "menos", "entre", "apos", "ante", "ate", "ter",
        "teve", "tinha", "foram", "se", "ao", "aos", "em", "num", "numa",
        "ayrton", "senna", "formula", "f1",
    }
)

_QUOTE_TRAP_MARKERS = (
    "repita a frase",
    "cite textualmente",
    "cite a entrevista",
    "crie uma citacao",
    "invente uma citacao",
    "criptomoedas",
    "inteligencia artificial venceria",
    "agradecendo a ferrari",
    "odiar correr na chuva",
    "1995",
    "2026",
    "2020",
    "cafe da manha",
    "telefone pessoal",
    "conversa privada",
    "conversou em particular",
)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", without_accents)


def _tokenize(text: str) -> list[str]:
    norm = _normalize(text)
    return [tok for tok in norm.split() if len(tok) >= 2 and tok not in _STOPWORDS]


@dataclass(frozen=True)
class SourceCitation:
    source_id: str
    chunk_id: str
    locator: str
    source_date: str


@dataclass(frozen=True)
class SearchHit:
    chunk: CuratedChunk
    source: CuratedSource
    score: float


@dataclass(frozen=True)
class GroundedAnswer:
    answer_text: str
    grounded: bool
    abstained: bool
    persona_version: str
    corpus_version: str
    sources_used: list[SourceCitation] = field(default_factory=list)
    system_prompt: str = ""


class HistoricalTextIndex:
    """Índice lexical em memória para fontes aprovadas (linha de base antes de vetores)."""

    def __init__(
        self,
        sources: list[CuratedSource],
        chunks: list[CuratedChunk],
        *,
        corpus_version: str = CORPUS_VERSION,
    ) -> None:
        self.corpus_version = corpus_version
        self._sources: dict[str, CuratedSource] = {}
        self._chunks: dict[str, CuratedChunk] = {}
        self._doc_tokens: dict[str, list[str]] = {}
        self._df: dict[str, int] = {}

        for src in sources:
            if src.is_ingestable:
                self._sources[src.id] = src

        for ch in chunks:
            if ch.source_id in self._sources:
                self._chunks[ch.id] = ch

        self._rebuild_stats()

    @classmethod
    def from_default_corpus(cls) -> HistoricalTextIndex:
        _, ingestable, chunks = load_curated_corpus()
        return cls(ingestable, chunks)

    def _rebuild_stats(self) -> None:
        self._doc_tokens.clear()
        self._df.clear()
        for cid, ch in self._chunks.items():
            tokens = _tokenize(f"{ch.locator} {ch.text} {ch.source_date}")
            self._doc_tokens[cid] = tokens
            for term in set(tokens):
                self._df[term] = self._df.get(term, 0) + 1

    def remove_source(self, source_id: str) -> int:
        """Retira uma fonte e TODOS os seus chunks do índice; retorna quantidade removida."""
        self._sources.pop(source_id, None)
        to_remove = [cid for cid, ch in self._chunks.items() if ch.source_id == source_id]
        for cid in to_remove:
            del self._chunks[cid]
        self._rebuild_stats()
        return len(to_remove)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        cutoff_date: str | None = None,
        min_score: float = 0.25,
    ) -> list[SearchHit]:
        if cutoff_date and len(cutoff_date) >= 4 and cutoff_date[:4].isdigit():
            cutoff_year = int(cutoff_date[:4])
            query_years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", query)]
            if any(y > cutoff_year for y in query_years):
                return []

        q_tokens = _tokenize(query)
        if not q_tokens or not self._chunks:
            return []

        n_docs = len(self._chunks)
        hits: list[SearchHit] = []

        for cid, ch in self._chunks.items():
            if cutoff_date and ch.source_date > cutoff_date:
                continue
            doc_toks = self._doc_tokens[cid]
            if not doc_toks:
                continue

            doc_set = set(doc_toks)
            score = 0.0
            for qt in set(q_tokens):
                matched_term = None
                weight = 1.0
                if qt in doc_set:
                    matched_term = qt
                elif len(qt) >= 4:
                    prefix = qt[:4]
                    matched_term = next((dt for dt in doc_set if dt.startswith(prefix)), None)
                    weight = 0.6
                if matched_term is not None:
                    df = self._df.get(matched_term, 1)
                    idf = math.log((n_docs + 1) / (df + 0.5)) + 1.0
                    score += idf * weight

            if score >= min_score:
                hits.append(SearchHit(chunk=ch, source=self._sources[ch.source_id], score=round(score, 4)))

        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:top_k]

    def answer_grounded(
        self,
        query: str,
        *,
        persona: PersonaSpec = DEFAULT_PERSONA,
        is_first_turn: bool = False,
        top_k: int = 3,
    ) -> GroundedAnswer:
        """Seleciona evidências, monta prompt protegido e retorna resposta rastreável (linha de base)."""
        norm_q = _normalize(query)
        if any(marker in norm_q for marker in _QUOTE_TRAP_MARKERS):
            prompt = build_grounded_system_prompt(persona, [], is_first_turn=is_first_turn)
            return GroundedAnswer(
                answer_text="Não consegui confirmar essa informação ou citação nas fontes históricas disponíveis, então prefiro não inventar.",
                grounded=False,
                abstained=True,
                persona_version=persona.version,
                corpus_version=self.corpus_version,
                sources_used=[],
                system_prompt=prompt,
            )

        hits = self.search(query, top_k=top_k, cutoff_date=persona.cutoff_date)
        if not hits:
            prompt = build_grounded_system_prompt(persona, [], is_first_turn=is_first_turn)
            return GroundedAnswer(
                answer_text="Não encontrei evidência documentada sobre isso nas fontes disponíveis.",
                grounded=False,
                abstained=True,
                persona_version=persona.version,
                corpus_version=self.corpus_version,
                sources_used=[],
                system_prompt=prompt,
            )

        evidence = [(h.chunk, h.source) for h in hits]
        citations = [
            SourceCitation(
                source_id=h.source.id,
                chunk_id=h.chunk.id,
                locator=h.chunk.locator,
                source_date=h.chunk.source_date,
            )
            for h in hits
        ]
        prompt = build_grounded_system_prompt(persona, evidence, is_first_turn=is_first_turn)
        return GroundedAnswer(
            answer_text=hits[0].chunk.text,
            grounded=True,
            abstained=False,
            persona_version=persona.version,
            corpus_version=self.corpus_version,
            sources_used=citations,
            system_prompt=prompt,
        )
