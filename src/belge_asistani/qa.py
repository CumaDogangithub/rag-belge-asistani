"""Soru-cevap: soruyu göm, en yakın parçaları bul, modelden kaynaklı cevap iste."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Sequence

from .embeddings import Embedder
from .llm import LLM
from .prompts import NO_ANSWER, SYSTEM_PROMPT, build_prompt
from .store import SearchHit, VectorStore

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[SearchHit]
    cited: list[int] = field(default_factory=list)  # cevapta geçen kaynak numaraları (1'den)
    model: str | None = None
    elapsed_ms: int = 0

    @property
    def answered(self) -> bool:
        return self.model is not None


def cited_numbers(text: str, count: int) -> list[int]:
    numbers = []
    for match in _CITATION.findall(text):
        n = int(match)
        if 1 <= n <= count and n not in numbers:
            numbers.append(n)
    return numbers


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(
        self, query: str, k: int, min_score: float = 0.0, document_ids: Sequence[int] | None = None
    ) -> list[SearchHit]:
        vector = self.embedder.embed([query])[0]
        hits = self.store.search(vector, k, document_ids)
        return [h for h in hits if h.score >= min_score]


class QAService:
    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 4, min_score: float = 0.15):
        self.retriever, self.llm = retriever, llm
        self.top_k, self.min_score = top_k, min_score

    def ask(
        self, question: str, top_k: int | None = None, document_ids: Sequence[int] | None = None
    ) -> Answer:
        started = time.perf_counter()
        hits = self.retriever.search(question, top_k or self.top_k, self.min_score, document_ids)
        if not hits:
            # Kaynak yoksa modeli hiç çağırmayız: uydurma cevap riskini ve maliyeti önler
            return Answer(question, NO_ANSWER, [], elapsed_ms=_ms(started))
        text = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, hits))
        return Answer(
            question=question,
            answer=text,
            sources=hits,
            cited=cited_numbers(text, len(hits)),
            model=f"{self.llm.name}:{self.llm.model}",
            elapsed_ms=_ms(started),
        )


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
