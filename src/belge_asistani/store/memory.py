"""Bellek içi depo: testler ve veritabanısız hızlı deneme için. Süreç kapanınca veriler silinir."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from ..chunking import Chunk
from .base import DocumentRecord, SearchHit, check_lengths


@dataclass
class _StoredChunk:
    id: int
    document_id: int
    page: int
    text: str
    vector: list[float]
    norm: float


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


class MemoryStore:
    kind = "memory"

    def __init__(self, dim: int):
        self.dim = dim
        self._documents: dict[int, DocumentRecord] = {}
        self._chunks: list[_StoredChunk] = []
        self._next_doc = 1
        self._next_chunk = 1
        self._lock = threading.Lock()

    def add_document(
        self,
        *,
        filename: str,
        title: str | None,
        sha256: str,
        page_count: int,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> DocumentRecord:
        check_lengths(chunks, embeddings, self.dim)
        with self._lock:
            record = DocumentRecord(
                id=self._next_doc,
                filename=filename,
                title=title,
                sha256=sha256,
                page_count=page_count,
                chunk_count=len(chunks),
                created_at=datetime.now(timezone.utc),
            )
            self._next_doc += 1
            self._documents[record.id] = record
            for chunk, vector in zip(chunks, embeddings):
                vector = list(vector)
                self._chunks.append(
                    _StoredChunk(self._next_chunk, record.id, chunk.page, chunk.text, vector, _norm(vector))
                )
                self._next_chunk += 1
        return record

    def find_by_sha256(self, sha256: str) -> DocumentRecord | None:
        return next((d for d in self._documents.values() if d.sha256 == sha256), None)

    def get_document(self, document_id: int) -> DocumentRecord | None:
        return self._documents.get(document_id)

    def list_documents(self) -> list[DocumentRecord]:
        return sorted(self._documents.values(), key=lambda d: d.id, reverse=True)

    def delete_document(self, document_id: int) -> bool:
        with self._lock:
            if self._documents.pop(document_id, None) is None:
                return False
            self._chunks = [c for c in self._chunks if c.document_id != document_id]
        return True

    def search(
        self, embedding: Sequence[float], k: int, document_ids: Sequence[int] | None = None
    ) -> list[SearchHit]:
        query_norm = _norm(embedding)
        if not query_norm:
            return []
        allowed = set(document_ids) if document_ids else None
        scored: list[tuple[float, _StoredChunk]] = []
        for chunk in self._chunks:
            if allowed is not None and chunk.document_id not in allowed:
                continue
            if not chunk.norm:
                continue
            score = sum(a * b for a, b in zip(embedding, chunk.vector)) / (query_norm * chunk.norm)
            scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [
            SearchHit(
                chunk_id=c.id,
                document_id=c.document_id,
                filename=self._documents[c.document_id].filename,
                page=c.page,
                text=c.text,
                score=score,
            )
            for score, c in scored[:k]
        ]
