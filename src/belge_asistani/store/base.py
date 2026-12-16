from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence

from ..chunking import Chunk


class StoreError(RuntimeError):
    """Depo yapılandırması ya da bağlantısıyla ilgili sorunlar."""


@dataclass(frozen=True)
class DocumentRecord:
    id: int
    filename: str
    title: str | None
    sha256: str
    page_count: int
    chunk_count: int
    created_at: datetime


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    document_id: int
    filename: str
    page: int
    text: str
    score: float  # kosinüs benzerliği, 1 en yakın


class VectorStore(Protocol):
    kind: str

    def add_document(
        self,
        *,
        filename: str,
        title: str | None,
        sha256: str,
        page_count: int,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> DocumentRecord: ...

    def find_by_sha256(self, sha256: str) -> DocumentRecord | None: ...

    def get_document(self, document_id: int) -> DocumentRecord | None: ...

    def list_documents(self) -> list[DocumentRecord]: ...

    def delete_document(self, document_id: int) -> bool: ...

    def search(
        self, embedding: Sequence[float], k: int, document_ids: Sequence[int] | None = None
    ) -> list[SearchHit]: ...


def check_lengths(chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]], dim: int) -> None:
    if len(chunks) != len(embeddings):
        raise StoreError("Parça ve vektör sayıları eşleşmiyor")
    if not chunks:
        raise StoreError("Kaydedilecek parça yok")
    for vector in embeddings:
        if len(vector) != dim:
            raise StoreError(f"Vektör boyutu {len(vector)}, depo {dim} bekliyor")
