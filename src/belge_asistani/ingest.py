"""PDF yükleme hattı: oku, parçala, göm, kaydet."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from .chunking import chunk_pages
from .config import Settings
from .embeddings import Embedder
from .pdf import PDFError, parse_pdf
from .store import DocumentRecord, VectorStore


@dataclass(frozen=True)
class IngestResult:
    document: DocumentRecord
    created: bool  # False: aynı içerik daha önce yüklenmiş


def safe_filename(name: str | None) -> str:
    base = PurePath((name or "").replace("\\", "/")).name.strip()
    return base[:255] or "belge.pdf"


class Ingestor:
    def __init__(self, store: VectorStore, embedder: Embedder, settings: Settings, batch_size: int = 64):
        self.store, self.embedder, self.settings = store, embedder, settings
        self.batch_size = batch_size

    def ingest(self, data: bytes, filename: str | None = None) -> IngestResult:
        limit = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise PDFError(f"Dosya {self.settings.max_upload_mb} MB sınırını aşıyor")
        parsed = parse_pdf(data)
        existing = self.store.find_by_sha256(parsed.sha256)
        if existing:
            return IngestResult(existing, created=False)
        chunks = chunk_pages(parsed.pages, self.settings.chunk_size, self.settings.chunk_overlap)
        texts = [c.text for c in chunks]
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            embeddings.extend(self.embedder.embed(texts[start : start + self.batch_size]))
        record = self.store.add_document(
            filename=safe_filename(filename),
            title=parsed.title,
            sha256=parsed.sha256,
            page_count=parsed.page_count,
            chunks=chunks,
            embeddings=embeddings,
        )
        return IngestResult(record, created=True)
