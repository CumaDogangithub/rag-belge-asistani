"""PostgreSQL + pgvector deposu.

Tablolar ilk bağlantıda oluşturulur. Vektör boyutu tablo tanımına girdiği için
``store_meta`` tablosunda saklanır; farklı boyutta bir gömme modeliyle aynı
veritabanına bağlanmaya çalışmak açık bir hatayla durdurulur.
"""

from __future__ import annotations

from typing import Sequence

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from ..chunking import Chunk
from .base import DocumentRecord, SearchHit, StoreError, check_lengths


def normalize_url(url: str) -> str:
    """``postgresql://`` adreslerini psycopg 3 sürücüsüne yönlendirir."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def build_tables(metadata: MetaData, dim: int) -> tuple[Table, Table, Table]:
    meta = Table(
        "store_meta",
        metadata,
        Column("key", String(64), primary_key=True),
        Column("value", String(255), nullable=False),
    )
    documents = Table(
        "documents",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("filename", String(255), nullable=False),
        Column("title", String(500)),
        Column("sha256", String(64), nullable=False, unique=True),
        Column("page_count", Integer, nullable=False),
        Column("chunk_count", Integer, nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    )
    chunks = Table(
        "chunks",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("document_id", Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True),
        Column("ordinal", Integer, nullable=False),
        Column("page", Integer, nullable=False),
        Column("content", Text, nullable=False),
        Column("embedding", Vector(dim), nullable=False),
    )
    Index(
        "chunks_embedding_hnsw",
        chunks.c.embedding,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    return meta, documents, chunks


class PostgresStore:
    kind = "postgres"

    def __init__(self, url: str, dim: int, embedder_name: str = "", engine: Engine | None = None):
        self.dim = dim
        self.engine = engine or create_engine(normalize_url(url), pool_pre_ping=True)
        self.metadata = MetaData()
        self.meta, self.documents, self.chunks = build_tables(self.metadata, dim)
        self._init_schema(embedder_name)

    def _init_schema(self, embedder_name: str) -> None:
        try:
            with self.engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                self.metadata.create_all(conn)
                rows = dict(conn.execute(select(self.meta.c.key, self.meta.c.value)).all())
                if "embedding_dim" not in rows:
                    conn.execute(
                        insert(self.meta),
                        [
                            {"key": "embedding_dim", "value": str(self.dim)},
                            {"key": "embedder", "value": embedder_name or "-"},
                        ],
                    )
                elif int(rows["embedding_dim"]) != self.dim:
                    raise StoreError(
                        f"Veritabanı {rows['embedding_dim']} boyutlu gömmelerle ({rows.get('embedder', '-')}) "
                        f"oluşturulmuş, şu anki ayar {self.dim}. Aynı gömme modelini kullanın ya da yeni bir veritabanı açın."
                    )
        except OperationalError as exc:
            raise StoreError(f"Veritabanına bağlanılamadı: {exc.orig}") from exc

    @staticmethod
    def _record(row) -> DocumentRecord:
        return DocumentRecord(
            id=row.id,
            filename=row.filename,
            title=row.title,
            sha256=row.sha256,
            page_count=row.page_count,
            chunk_count=row.chunk_count,
            created_at=row.created_at,
        )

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
        with self.engine.begin() as conn:
            row = conn.execute(
                insert(self.documents)
                .values(
                    filename=filename,
                    title=title,
                    sha256=sha256,
                    page_count=page_count,
                    chunk_count=len(chunks),
                )
                .returning(*self.documents.c)
            ).one()
            conn.execute(
                insert(self.chunks),
                [
                    {
                        "document_id": row.id,
                        "ordinal": chunk.ordinal,
                        "page": chunk.page,
                        "content": chunk.text,
                        "embedding": list(vector),
                    }
                    for chunk, vector in zip(chunks, embeddings)
                ],
            )
        return self._record(row)

    def find_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(self.documents).where(self.documents.c.sha256 == sha256)).first()
        return self._record(row) if row else None

    def get_document(self, document_id: int) -> DocumentRecord | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(self.documents).where(self.documents.c.id == document_id)).first()
        return self._record(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(self.documents).order_by(self.documents.c.id.desc())).all()
        return [self._record(r) for r in rows]

    def delete_document(self, document_id: int) -> bool:
        with self.engine.begin() as conn:
            result = conn.execute(delete(self.documents).where(self.documents.c.id == document_id))
        return result.rowcount > 0

    def search(
        self, embedding: Sequence[float], k: int, document_ids: Sequence[int] | None = None
    ) -> list[SearchHit]:
        distance = self.chunks.c.embedding.cosine_distance(list(embedding)).label("distance")
        query = (
            select(
                self.chunks.c.id,
                self.chunks.c.document_id,
                self.chunks.c.page,
                self.chunks.c.content,
                self.documents.c.filename,
                distance,
            )
            .join(self.documents, self.documents.c.id == self.chunks.c.document_id)
            .order_by(distance, self.chunks.c.id)
            .limit(k)
        )
        if document_ids:
            query = query.where(self.chunks.c.document_id.in_(list(document_ids)))
        with self.engine.connect() as conn:
            rows = conn.execute(query).all()
        return [
            SearchHit(
                chunk_id=r.id,
                document_id=r.document_id,
                filename=r.filename,
                page=r.page,
                text=r.content,
                score=1.0 - float(r.distance),
            )
            for r in rows
        ]

    def close(self) -> None:
        self.engine.dispose()
