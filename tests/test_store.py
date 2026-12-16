"""Depo sözleşmesi testleri. Hem bellek içi depoda hem de (RAG_TEST_DATABASE_URL varsa)
gerçek PostgreSQL + pgvector üzerinde çalışır."""

import pytest

from belge_asistani.chunking import Chunk
from belge_asistani.store import StoreError

TEXTS = [
    "Aylık kira bedeli 25.000 TL olarak belirlenmiştir.",
    "Depozito iki aylık kira bedeli tutarındadır.",
    "Evcil hayvan beslemek yazılı izne bağlıdır.",
]


def add(store, embedder, name="a.pdf", sha="a" * 64, texts=TEXTS):
    chunks = [Chunk(i, i + 1, t) for i, t in enumerate(texts)]
    return store.add_document(
        filename=name, title="Başlık", sha256=sha, page_count=len(texts), chunks=chunks,
        embeddings=embedder.embed(texts),
    )


def test_add_and_get(store, embedder):
    record = add(store, embedder)
    assert record.chunk_count == 3 and record.page_count == 3
    assert store.get_document(record.id) == record
    assert store.find_by_sha256("a" * 64).id == record.id
    assert store.find_by_sha256("b" * 64) is None
    assert store.get_document(record.id + 100) is None


def test_search_orders_by_similarity(store, embedder):
    add(store, embedder)
    hits = store.search(embedder.embed_one("depozito tutarı"), k=2)
    assert len(hits) == 2
    assert hits[0].text == TEXTS[1]
    assert hits[0].page == 2 and hits[0].filename == "a.pdf"
    assert hits[0].score > hits[1].score
    assert -1.0 <= hits[1].score <= 1.0


def test_search_filters_by_document(store, embedder):
    first = add(store, embedder)
    second = add(store, embedder, "b.pdf", "b" * 64, ["Depozito hakkında başka bir belge."])
    hits = store.search(embedder.embed_one("depozito"), k=5, document_ids=[second.id])
    assert {h.document_id for h in hits} == {second.id}
    assert len(store.search(embedder.embed_one("depozito"), k=10)) == 4
    assert store.list_documents()[0].id == second.id  # en yeni önce
    assert first.id != second.id


def test_delete_removes_chunks(store, embedder):
    record = add(store, embedder)
    assert store.delete_document(record.id) is True
    assert store.delete_document(record.id) is False
    assert store.search(embedder.embed_one("kira"), k=5) == []
    assert store.list_documents() == []


def test_rejects_wrong_dimension(store, embedder):
    with pytest.raises(StoreError, match="boyutu"):
        store.add_document(
            filename="x.pdf", title=None, sha256="c" * 64, page_count=1,
            chunks=[Chunk(0, 1, "metin")], embeddings=[[0.1, 0.2]],
        )


def test_rejects_mismatched_lengths(store, embedder):
    with pytest.raises(StoreError, match="eşleşmiyor"):
        store.add_document(
            filename="x.pdf", title=None, sha256="c" * 64, page_count=1,
            chunks=[Chunk(0, 1, "metin")], embeddings=[],
        )


def test_postgres_remembers_dimension(postgres_url):
    from conftest import DIM, _postgres_store
    from belge_asistani.store.postgres import PostgresStore

    _postgres_store(DIM).close()
    with pytest.raises(StoreError, match=f"{DIM} boyutlu"):
        PostgresStore(postgres_url, DIM + 1)


def test_normalize_url():
    from belge_asistani.store.postgres import normalize_url

    assert normalize_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_url("postgres://h/db") == "postgresql+psycopg://h/db"
    assert normalize_url("postgresql+psycopg://h/db") == "postgresql+psycopg://h/db"
