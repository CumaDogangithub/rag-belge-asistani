import os

import pytest
from fastapi.testclient import TestClient

from belge_asistani.config import Settings
from belge_asistani.embeddings import HashingEmbedder
from belge_asistani.llm import ExtractiveLLM
from belge_asistani.main import create_app
from belge_asistani.store import MemoryStore
from pdfgen import make_pdf

DIM = 256

CONTRACT_PAGES = [
    [
        "KONUT KİRA SÖZLEŞMESİ",
        "Kiraya veren Ayşe Yılmaz, kiracı Mehmet Demir.",
        "Kiralanan taşınmaz Kadıköy ilçesinde, Moda Caddesi 12 numaradadır.",
        "Sözleşme süresi bir yıldır ve 1 Ocak 2026 tarihinde başlar.",
    ],
    [
        "Aylık kira bedeli 25.000 TL olup her ayın beşinci gününe kadar ödenir.",
        "Kiracı, depozito olarak iki aylık kira bedeli tutarında 50.000 TL öder.",
        "Depozito, taşınmaz hasarsız teslim edildiğinde otuz gün içinde iade edilir.",
    ],
    [
        "Kiracı, sözleşmeyi feshetmek isterse en az üç ay önceden yazılı bildirim yapar.",
        "Evcil hayvan beslenmesi kiraya verenin yazılı iznine bağlıdır.",
        "Aidat ve ortak giderler kiracıya aittir.",
    ],
]

RECIPE_PAGES = [
    [
        "Mercimek çorbası tarifi.",
        "Kırmızı mercimek yıkanır, soğan ve havuç ile birlikte haşlanır.",
        "Pişen çorba blenderdan geçirilir ve limonla servis edilir.",
    ]
]


@pytest.fixture
def settings() -> Settings:
    return Settings(embedding_dim=DIM, chunk_size=220, chunk_overlap=60, top_k=3, min_score=0.1, max_upload_mb=1)


@pytest.fixture
def contract_pdf() -> bytes:
    return make_pdf(CONTRACT_PAGES, title="Konut Kira Sözleşmesi")


@pytest.fixture
def recipe_pdf() -> bytes:
    return make_pdf(RECIPE_PAGES)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(DIM)


@pytest.fixture
def llm() -> ExtractiveLLM:
    return ExtractiveLLM()


def _postgres_store(dim: int):
    url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("RAG_TEST_DATABASE_URL tanımlı değil")
    from sqlalchemy import create_engine, text

    from belge_asistani.store.postgres import PostgresStore, normalize_url

    engine = create_engine(normalize_url(url))
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS chunks, documents, store_meta CASCADE"))
    return PostgresStore(url, dim, "fake", engine=engine)


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    if request.param == "memory":
        yield MemoryStore(DIM)
        return
    pg = _postgres_store(DIM)
    yield pg
    pg.close()


@pytest.fixture
def postgres_url():
    url = os.environ.get("RAG_TEST_DATABASE_URL")
    if not url:
        pytest.skip("RAG_TEST_DATABASE_URL tanımlı değil")
    return url


@pytest.fixture
def client(settings, embedder, llm):
    app = create_app(settings, embedder=embedder, llm=llm, store=MemoryStore(DIM))
    with TestClient(app) as c:
        yield c
