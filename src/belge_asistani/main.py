"""FastAPI uygulaması.

Çalıştırmak için: ``uvicorn belge_asistani.main:create_app --factory``
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings
from .embeddings import Embedder, EmbeddingError
from .ingest import Ingestor
from .llm import LLM, LLMError
from .pdf import PDFError
from .providers import build_embedder, build_llm, build_store
from .qa import QAService, Retriever
from .schemas import AnswerOut, AskIn, DocumentOut, HitOut, SearchIn, UploadOut
from .store import StoreError, VectorStore

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class Services:
    settings: Settings
    store: VectorStore
    embedder: Embedder
    llm: LLM
    ingestor: Ingestor
    retriever: Retriever
    qa: QAService


def build_services(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    store: VectorStore | None = None,
) -> Services:
    embedder = embedder or build_embedder(settings)
    llm = llm or build_llm(settings)
    store = store or build_store(settings, embedder)
    retriever = Retriever(store, embedder)
    return Services(
        settings=settings,
        store=store,
        embedder=embedder,
        llm=llm,
        ingestor=Ingestor(store, embedder, settings),
        retriever=retriever,
        qa=QAService(retriever, llm, settings.top_k, settings.min_score),
    )


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    store: VectorStore | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    services = build_services(settings, embedder=embedder, llm=llm, store=store)

    app = FastAPI(title="RAG Belge Asistanı", version=__version__)
    app.state.services = services

    @app.exception_handler(PDFError)
    def _pdf_error(_: Request, exc: PDFError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(LLMError)
    def _provider_error(_: Request, exc: Exception):
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(StoreError)
    def _store_error(_: Request, exc: StoreError):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "store": services.store.kind,
            "embedder": services.embedder.name,
            "embedding_dim": services.embedder.dim,
            "llm": f"{services.llm.name}:{services.llm.model}",
            "documents": len(services.store.list_documents()),
        }

    @app.post("/documents", response_model=UploadOut, status_code=status.HTTP_201_CREATED)
    def upload(response: Response, file: UploadFile = File(...)) -> UploadOut:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"Dosya {settings.max_upload_mb} MB sınırını aşıyor")
        result = services.ingestor.ingest(data, file.filename)
        if not result.created:
            response.status_code = status.HTTP_200_OK
        return UploadOut(document=DocumentOut.of(result.document), created=result.created)

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents() -> list[DocumentOut]:
        return [DocumentOut.of(d) for d in services.store.list_documents()]

    @app.get("/documents/{document_id}", response_model=DocumentOut)
    def get_document(document_id: int) -> DocumentOut:
        record = services.store.get_document(document_id)
        if record is None:
            raise HTTPException(404, "Belge bulunamadı")
        return DocumentOut.of(record)

    @app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(document_id: int) -> Response:
        if not services.store.delete_document(document_id):
            raise HTTPException(404, "Belge bulunamadı")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post("/search", response_model=list[HitOut])
    def search(body: SearchIn) -> list[HitOut]:
        hits = services.retriever.search(body.query, body.top_k or settings.top_k, 0.0, body.document_ids)
        return HitOut.many(hits)

    @app.post("/ask", response_model=AnswerOut)
    def ask(body: AskIn) -> AnswerOut:
        return AnswerOut.of(services.qa.ask(body.question, body.top_k, body.document_ids))

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app
