import pytest

from belge_asistani.ingest import Ingestor, safe_filename
from belge_asistani.pdf import PDFError
from belge_asistani.prompts import NO_ANSWER
from belge_asistani.qa import QAService, Retriever, cited_numbers
from belge_asistani.store import MemoryStore
from conftest import DIM


@pytest.fixture
def pipeline(settings, embedder, llm):
    store = MemoryStore(DIM)
    retriever = Retriever(store, embedder)
    return Ingestor(store, embedder, settings), QAService(retriever, llm, settings.top_k, settings.min_score), store


def test_ingest_creates_chunks(pipeline, contract_pdf):
    ingestor, _, store = pipeline
    result = ingestor.ingest(contract_pdf, "kira.pdf")
    assert result.created
    doc = result.document
    assert doc.filename == "kira.pdf" and doc.title == "Konut Kira Sözleşmesi"
    assert doc.page_count == 3 and doc.chunk_count >= 3


def test_ingest_is_idempotent(pipeline, contract_pdf):
    ingestor, _, store = pipeline
    first = ingestor.ingest(contract_pdf, "kira.pdf")
    second = ingestor.ingest(contract_pdf, "kopya.pdf")
    assert not second.created and second.document.id == first.document.id
    assert len(store.list_documents()) == 1


def test_ingest_size_limit(pipeline):
    ingestor, _, _ = pipeline
    with pytest.raises(PDFError, match="MB"):
        ingestor.ingest(b"%PDF" + b"0" * (1024 * 1024 + 1))


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Belgeler\\kira.pdf") == "kira.pdf"
    assert safe_filename(None) == "belge.pdf"


def test_ask_answers_with_citation(pipeline, contract_pdf, recipe_pdf):
    ingestor, qa, _ = pipeline
    ingestor.ingest(contract_pdf, "kira.pdf")
    ingestor.ingest(recipe_pdf, "tarif.pdf")
    answer = qa.ask("Depozito ne zaman iade ediliyor?")
    assert answer.answered
    assert "otuz gün" in answer.answer
    assert answer.cited and answer.sources[answer.cited[0] - 1].filename == "kira.pdf"
    assert answer.sources[answer.cited[0] - 1].page == 2
    assert answer.model == "fake:extractive"


def test_ask_without_relevant_sources_skips_model(pipeline, contract_pdf, llm):
    ingestor, qa, _ = pipeline
    ingestor.ingest(contract_pdf)
    answer = qa.ask("Kuantum bilgisayarlar nasıl çalışır?")
    assert answer.answer == NO_ANSWER
    assert not answer.answered and answer.sources == []
    assert llm.calls == []


def test_ask_can_be_limited_to_documents(pipeline, contract_pdf, recipe_pdf):
    ingestor, qa, _ = pipeline
    ingestor.ingest(contract_pdf)
    recipe = ingestor.ingest(recipe_pdf).document
    answer = qa.ask("kira bedeli ne kadar", document_ids=[recipe.id])
    assert all(s.document_id == recipe.id for s in answer.sources)


def test_prompt_contains_numbered_sources(pipeline, contract_pdf, llm):
    ingestor, qa, _ = pipeline
    ingestor.ingest(contract_pdf, "kira.pdf")
    qa.ask("Kira bedeli ne kadar?")
    system, prompt = llm.calls[0]
    assert "kaynak" in system.lower()
    assert prompt.startswith("Kaynaklar:\n\n[1] kira.pdf, sayfa")
    assert prompt.rstrip().endswith("Soru: Kira bedeli ne kadar?")


def test_cited_numbers():
    assert cited_numbers("A [2] B [1][2] C [9]", 3) == [2, 1]
