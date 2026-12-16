from belge_asistani.llm import LLMError
from belge_asistani.main import create_app
from belge_asistani.store import MemoryStore
from conftest import DIM
from fastapi.testclient import TestClient


def upload(client, data, name="kira.pdf"):
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["store"] == "memory" and body["embedder"] == "fake"
    assert body["embedding_dim"] == DIM and body["llm"] == "fake:extractive"
    assert body["documents"] == 0


def test_upload_and_duplicate(client, contract_pdf):
    first = upload(client, contract_pdf)
    assert first.status_code == 201
    body = first.json()
    assert body["created"] is True
    assert body["document"]["filename"] == "kira.pdf"
    assert body["document"]["page_count"] == 3
    again = upload(client, contract_pdf, "baska-ad.pdf")
    assert again.status_code == 200 and again.json()["created"] is False
    assert again.json()["document"]["id"] == body["document"]["id"]


def test_upload_rejects_non_pdf(client):
    response = upload(client, b"merhaba", "not.txt")
    assert response.status_code == 422
    assert "PDF değil" in response.json()["detail"]


def test_upload_too_large(client):
    response = upload(client, b"%PDF" + b"0" * (1024 * 1024 + 10))
    assert response.status_code == 413


def test_list_get_delete(client, contract_pdf):
    doc_id = upload(client, contract_pdf).json()["document"]["id"]
    assert [d["id"] for d in client.get("/documents").json()] == [doc_id]
    assert client.get(f"/documents/{doc_id}").json()["title"] == "Konut Kira Sözleşmesi"
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_search(client, contract_pdf):
    upload(client, contract_pdf)
    hits = client.post("/search", json={"query": "evcil hayvan", "top_k": 2}).json()
    assert len(hits) == 2
    assert hits[0]["number"] == 1 and hits[0]["page"] == 3
    assert "Evcil hayvan" in hits[0]["text"]


def test_ask(client, contract_pdf, recipe_pdf):
    upload(client, contract_pdf)
    upload(client, recipe_pdf, "tarif.pdf")
    body = client.post("/ask", json={"question": "Sözleşmeyi feshetmek için kaç ay önceden bildirim gerekir?"}).json()
    assert body["answered"] is True
    assert "üç ay önceden" in body["answer"]
    cited = body["sources"][body["cited"][0] - 1]
    assert cited["filename"] == "kira.pdf" and cited["page"] == 3
    assert body["model"] == "fake:extractive"


def test_ask_without_documents(client):
    body = client.post("/ask", json={"question": "Kira ne kadar?"}).json()
    assert body["answered"] is False and body["sources"] == []


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x", "top_k": 50}).status_code == 422


def test_provider_error_is_502(settings, embedder, contract_pdf):
    class BrokenLLM:
        name, model = "broken", "x"

        def generate(self, system, prompt):
            raise LLMError("Model isteği başarısız: HTTP 500")

    app = create_app(settings, embedder=embedder, llm=BrokenLLM(), store=MemoryStore(DIM))
    with TestClient(app) as client:
        upload(client, contract_pdf)
        response = client.post("/ask", json={"question": "Kira bedeli ne kadar?"})
    assert response.status_code == 502
    assert "HTTP 500" in response.json()["detail"]


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Belge Asistanı" in response.text
    assert client.get("/static/app.js").status_code == 200
