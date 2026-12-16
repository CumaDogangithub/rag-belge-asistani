import json
import math

import httpx
import pytest

from belge_asistani.embeddings import EmbeddingError, HashingEmbedder
from belge_asistani.embeddings.fake import tokenize
from belge_asistani.embeddings.ollama import OllamaEmbedder
from belge_asistani.embeddings.openai import OpenAIEmbedder


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_fake_embedder_is_deterministic_and_normalized(embedder):
    a, b = embedder.embed(["kira bedeli", "kira bedeli"])
    assert a == b
    assert len(a) == embedder.dim
    assert math.isclose(sum(v * v for v in a), 1.0)


def test_fake_embedder_prefers_shared_words(embedder):
    query = embedder.embed_one("depozito ne kadar")
    near = embedder.embed_one("Kiracı depozito olarak iki aylık kira öder.")
    far = embedder.embed_one("Mercimek çorbası limonla servis edilir.")
    assert cosine(query, near) > cosine(query, far)


def test_turkish_lowercase_and_stopwords():
    assert tokenize("İSTANBUL ve IĞDIR") == ["istanbul", "ığdır"]


def test_empty_text_gives_zero_vector(embedder):
    assert embedder.embed_one("ve bir") == [0.0] * embedder.dim


def _openai_transport(captured, dim=4):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append((request, body))
        data = [{"index": i, "embedding": [float(i)] * dim} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    return httpx.MockTransport(handler)


def test_openai_embedder_batches_and_orders():
    captured = []
    client = httpx.Client(transport=_openai_transport(captured))
    embedder = OpenAIEmbedder("sk-test", dim=4, batch_size=2, client=client)
    vectors = embedder.embed(["a", "b", "c"])
    assert vectors == [[0.0] * 4, [1.0] * 4, [0.0] * 4]
    assert len(captured) == 2
    request, body = captured[0]
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert body["dimensions"] == 4 and body["model"] == "text-embedding-3-small"


def test_openai_embedder_dimension_mismatch():
    client = httpx.Client(transport=_openai_transport([], dim=3))
    with pytest.raises(EmbeddingError, match="EMBEDDING_DIM"):
        OpenAIEmbedder("sk-test", dim=4, client=client).embed(["a"])


def test_openai_embedder_http_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})))
    with pytest.raises(EmbeddingError, match="401"):
        OpenAIEmbedder("sk-test", dim=4, client=client).embed(["a"])


def test_openai_embedder_requires_key():
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        OpenAIEmbedder(None)


def test_ollama_embedder():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/embed" and body["model"] == "nomic-embed-text"
        return httpx.Response(200, json={"embeddings": [[0.5, 0.5]] * len(body["input"])})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert OllamaEmbedder(dim=2, client=client).embed(["x", "y"]) == [[0.5, 0.5], [0.5, 0.5]]


def test_ollama_unreachable():
    def handler(request):
        raise httpx.ConnectError("bağlantı reddedildi")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(EmbeddingError, match="Ollama"):
        OllamaEmbedder(dim=2, client=client).embed(["x"])
