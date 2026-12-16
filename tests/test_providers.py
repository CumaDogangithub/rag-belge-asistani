import pytest

from belge_asistani.config import Settings
from belge_asistani.embeddings import HashingEmbedder
from belge_asistani.embeddings.openai import OpenAIEmbedder
from belge_asistani.llm import ExtractiveLLM, LLMError
from belge_asistani.llm.ollama import OllamaChat
from belge_asistani.providers import build_embedder, build_llm, build_store, embedding_dim
from belge_asistani.store import MemoryStore


def test_defaults_work_offline():
    settings = Settings()
    embedder = build_embedder(settings)
    assert isinstance(embedder, HashingEmbedder) and embedder.dim == 384
    assert isinstance(build_llm(settings), ExtractiveLLM)
    assert isinstance(build_store(settings, embedder), MemoryStore)


def test_provider_default_dimensions():
    assert embedding_dim(Settings(embedding_provider="openai")) == 1536
    assert embedding_dim(Settings(embedding_provider="ollama")) == 768
    assert embedding_dim(Settings(embedding_provider="openai", embedding_dim=512)) == 512


def test_openai_embedder_from_settings():
    embedder = build_embedder(Settings(embedding_provider="openai", openai_api_key="sk", embedding_dim=256))
    assert isinstance(embedder, OpenAIEmbedder) and embedder.dim == 256


def test_unknown_provider():
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        build_embedder(Settings(embedding_provider="nope"))
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        build_llm(Settings(llm_provider="nope"))


def test_anthropic_needs_model():
    with pytest.raises(LLMError, match="LLM_MODEL"):
        build_llm(Settings(llm_provider="anthropic", anthropic_api_key="key"))


def test_ollama_default_model():
    llm = build_llm(Settings(llm_provider="ollama"))
    assert isinstance(llm, OllamaChat) and llm.model == "llama3.1"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("TOP_K", "6")
    monkeypatch.setenv("MIN_SCORE", "0.3")
    monkeypatch.setenv("EMBEDDING_DIM", "128")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("DATABASE_URL", "")
    settings = Settings.from_env(chunk_size=500)
    assert settings.top_k == 6 and settings.min_score == 0.3 and settings.embedding_dim == 128
    assert settings.llm_provider == "ollama" and settings.chunk_size == 500
    assert settings.database_url is None


def test_settings_validation():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_api_keys_hidden_from_repr():
    assert "gizli" not in repr(Settings(openai_api_key="gizli", anthropic_api_key="gizli"))
