"""Ayarlardan gömme, dil modeli ve depo nesnelerini kurar.

Yeni bir sağlayıcı eklemek için ilgili sözlüğe bir kurucu fonksiyon eklemek yeterlidir.
"""

from __future__ import annotations

from typing import Callable

from .config import Settings
from .embeddings import Embedder, HashingEmbedder
from .embeddings.ollama import OllamaEmbedder
from .embeddings.openai import OpenAIEmbedder
from .llm import LLM, ExtractiveLLM
from .llm.anthropic import AnthropicChat
from .llm.ollama import OllamaChat
from .llm.openai import OpenAIChat
from .store import MemoryStore, VectorStore

EMBEDDING_DEFAULTS: dict[str, tuple[str | None, int]] = {
    "fake": (None, 384),
    "openai": ("text-embedding-3-small", 1536),
    "ollama": ("nomic-embed-text", 768),
}

LLM_DEFAULT_MODELS: dict[str, str | None] = {
    "fake": "extractive",
    "openai": "gpt-4o-mini",
    "anthropic": None,  # Claude model kimliği LLM_MODEL ile verilmeli
    "ollama": "llama3.1",
}


def embedding_dim(settings: Settings) -> int:
    if settings.embedding_dim:
        return settings.embedding_dim
    _require(settings.embedding_provider, EMBEDDING_DEFAULTS, "EMBEDDING_PROVIDER")
    return EMBEDDING_DEFAULTS[settings.embedding_provider][1]


def _require(name: str, options: dict, setting: str) -> None:
    if name not in options:
        raise ValueError(f"Bilinmeyen {setting}: {name!r}. Seçenekler: {', '.join(sorted(options))}")


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    _require(provider, EMBEDDING_DEFAULTS, "EMBEDDING_PROVIDER")
    model = settings.embedding_model or EMBEDDING_DEFAULTS[provider][0]
    dim = embedding_dim(settings)
    builders: dict[str, Callable[[], Embedder]] = {
        "fake": lambda: HashingEmbedder(dim),
        "openai": lambda: OpenAIEmbedder(
            settings.openai_api_key, model, dim, settings.openai_base_url, settings.request_timeout
        ),
        "ollama": lambda: OllamaEmbedder(model, dim, settings.ollama_base_url, settings.request_timeout),
    }
    return builders[provider]()


def build_llm(settings: Settings) -> LLM:
    provider = settings.llm_provider
    _require(provider, LLM_DEFAULT_MODELS, "LLM_PROVIDER")
    model = settings.llm_model or LLM_DEFAULT_MODELS[provider]
    builders: dict[str, Callable[[], LLM]] = {
        "fake": ExtractiveLLM,
        "openai": lambda: OpenAIChat(settings.openai_api_key, model, settings.openai_base_url, settings.request_timeout),
        "anthropic": lambda: AnthropicChat(
            settings.anthropic_api_key, model, settings.anthropic_base_url, settings.request_timeout
        ),
        "ollama": lambda: OllamaChat(model, settings.ollama_base_url, settings.request_timeout),
    }
    return builders[provider]()


def build_store(settings: Settings, embedder: Embedder) -> VectorStore:
    if not settings.database_url:
        return MemoryStore(embedder.dim)
    from .store.postgres import PostgresStore  # sürücü yalnızca gerektiğinde yüklenir

    return PostgresStore(settings.database_url, embedder.dim, f"{embedder.name}:{getattr(embedder, 'model', '-')}")
