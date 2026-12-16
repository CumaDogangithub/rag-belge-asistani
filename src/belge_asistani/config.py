"""Ortam değişkenlerinden okunan ayarlar."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Depolama: DATABASE_URL boşsa bellek içi depo kullanılır (yalnızca deneme için)
    database_url: str | None = None

    # Sağlayıcılar: fake | openai | ollama (gömme), fake | openai | anthropic | ollama (LLM)
    embedding_provider: str = "fake"
    embedding_model: str | None = None  # boşsa sağlayıcının varsayılanı
    embedding_dim: int | None = None  # boşsa sağlayıcının varsayılanı
    llm_provider: str = "fake"
    llm_model: str | None = None

    openai_api_key: str | None = field(default=None, repr=False)
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = field(default=None, repr=False)
    anthropic_base_url: str | None = None  # boşsa SDK varsayılanı
    ollama_base_url: str = "http://localhost:11434"
    request_timeout: float = 60.0

    # Parçalama ve arama
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 4
    min_score: float = 0.15
    max_upload_mb: int = 20

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP, CHUNK_SIZE değerinden küçük olmalı")
        if (self.embedding_dim is not None and self.embedding_dim <= 0) or self.top_k <= 0:
            raise ValueError("EMBEDDING_DIM ve TOP_K pozitif olmalı")

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        values: dict = {}
        for f in fields(cls):
            raw = _env(f.name.upper())
            if raw is None:
                continue
            if f.type in ("int", int, "int | None"):
                values[f.name] = int(raw)
            elif f.type in ("float", float):
                values[f.name] = float(raw)
            else:
                values[f.name] = raw
        values.update(overrides)
        return cls(**values)

    def with_(self, **changes) -> "Settings":
        return replace(self, **changes)
