"""Yerel Ollama sunucusunun ``/api/embed`` uç noktası (ör. nomic-embed-text, bge-m3)."""

from __future__ import annotations

from typing import Sequence

import httpx

from .base import EmbeddingError, batched, check_dims


class OllamaEmbedder:
    name = "ollama"

    def __init__(
        self,
        model: str = "nomic-embed-text",
        dim: int = 768,
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
        batch_size: int = 32,
        client: httpx.Client | None = None,
    ):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self._client = client or httpx.Client(timeout=timeout)
        self._url = base_url.rstrip("/") + "/api/embed"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(list(texts), self.batch_size):
            try:
                response = self._client.post(self._url, json={"model": self.model, "input": list(batch)})
                response.raise_for_status()
                vectors.extend(response.json()["embeddings"])
            except httpx.HTTPStatusError as exc:
                raise EmbeddingError(f"Ollama gömme isteği başarısız: HTTP {exc.response.status_code}") from exc
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                raise EmbeddingError(f"Ollama'ya ulaşılamadı: {exc}") from exc
        return check_dims(vectors, self.dim, len(texts))
