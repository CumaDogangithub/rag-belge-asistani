"""OpenAI uyumlu ``/embeddings`` uç noktası (OpenAI, Azure uyumlu ağ geçitleri, vLLM vb.)."""

from __future__ import annotations

from typing import Sequence

import httpx

from .base import EmbeddingError, batched, check_dims


class OpenAIEmbedder:
    name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        batch_size: int = 64,
        client: httpx.Client | None = None,
    ):
        if not api_key:
            raise EmbeddingError("OPENAI_API_KEY tanımlı değil")
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self._client = client or httpx.Client(timeout=timeout)
        self._url = base_url.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(list(texts), self.batch_size):
            payload = {"model": self.model, "input": list(batch)}
            if self.model.startswith("text-embedding-3"):
                payload["dimensions"] = self.dim
            try:
                response = self._client.post(self._url, json=payload, headers=self._headers)
                response.raise_for_status()
                data = sorted(response.json()["data"], key=lambda item: item["index"])
            except httpx.HTTPStatusError as exc:
                raise EmbeddingError(f"Gömme isteği başarısız: HTTP {exc.response.status_code}") from exc
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                raise EmbeddingError(f"Gömme isteği başarısız: {exc}") from exc
            vectors.extend(item["embedding"] for item in data)
        return check_dims(vectors, self.dim, len(texts))
