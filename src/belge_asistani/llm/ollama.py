"""Yerel Ollama sunucusu, ``/api/chat`` uç noktası."""

from __future__ import annotations

import httpx

from .base import LLMError


class OllamaChat:
    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ):
        self.model = model
        self._client = client or httpx.Client(timeout=timeout)
        self._url = base_url.rstrip("/") + "/api/chat"

    def generate(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        try:
            response = self._client.post(self._url, json=payload)
            response.raise_for_status()
            content = response.json()["message"]["content"]
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama isteği başarısız: HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama'ya ulaşılamadı: {exc}") from exc
        if not content:
            raise LLMError("Model boş cevap döndürdü")
        return content.strip()
