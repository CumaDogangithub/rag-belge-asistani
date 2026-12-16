"""OpenAI uyumlu ``/chat/completions`` uç noktası."""

from __future__ import annotations

import httpx

from .base import LLMError


class OpenAIChat:
    name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        temperature: float = 0.0,
        client: httpx.Client | None = None,
    ):
        if not api_key:
            raise LLMError("OPENAI_API_KEY tanımlı değil")
        self.model, self.temperature = model, temperature
        self._client = client or httpx.Client(timeout=timeout)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def generate(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        try:
            response = self._client.post(self._url, json=payload, headers=self._headers)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Model isteği başarısız: HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"Model isteği başarısız: {exc}") from exc
        if not content:
            raise LLMError("Model boş cevap döndürdü")
        return content.strip()
