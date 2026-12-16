"""Anthropic Claude, resmi ``anthropic`` Python SDK'sı üzerinden.

İsteğe bağlı bağımlılıktır: ``pip install -e ".[anthropic]"``.
"""

from __future__ import annotations

from typing import Any

from .base import LLMError


class AnthropicChat:
    name = "anthropic"

    def __init__(
        self,
        api_key: str | None,
        model: str | None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_tokens: int = 4096,
        client: Any | None = None,
    ):
        if not model:
            raise LLMError("LLM_MODEL tanımlı değil: kullanılacak Claude modelinin kimliğini verin")
        self.model, self.max_tokens = model, max_tokens
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - kurulum hatası
                raise LLMError('anthropic paketi kurulu değil: pip install -e ".[anthropic]"') from exc
            kwargs: dict[str, Any] = {"timeout": timeout}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            client = anthropic.Anthropic(**kwargs)
        self._client = client

    def generate(self, system: str, prompt: str) -> str:
        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:  # SDK'nın hata sınıfları anthropic paketine bağlı
            raise LLMError(f"Claude isteği başarısız: {exc.__class__.__name__}: {exc}") from exc
        if getattr(message, "stop_reason", None) == "refusal":
            raise LLMError("Model bu isteği yanıtlamayı reddetti")
        text = "".join(block.text for block in message.content if getattr(block, "type", None) == "text")
        if not text.strip():
            raise LLMError("Model boş cevap döndürdü")
        return text.strip()
