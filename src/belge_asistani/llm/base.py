from __future__ import annotations

from typing import Protocol


class LLMError(RuntimeError):
    """Dil modeli sağlayıcısına ulaşılamadığında ya da yanıt kullanılamadığında."""


class LLM(Protocol):
    name: str
    model: str

    def generate(self, system: str, prompt: str) -> str:
        """Sistem talimatı ve kullanıcı istemiyle tek bir cevap üretir."""
        ...
