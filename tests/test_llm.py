import json
from types import SimpleNamespace

import httpx
import pytest

from belge_asistani.llm import ExtractiveLLM, LLMError
from belge_asistani.llm.anthropic import AnthropicChat
from belge_asistani.llm.ollama import OllamaChat
from belge_asistani.llm.openai import OpenAIChat

PROMPT = """Kaynaklar:

[1] a.pdf, sayfa 1
Kira bedeli 25.000 TL'dir. Ödeme her ayın beşinde yapılır.

[2] a.pdf, sayfa 2
Depozito iki aylık kira bedelidir.

Soru: Depozito ne kadar?"""


def test_extractive_llm_cites_best_source():
    llm = ExtractiveLLM(max_sentences=1)
    assert llm.generate("sistem", PROMPT) == "Depozito iki aylık kira bedelidir. [2]"
    assert llm.calls == [("sistem", PROMPT)]


def test_extractive_llm_without_overlap():
    prompt = PROMPT.replace("Depozito ne kadar?", "Hava nasıl?")
    assert "bulamadım" in ExtractiveLLM().generate("s", prompt)


def test_openai_chat():
    def handler(request):
        body = json.loads(request.content)
        assert body["messages"][0] == {"role": "system", "content": "sistem"}
        assert body["model"] == "gpt-test"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Cevap [1] "}}]})

    llm = OpenAIChat("sk", "gpt-test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.generate("sistem", "soru") == "Cevap [1]"


def test_openai_chat_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(LLMError, match="500"):
        OpenAIChat("sk", "gpt-test", client=client).generate("s", "p")


def test_ollama_chat():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Tamam"}})

    llm = OllamaChat("llama3.1", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.generate("s", "p") == "Tamam"


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.kwargs = response, error, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _anthropic(response=None, error=None):
    messages = FakeMessages(response, error)
    return AnthropicChat(None, "model-test", client=SimpleNamespace(messages=messages)), messages


def test_anthropic_chat_joins_text_blocks():
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Cevap [1]")],
    )
    llm, messages = _anthropic(response)
    assert llm.generate("sistem", "soru") == "Cevap [1]"
    assert messages.kwargs["system"] == "sistem"
    assert messages.kwargs["messages"] == [{"role": "user", "content": "soru"}]
    assert messages.kwargs["model"] == "model-test"


def test_anthropic_chat_refusal():
    llm, _ = _anthropic(SimpleNamespace(stop_reason="refusal", content=[]))
    with pytest.raises(LLMError, match="reddetti"):
        llm.generate("s", "p")


def test_anthropic_chat_wraps_sdk_errors():
    llm, _ = _anthropic(error=RuntimeError("bağlantı yok"))
    with pytest.raises(LLMError, match="bağlantı yok"):
        llm.generate("s", "p")


def test_anthropic_requires_model():
    with pytest.raises(LLMError, match="LLM_MODEL"):
        AnthropicChat("key", None)
