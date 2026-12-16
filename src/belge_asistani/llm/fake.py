"""Ağ gerektirmeyen, deterministik "model".

İstemde numaralanmış kaynaklardan soruyla en çok kelime paylaşan cümleleri seçer ve
kaynak numarasıyla birlikte döndürür. Gerçek bir dil modeli değildir; testler ve
API anahtarı olmadan uçtan uca deneme yapmak içindir.
"""

from __future__ import annotations

import re

from ..embeddings.fake import tokenize

_SOURCE = re.compile(r"^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\]|\Z)", re.S | re.M)
_QUESTION = re.compile(r"Soru:\s*(.+?)\s*$", re.S)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveLLM:
    name = "fake"
    model = "extractive"

    def __init__(self, max_sentences: int = 2):
        self.max_sentences = max_sentences
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        sources, _, question_part = prompt.rpartition("\n\nSoru:")
        match = _QUESTION.search("Soru:" + question_part)
        question = set(tokenize(match.group(1))) if match else set()
        scored: list[tuple[int, int, int, str]] = []
        for number, body in _SOURCE.findall(sources):
            for position, sentence in enumerate(_SENTENCE.split(" ".join(body.split()))):
                overlap = len(question & set(tokenize(sentence)))
                if overlap:
                    scored.append((-overlap, int(number), position, sentence))
        if not scored:
            return "Belgelerde bu soruya yanıt bulamadım."
        best = sorted(scored)[: self.max_sentences]
        return " ".join(f"{sentence} [{number}]" for _, number, _, sentence in best)
