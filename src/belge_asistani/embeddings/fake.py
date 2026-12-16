"""Ağ gerektirmeyen, deterministik gömme.

Kelime köklerini karma (hash) ile sabit boyutlu bir vektöre dağıtır.
Anlamsal benzerlik yakalamaz ama ortak kelimesi olan metinleri yakın bulur;
testler ve internet bağlantısı olmayan denemeler için yeterlidir.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Türkçe büyük/küçük harf dönüşümü: I -> ı, İ -> i
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})

_STOPWORDS = frozenset(
    "ve veya ile bir bu şu o da de mi mı mu mü için gibi daha en çok ne ki ama "
    "the a an of to in is are and or for on".split()
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.translate(_TR_LOWER).lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _stem(token: str) -> str:
    # Kaba bir kök: Türkçe çekim eklerini kabaca yakalamak için ilk 6 harf
    return token[:6]


class HashingEmbedder:
    name = "fake"

    def __init__(self, dim: int = 384):
        if dim <= 0:
            raise ValueError("dim pozitif olmalı")
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, (1.0 if value >> 63 else -1.0)

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature in (_stem(t) for t in tokenize(text)):
            index, sign = self._bucket(feature)
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]
