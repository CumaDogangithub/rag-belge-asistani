"""Sayfa metnini örtüşen parçalara böler.

Parçalar önce paragraf, sonra cümle sınırından bölünür; çok uzun cümleler kelime
sınırından kesilir. Her parça hangi sayfadan geldiğini bilir; böylece cevaplarda
kaynak sayfa gösterilebilir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .pdf import PageText

_SENTENCE_END = re.compile(r"(?<=[.!?…:;])\s+")


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    page: int
    text: str


def _units(text: str, size: int) -> list[str]:
    """Metni ``size`` karakteri aşmayan cümle/kelime birimlerine ayırır."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            if len(sentence) <= size:
                units.append(sentence)
                continue
            words, current = sentence.split(" "), ""
            for word in words:
                while len(word) > size:  # boşluksuz çok uzun dizgiler
                    if current:
                        units.append(current)
                        current = ""
                    units.append(word[:size])
                    word = word[size:]
                candidate = f"{current} {word}".strip()
                if len(candidate) > size:
                    units.append(current)
                    current = word
                else:
                    current = candidate
            if current:
                units.append(current)
    return units


def _tail(units: list[str], overlap: int) -> list[str]:
    """Bir sonraki parçaya taşınacak son birimler (toplam ``overlap`` karakteri geçmez)."""
    kept: list[str] = []
    total = 0
    for unit in reversed(units):
        if total + len(unit) + 1 > overlap:
            break
        kept.insert(0, unit)
        total += len(unit) + 1
    return kept


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap, size değerinden küçük olmalı")
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in _units(text, size):
        added = len(unit) + (1 if current else 0)
        if current and length + added > size:
            chunks.append(" ".join(current))
            current = _tail(current, overlap)
            length = len(" ".join(current))
            added = len(unit) + (1 if current else 0)
            if length + added > size:  # örtüşme yeni birime yer bırakmıyorsa at
                current, length, added = [], 0, len(unit)
        current.append(unit)
        length += added
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages: Iterable[PageText], size: int = 900, overlap: int = 150) -> list[Chunk]:
    result: list[Chunk] = []
    for page in pages:
        for text in split_text(page.text, size, overlap):
            result.append(Chunk(ordinal=len(result), page=page.number, text=text))
    return result
