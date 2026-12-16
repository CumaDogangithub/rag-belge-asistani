"""PDF'ten sayfa sayfa metin çıkarma."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFError(ValueError):
    """Dosya okunamadığında ya da metin içermediğinde."""


@dataclass(frozen=True)
class PageText:
    number: int  # 1'den başlar
    text: str


@dataclass(frozen=True)
class ParsedPDF:
    title: str | None
    pages: list[PageText]
    sha256: str

    @property
    def page_count(self) -> int:
        return len(self.pages)


_SPACES = re.compile(r"[ \t ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Satır sonu tirelerini birleştirir, fazla boşlukları sadeleştirir."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def parse_pdf(data: bytes) -> ParsedPDF:
    if not data.startswith(b"%PDF"):
        raise PDFError("Dosya PDF değil")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise PDFError("Şifreli PDF'ler desteklenmiyor")
        pages = [PageText(i + 1, clean_text(page.extract_text() or "")) for i, page in enumerate(reader.pages)]
        title = None
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title).strip() or None
    except PDFError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise PDFError(f"PDF okunamadı: {exc}") from exc
    if not any(p.text for p in pages):
        raise PDFError("PDF'te metin bulunamadı (taranmış belge olabilir, OCR gerekir)")
    return ParsedPDF(title=title, pages=pages, sha256=hashlib.sha256(data).hexdigest())
