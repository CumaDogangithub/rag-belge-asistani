import pytest

from belge_asistani.pdf import PDFError, clean_text, parse_pdf
from pdfgen import make_pdf


def test_parse_pages_and_title(contract_pdf):
    parsed = parse_pdf(contract_pdf)
    assert parsed.title == "Konut Kira Sözleşmesi"
    assert parsed.page_count == 3
    assert parsed.pages[0].number == 1
    assert "Kadıköy ilçesinde" in parsed.pages[0].text
    assert "50.000 TL" in parsed.pages[1].text
    assert len(parsed.sha256) == 64


def test_same_bytes_same_hash(contract_pdf):
    assert parse_pdf(contract_pdf).sha256 == parse_pdf(bytes(contract_pdf)).sha256


def test_rejects_non_pdf():
    with pytest.raises(PDFError, match="PDF değil"):
        parse_pdf(b"merhaba")


def test_rejects_broken_pdf():
    with pytest.raises(PDFError):
        parse_pdf(b"%PDF-1.4\nbozuk dosya")


def test_rejects_pdf_without_text():
    with pytest.raises(PDFError, match="metin bulunamadı"):
        parse_pdf(make_pdf([[" "]]))


def test_clean_text_joins_hyphenated_words_and_spaces():
    assert clean_text("söz-\nleşme   metni\r\n\n\n\nson") == "sözleşme metni\n\nson"
