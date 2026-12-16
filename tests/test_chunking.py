import pytest

from belge_asistani.chunking import chunk_pages, split_text
from belge_asistani.pdf import PageText


def test_short_text_is_one_chunk():
    assert split_text("Kısa bir metin.", 100, 20) == ["Kısa bir metin."]


def test_chunks_respect_size():
    text = " ".join(f"Bu {i}. cümledir." for i in range(200))
    chunks = split_text(text, 120, 30)
    assert len(chunks) > 5
    assert all(len(c) <= 120 for c in chunks)


def test_overlap_repeats_last_sentence():
    sentences = [f"Cümle numarası {i} burada." for i in range(20)]
    chunks = split_text(" ".join(sentences), 100, 40)
    for previous, current in zip(chunks, chunks[1:]):
        last_sentence = previous.split(". ")[-1]
        assert current.startswith(last_sentence.rstrip(".")), (previous, current)


def test_paragraphs_are_not_glued():
    chunks = split_text("Birinci paragraf.\n\nİkinci paragraf.", 1000, 10)
    assert chunks == ["Birinci paragraf. İkinci paragraf."]


def test_very_long_word_is_split():
    chunks = split_text("a" * 250, 100, 20)
    assert [len(c) for c in chunks] == [100, 100, 50]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("x", 100, 100)


def test_chunk_pages_keeps_page_numbers_and_order():
    pages = [PageText(1, "Bir. " * 30), PageText(2, ""), PageText(3, "Üç.")]
    chunks = chunk_pages(pages, 60, 10)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert chunks[-1].page == 3
    assert {c.page for c in chunks} == {1, 3}
