"""Testler için bağımlılıksız, küçük metin PDF'leri üretir.

Türkçe karakterler WinAnsi kodlamasına ``Differences`` ile eklenir; böylece pypdf
metni doğru çıkarabilir.
"""

from __future__ import annotations

_EXTRA = {"ş": 128, "Ş": 129, "ğ": 130, "Ğ": 131, "ı": 132, "İ": 133}
_DIFFERENCES = "/scedilla /Scedilla /gbreve /Gbreve /dotlessi /Idotaccent"


def _encode(text: str) -> bytes:
    out = bytearray()
    for char in text:
        if char in _EXTRA:
            out.append(_EXTRA[char])
        else:
            byte = char.encode("cp1252")
            out += byte
    escaped = bytes(out).replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    return b"(" + escaped + b")"


def make_pdf(pages: list[list[str]], title: str | None = None) -> bytes:
    """Her sayfa bir satır listesi; her satır ayrı bir metin satırı olarak yazılır."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding "
        b"/BaseEncoding /WinAnsiEncoding /Differences [128 " + _DIFFERENCES.encode() + b"] >> >>"
    )
    pages_id = len(objects) + 1 + 2 * len(pages)  # sayfa ağacı en sona eklenecek
    page_ids = []
    for lines in pages:
        stream = b"BT /F1 11 Tf 14 TL 50 800 Td " + b" ".join(_encode(line) + b" Tj T*" for line in lines) + b" ET"
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 595 842] "
                b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>" % (pages_id, font, content)
            )
        )
    kids = b" ".join(b"%d 0 R" % i for i in page_ids)
    assert add(b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % len(page_ids)) == pages_id
    catalog = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)
    info = add(b"<< /Title <FEFF" + title.encode("utf-16-be").hex().upper().encode() + b"> >>") if title else None

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    trailer = b"<< /Size %d /Root %d 0 R" % (len(objects) + 1, catalog)
    if info:
        trailer += b" /Info %d 0 R" % info
    out += b"trailer\n" + trailer + b" >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)
