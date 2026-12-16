"""Komut satırı: belge yükleme, listeleme, soru sorma ve sunucuyu başlatma."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings
from .embeddings import EmbeddingError
from .llm import LLMError
from .main import build_services
from .pdf import PDFError
from .store import StoreError


def _pdf_paths(items: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pdf"))
        else:
            paths.append(path)
    return paths


def cmd_ingest(services, args) -> int:
    failures = 0
    for path in _pdf_paths(args.paths):
        try:
            result = services.ingestor.ingest(path.read_bytes(), path.name)
        except (OSError, PDFError) as exc:
            print(f"✗ {path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        doc = result.document
        state = "eklendi" if result.created else "zaten vardı"
        print(f"✓ {path.name}: {state} (#{doc.id}, {doc.page_count} sayfa, {doc.chunk_count} parça)")
    return 1 if failures else 0


def cmd_list(services, args) -> int:
    documents = services.store.list_documents()
    if not documents:
        print("Henüz belge yok.")
    for doc in documents:
        print(f"#{doc.id:<4} {doc.filename}  {doc.page_count} sayfa, {doc.chunk_count} parça  {doc.created_at:%Y-%m-%d %H:%M}")
    return 0


def cmd_delete(services, args) -> int:
    if services.store.delete_document(args.id):
        print(f"#{args.id} silindi.")
        return 0
    print(f"#{args.id} bulunamadı.", file=sys.stderr)
    return 1


def cmd_ask(services, args) -> int:
    if args.pdf:
        code = cmd_ingest(services, argparse.Namespace(paths=args.pdf))
        if code:
            return code
    answer = services.qa.ask(" ".join(args.question), args.top_k)
    print(answer.answer)
    if answer.sources:
        print("\nKaynaklar:")
        for number, hit in enumerate(answer.sources, start=1):
            mark = "*" if number in answer.cited else " "
            print(f" {mark}[{number}] {hit.filename}, sayfa {hit.page} (benzerlik {hit.score:.2f})")
    return 0


def cmd_serve(args) -> int:  # pragma: no cover - sunucuyu başlatır
    import uvicorn

    uvicorn.run("belge_asistani.main:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="belge-asistani", description="PDF belgelerine soru soran RAG asistanı.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="PDF dosyalarını ya da klasörlerini yükle")
    p.add_argument("paths", nargs="+")

    sub.add_parser("list", help="yüklü belgeleri listele")

    p = sub.add_parser("delete", help="belgeyi sil")
    p.add_argument("id", type=int)

    p = sub.add_parser("ask", help="soru sor")
    p.add_argument("question", nargs="+")
    p.add_argument("--top-k", type=int)
    p.add_argument("--pdf", action="append", help="sormadan önce bu PDF'i yükle (veritabanısız deneme için)")

    p = sub.add_parser("serve", help="web arayüzü ve API'yi başlat")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    return parser


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return cmd_serve(args)
    try:
        settings = settings or Settings.from_env()
        if not settings.database_url and args.command in ("ingest", "list", "delete"):
            print(
                "Uyarı: DATABASE_URL tanımlı değil, bellek içi depo kullanılıyor; komut bitince veriler silinir.",
                file=sys.stderr,
            )
        services = build_services(settings)
        handlers = {"ingest": cmd_ingest, "list": cmd_list, "delete": cmd_delete, "ask": cmd_ask}
        return handlers[args.command](services, args)
    except (ValueError, StoreError, EmbeddingError, LLMError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
