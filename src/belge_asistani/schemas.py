"""API istek ve yanıt modelleri."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from .qa import Answer
from .store import DocumentRecord, SearchHit


class DocumentOut(BaseModel):
    id: int
    filename: str
    title: str | None
    page_count: int
    chunk_count: int
    created_at: datetime

    @classmethod
    def of(cls, record: DocumentRecord) -> "DocumentOut":
        return cls(
            id=record.id,
            filename=record.filename,
            title=record.title,
            page_count=record.page_count,
            chunk_count=record.chunk_count,
            created_at=record.created_at,
        )


class UploadOut(BaseModel):
    document: DocumentOut
    created: bool


class _Query(BaseModel):
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[int] | None = None


class SearchIn(_Query):
    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("boş olamaz")
        return v


class AskIn(_Query):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("boş olamaz")
        return v


class HitOut(BaseModel):
    number: int
    document_id: int
    filename: str
    page: int
    score: float
    text: str

    @classmethod
    def many(cls, hits: list[SearchHit]) -> list["HitOut"]:
        return [
            cls(
                number=i,
                document_id=h.document_id,
                filename=h.filename,
                page=h.page,
                score=round(h.score, 4),
                text=h.text,
            )
            for i, h in enumerate(hits, start=1)
        ]


class AnswerOut(BaseModel):
    question: str
    answer: str
    answered: bool
    sources: list[HitOut]
    cited: list[int]
    model: str | None
    elapsed_ms: int

    @classmethod
    def of(cls, answer: Answer) -> "AnswerOut":
        return cls(
            question=answer.question,
            answer=answer.answer,
            answered=answer.answered,
            sources=HitOut.many(answer.sources),
            cited=answer.cited,
            model=answer.model,
            elapsed_ms=answer.elapsed_ms,
        )
