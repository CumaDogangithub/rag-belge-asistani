from __future__ import annotations

from typing import Protocol, Sequence


class EmbeddingError(RuntimeError):
    """Gömme sağlayıcısına ulaşılamadığında ya da beklenmeyen yanıt döndüğünde."""


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Her metin için ``dim`` uzunluğunda bir vektör döndürür."""
        ...


def batched(items: Sequence[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def check_dims(vectors: list[list[float]], dim: int, count: int) -> list[list[float]]:
    if len(vectors) != count:
        raise EmbeddingError(f"{count} metin için {len(vectors)} vektör döndü")
    for vector in vectors:
        if len(vector) != dim:
            raise EmbeddingError(
                f"Vektör boyutu {len(vector)}, beklenen {dim}. EMBEDDING_DIM ayarını modele göre düzeltin."
            )
    return vectors
