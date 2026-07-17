from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnnSearchRequest:
    """Milvus-style hybrid search request container."""

    data: Any
    anns_field: str = "vector"
    param: dict[str, Any] | None = None
    limit: int = 10
    expr: str | None = None
    expr_params: dict[str, Any] | None = None


@dataclass(frozen=True)
class RRFRanker:
    """Milvus-style reciprocal rank fusion ranker."""

    k: int = 60


@dataclass(frozen=True)
class WeightedRanker:
    """Milvus-style weighted ranker shape.

    Vastbase G100 executes hybrid ranking client-side; weights are applied to
    each request before the local RRF merge.
    """

    weights: tuple[float, ...]
    norm_score: bool

    def __init__(self, *weights: float, norm_score: bool = True) -> None:
        object.__setattr__(self, "weights", tuple(float(weight) for weight in weights))
        object.__setattr__(self, "norm_score", bool(norm_score))
