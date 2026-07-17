from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class BaseEmbeddingFunction(ABC):
    @abstractmethod
    def encode_documents(self, documents: list[str]) -> list[Any]:
        raise NotImplementedError

    def encode_queries(self, queries: list[str]) -> list[Any]:
        return self.encode_documents(queries)

    def __call__(self, texts: list[str]) -> list[Any]:
        return self.encode_documents(texts)


class BaseRerankFunction(ABC):
    @abstractmethod
    def __call__(self, query: str, documents: list[str], top_k: int = 5) -> list["RerankResult"]:
        raise NotImplementedError


@dataclass(frozen=True)
class RerankResult:
    text: str
    score: float
    index: int

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "score": self.score, "index": self.index}
