from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FunctionType(str, Enum):
    BM25 = "BM25"
    TEXTEMBEDDING = "TEXTEMBEDDING"
    RERANK = "RERANK"


@dataclass(frozen=True)
class Function:
    name: str
    function_type: FunctionType | str
    input_field_names: str | list[str]
    output_field_names: str | list[str] | None = None
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_field_names", self._normalize_names(self.input_field_names))
        if self.output_field_names is not None:
            object.__setattr__(self, "output_field_names", self._normalize_names(self.output_field_names))
        if not isinstance(self.params, dict):
            object.__setattr__(self, "params", dict(self.params))

    @staticmethod
    def _normalize_names(value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [value]
        return list(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "function_type": self.function_type.value if isinstance(self.function_type, FunctionType) else self.function_type,
            "input_field_names": list(self.input_field_names),
            "output_field_names": list(self.output_field_names or []),
            "description": self.description,
            "params": dict(self.params),
        }
