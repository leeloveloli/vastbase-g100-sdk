from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import VastbaseValidationError


@dataclass
class IndexParams:
    indexes: list[dict[str, Any]] = field(default_factory=list)

    def add_index(
        self,
        field_name: str,
        index_type: str = "",
        index_name: str = "",
        metric_type: str = "COSINE",
        params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        entry: dict[str, Any] = {
            "field_name": field_name,
            "index_type": index_type or kwargs.pop("index_type", "HNSW") or "HNSW",
            "metric_type": metric_type,
            "params": dict(params or {}),
        }
        if index_name:
            entry["index_name"] = index_name
        entry.update(kwargs)
        self.indexes.append(entry)


def normalize_index_entries(index_params: Any) -> list[dict[str, Any]]:
    if index_params is None:
        return []
    if isinstance(index_params, IndexParams):
        return [dict(entry) for entry in index_params.indexes]
    if isinstance(index_params, Mapping):
        if "indexes" in index_params and isinstance(index_params["indexes"], Sequence):
            return [dict(entry) for entry in index_params["indexes"]]
        return [dict(index_params)]
    if isinstance(index_params, Sequence) and not isinstance(index_params, (str, bytes, bytearray)):
        return [dict(entry) for entry in index_params]
    raise VastbaseValidationError("index_params must be IndexParams, a mapping, or a sequence of mappings")
