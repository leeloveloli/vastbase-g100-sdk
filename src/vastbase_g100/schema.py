from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from collections.abc import Iterator
from typing import Any, Optional

from .errors import VastbaseFeatureError


class DataType(str, Enum):
    INT64 = "BIGINT"
    INT32 = "INTEGER"
    VARCHAR = "TEXT"
    STRING = "TEXT"
    JSON = "JSONB"
    FLOAT = "REAL"
    DOUBLE = "DOUBLE PRECISION"
    BOOL = "BOOLEAN"
    FLOAT_VECTOR = "FLOAT_VECTOR"
    FLOAT16_VECTOR = "FLOAT16_VECTOR"
    HALF_VECTOR = "FLOAT16_VECTOR"
    INT8_VECTOR = "INT8_VECTOR"
    SPARSE_FLOAT_VECTOR = "SPARSE_FLOAT_VECTOR"
    BINARY_VECTOR = "BINARY_VECTOR"
    BFLOAT16_VECTOR = "BFLOAT16_VECTOR"


VECTOR_SQL_TYPES = {
    "FLOAT_VECTOR": "floatvector",
    "FLOAT16_VECTOR": "halfvector",
    "INT8_VECTOR": "int8vector",
    "SPARSE_FLOAT_VECTOR": "sparsevector",
}
VERSION_GATED_VECTOR_TYPES = {"FLOAT16_VECTOR", "INT8_VECTOR", "SPARSE_FLOAT_VECTOR"}
UNSUPPORTED_VECTOR_TYPES = {"BINARY_VECTOR", "BFLOAT16_VECTOR"}


def data_type_name(dtype: DataType | str | Any) -> str:
    name = getattr(dtype, "name", None)
    if name:
        return str(name).upper()
    raw = str(getattr(dtype, "value", dtype)).upper()
    aliases = {
        "HALF_VECTOR": "FLOAT16_VECTOR",
        "FLOAT16VECTOR": "FLOAT16_VECTOR",
        "HALFVECTOR": "FLOAT16_VECTOR",
        "INT8VECTOR": "INT8_VECTOR",
        "SPARSEVECTOR": "SPARSE_FLOAT_VECTOR",
        "SPARSE_FLOATVECTOR": "SPARSE_FLOAT_VECTOR",
        "FLOATVECTOR": "FLOAT_VECTOR",
    }
    return aliases.get(raw, raw)


def is_vector_data_type(dtype: DataType | str | Any) -> bool:
    return data_type_name(dtype) in {*VECTOR_SQL_TYPES, *UNSUPPORTED_VECTOR_TYPES}


def vector_sql_base(dtype: DataType | str | Any) -> str:
    name = data_type_name(dtype)
    if name in UNSUPPORTED_VECTOR_TYPES:
        raise VastbaseFeatureError(f"{name} is not supported by the Vastbase G100 SDK")
    try:
        return VECTOR_SQL_TYPES[name]
    except KeyError as exc:
        raise VastbaseFeatureError(f"{name} is not a supported Vastbase vector type") from exc


def vector_sql_type(dtype: DataType | str | Any, dim: int | None) -> str:
    sql_base = vector_sql_base(dtype)
    if sql_base == "sparsevector":
        return sql_base
    if not dim:
        raise ValueError(f"{data_type_name(dtype)} fields require dim")
    return f"{sql_base}({dim})"


@dataclass(frozen=True)
class FieldSchema:
    name: str
    dtype: DataType | str
    is_primary: bool = False
    auto_id: bool = False
    dim: Optional[int] = None
    nullable: bool = True

    def sql_type(self) -> str:
        if is_vector_data_type(self.dtype):
            return vector_sql_type(self.dtype, self.dim)
        return str(self.dtype.value if isinstance(self.dtype, DataType) else self.dtype)


@dataclass
class CollectionSchema:
    fields: list[FieldSchema] = field(default_factory=list)
    functions: list[Any] = field(default_factory=list)
    enable_dynamic_field: bool = False
    description: str | None = None

    def add_field(
        self,
        field_name: str | None = None,
        datatype: DataType | str | None = None,
        *,
        name: str | None = None,
        dtype: DataType | str | None = None,
        is_primary: bool = False,
        auto_id: bool = False,
        dim: int | None = None,
        nullable: bool = True,
        **_: object,
    ) -> None:
        resolved_name = field_name or name
        resolved_dtype = datatype or dtype
        if not resolved_name:
            raise ValueError("field name is required")
        if resolved_dtype is None:
            raise ValueError("field dtype is required")
        self.fields.append(
            FieldSchema(
                name=resolved_name,
                dtype=resolved_dtype,
                is_primary=is_primary,
                auto_id=auto_id,
                dim=dim,
                nullable=nullable,
            )
        )

    def __iter__(self) -> Iterator[FieldSchema]:
        return iter(self.fields)

    def add_function(self, function: Any) -> None:
        self.functions.append(function)
