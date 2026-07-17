from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .errors import VastbaseValidationError


METRIC_OPERATORS = {
    "COSINE": "<=>",
    "L2": "<->",
    "EUCLIDEAN": "<->",
    "IP": "<#>",
    "INNER_PRODUCT": "<#>",
}

METRIC_OPCLASSES = {
    "floatvector": {
        "COSINE": "floatvector_cosine_ops",
        "L2": "floatvector_l2_ops",
        "EUCLIDEAN": "floatvector_l2_ops",
        "IP": "floatvector_ip_ops",
        "INNER_PRODUCT": "floatvector_ip_ops",
    },
    "halfvector": {
        "COSINE": "halfvector_cosine_ops",
        "L2": "halfvector_l2_ops",
        "EUCLIDEAN": "halfvector_l2_ops",
        "IP": "halfvector_ip_ops",
        "INNER_PRODUCT": "halfvector_ip_ops",
    },
    "int8vector": {
        "COSINE": "int8vector_cosine_ops",
        "L2": "int8vector_l2_ops",
        "EUCLIDEAN": "int8vector_l2_ops",
        "IP": "int8vector_ip_ops",
        "INNER_PRODUCT": "int8vector_ip_ops",
    },
    "sparsevector": {
        "COSINE": "sparsevector_cosine_ops",
        "IP": "sparsevector_ip_ops",
        "INNER_PRODUCT": "sparsevector_ip_ops",
    },
}

VECTOR_CAST_TYPES = {
    "FLOAT_VECTOR": "floatvector",
    "FLOAT16_VECTOR": "halfvector",
    "HALF_VECTOR": "halfvector",
    "HALFVECTOR": "halfvector",
    "INT8_VECTOR": "int8vector",
    "INT8VECTOR": "int8vector",
    "SPARSE_FLOAT_VECTOR": "sparsevector",
    "SPARSEVECTOR": "sparsevector",
    "floatvector": "floatvector",
    "halfvector": "halfvector",
    "int8vector": "int8vector",
    "sparsevector": "sparsevector",
}

INDEX_TYPES = {
    "AUTOINDEX": "graph_index",
    "GRAPH_INDEX": "graph_index",
    "GRAPH": "graph_index",
    "HNSW": "hnsw",
    "IVF_FLAT": "ivfflat",
    "IVFFLAT": "ivfflat",
    "IVF_PQ": "ivfpq",
    "IVFPQ": "ivfpq",
    "DISKANN": "diskann",
    "HYBRIDANN": "hybridann",
    "FULLTEXT": "fulltext",
    "BM25": "fulltext",
}

INDEX_PARAM_ALIASES = {
    "nlist": "ivf_nlist",
    "lists": "ivf_nlist",
    "M": "m",
    "efConstruction": "ef_construction",
    "numSubQuantizers": "num_subquantizers",
    "byResidual": "by_residual",
    "search_list_size": "diskann_search_list_size",
}

SEARCH_PARAM_ALIASES = {
    "nprobe": "ivf_probes",
    "probes": "ivf_probes",
    "ef": "hnsw_ef_search",
    "efSearch": "hnsw_ef_search",
    "search_list_size": "diskann_search_list_size",
    "refine_k_factor": "ivfpq_refine_k_factor",
}

SEARCH_GUC_ALLOWLIST = {
    "ivf_probes",
    "hnsw_ef_search",
    "diskann_search_list_size",
    "diskann_query_with_pq",
    "hybrid_query_ivf_probes_factor",
    "ivfpq_refine_k_factor",
}

INDEX_PARAM_ALLOWLIST = {
    "graph_index": {"m", "ef_construction", "parallel_workers", "quantizer"},
    "hnsw": {"m", "ef_construction", "parallel_workers"},
    "ivfflat": {"ivf_nlist", "parallel_workers"},
    "ivfpq": {"ivf_nlist", "num_subquantizers", "nbits", "by_residual", "parallel_workers"},
    "diskann": {"occlusion_factor", "enable_quantization", "enable_subgraph", "parallel_workers", "m", "ef_construction"},
    "hybridann": {
        "m",
        "ef_construction",
        "parallel_workers",
        "fillfactor",
        "vec_index_magnitudes",
        "graph_magnitude_threshold",
    },
    "fulltext": {"dicts", "algorithms", "parallel_workers", "coefficients"},
}


def quote_ident(identifier: str) -> str:
    if not isinstance(identifier, str) or not identifier:
        raise VastbaseValidationError("identifier must be a non-empty string")
    if "\x00" in identifier:
        raise VastbaseValidationError("identifier cannot contain NUL bytes")
    return ".".join(f'"{part.replace(chr(34), chr(34) * 2)}"' for part in identifier.split("."))


def normalize_metric(metric_type: str | None) -> str:
    metric = (metric_type or "COSINE").upper()
    if metric not in METRIC_OPERATORS:
        supported = ", ".join(sorted(METRIC_OPERATORS))
        raise VastbaseValidationError(f"unsupported metric_type {metric_type!r}; supported: {supported}")
    return metric


def metric_operator(metric_type: str | None) -> str:
    return METRIC_OPERATORS[normalize_metric(metric_type)]


def normalize_vector_sql_type(vector_type: Any | None) -> str:
    if vector_type is None:
        return "floatvector"
    name = getattr(vector_type, "name", None)
    raw = str(name or getattr(vector_type, "value", vector_type))
    key = raw if raw in VECTOR_CAST_TYPES else raw.upper()
    try:
        return VECTOR_CAST_TYPES[key]
    except KeyError as exc:
        raise VastbaseValidationError(f"unsupported vector type {vector_type!r}") from exc


def metric_opclass(metric_type: str | None, *, vector_type: Any | None = None) -> str:
    sql_type = normalize_vector_sql_type(vector_type)
    metric = normalize_metric(metric_type)
    try:
        return METRIC_OPCLASSES[sql_type][metric]
    except KeyError as exc:
        raise VastbaseValidationError(f"metric_type {metric!r} is not supported for vector type {sql_type!r}") from exc


def normalize_index_type(index_type: str | None) -> str:
    index = (index_type or "GRAPH_INDEX").upper()
    if index not in INDEX_TYPES:
        supported = ", ".join(sorted(INDEX_TYPES))
        raise VastbaseValidationError(f"unsupported index_type {index_type!r}; supported: {supported}")
    return INDEX_TYPES[index]


def vector_literal(vector: Any, *, dimension: int | None = None, vector_type: Any | None = None) -> str:
    sql_type = normalize_vector_sql_type(vector_type)
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    if isinstance(vector, str):
        text = vector.strip()
        if sql_type == "sparsevector":
            if not (text.startswith("{") and "}/" in text):
                raise VastbaseValidationError("sparse vector string must be in '{0:1.0}/dim' format")
        elif not (text.startswith("[") and text.endswith("]")):
            raise VastbaseValidationError("vector string must be in '[1,2,3]' format")
        return text
    if sql_type == "sparsevector":
        return _sparse_vector_literal(vector, dimension=dimension)
    if not isinstance(vector, Sequence) or isinstance(vector, (bytes, bytearray)):
        raise VastbaseValidationError("vector must be a sequence of numbers")
    if dimension is not None and len(vector) != dimension:
        raise VastbaseValidationError(f"vector dimension mismatch: expected {dimension}, got {len(vector)}")
    values: list[str] = []
    for item in vector:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise VastbaseValidationError("vector values must be int or float")
        if sql_type == "int8vector":
            if not isinstance(item, int) or not -128 <= item <= 127:
                raise VastbaseValidationError("int8vector values must be integers in [-128, 127]")
            values.append(str(item))
            continue
        value = float(item)
        if not math.isfinite(value):
            raise VastbaseValidationError("vector values must be finite")
        values.append(format(value, ".17g"))
    return "[" + ",".join(values) + "]"


def _sparse_vector_literal(vector: Any, *, dimension: int | None = None) -> str:
    pairs: dict[int, float]
    resolved_dimension = dimension
    if isinstance(vector, Mapping):
        if "indices" in vector and "values" in vector:
            indices = list(vector["indices"])
            values = list(vector["values"])
            if len(indices) != len(values):
                raise VastbaseValidationError("sparse vector indices and values must have equal length")
            pairs = dict(zip(indices, values))
            resolved_dimension = int(vector.get("dim", resolved_dimension or (max(indices) + 1 if indices else 0)))
        else:
            pairs = dict(vector)
    elif isinstance(vector, Sequence) and not isinstance(vector, (bytes, bytearray)):
        pairs = dict(vector)
    else:
        raise VastbaseValidationError("sparse vector must be a mapping or a sequence of index/value pairs")
    normalized: list[tuple[int, str]] = []
    for index, value in pairs.items():
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise VastbaseValidationError("sparse vector indices must be non-negative integers")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise VastbaseValidationError("sparse vector values must be finite numbers")
        normalized.append((index, format(float(value), ".17g")))
    max_dimension = max((index for index, _ in normalized), default=-1) + 1
    resolved_dimension = int(resolved_dimension if resolved_dimension is not None else max_dimension)
    if resolved_dimension < max_dimension:
        raise VastbaseValidationError("sparse vector dimension is smaller than its largest index")
    body = ", ".join(f"{index}:{value}" for index, value in sorted(normalized))
    return "{" + body + f"}}/{resolved_dimension}"


def normalize_fields(fields: Mapping[str, str] | Sequence[Any] | None) -> dict[str, str]:
    if not fields:
        return {}
    if isinstance(fields, Mapping):
        return dict(fields)
    normalized: dict[str, str] = {}
    for field in fields:
        name = getattr(field, "name", None)
        if not name:
            raise VastbaseValidationError("field objects must expose a name")
        if hasattr(field, "sql_type"):
            normalized[name] = field.sql_type()
        else:
            dtype = getattr(field, "dtype", None)
            if dtype is None:
                raise VastbaseValidationError("field objects must expose dtype or sql_type()")
            normalized[name] = str(getattr(dtype, "value", dtype))
    return normalized


def flatten_milvus_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    flat = dict(params)
    nested = flat.pop("params", None)
    if isinstance(nested, Mapping):
        flat.update(nested)
    return flat


def normalize_index_params(params: Mapping[str, Any] | None, *, index_method: str | None = None) -> dict[str, Any]:
    flat = flatten_milvus_params(params)
    normalized: dict[str, Any] = {}
    for key, value in flat.items():
        normalized_key = INDEX_PARAM_ALIASES.get(key, key)
        normalized[normalized_key] = value
    if index_method is not None:
        allowed = INDEX_PARAM_ALLOWLIST.get(index_method)
        if allowed is None:
            raise VastbaseValidationError(f"unsupported index method {index_method!r}")
        unsupported = sorted(key for key in normalized if key not in allowed)
        if unsupported:
            supported = ", ".join(sorted(allowed)) or "none"
            raise VastbaseValidationError(
                f"unsupported params for index_type {index_method!r}: {', '.join(unsupported)}; supported: {supported}"
            )
    return normalized


def normalize_search_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    flat = flatten_milvus_params(params)
    normalized: dict[str, Any] = {}
    for key, value in flat.items():
        guc = SEARCH_PARAM_ALIASES.get(key, key)
        if guc in SEARCH_GUC_ALLOWLIST:
            normalized[guc] = value
    return normalized


def build_with_clause(params: Mapping[str, Any] | None) -> str:
    if not params:
        return ""
    parts: list[str] = []
    for key, value in params.items():
        if not key.replace("_", "").isalnum():
            raise VastbaseValidationError(f"unsafe index parameter name: {key!r}")
        rendered = _render_storage_parameter_value(value, key)
        parts.append(f"{key}={rendered}")
    return " WITH (" + ", ".join(parts) + ")"


def _render_storage_parameter_value(value: Any, key: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    rendered = str(value)
    if rendered.replace("_", "").isalnum():
        return rendered
    if "\x00" in rendered or ";" in rendered or "--" in rendered or "/*" in rendered or "*/" in rendered:
        raise VastbaseValidationError(f"unsafe index parameter value for {key!r}: {value!r}")
    return "'" + rendered.replace("'", "''") + "'"


def output_field_list(output_fields: Sequence[str] | None) -> str:
    if not output_fields:
        return ""
    return ", " + ", ".join(quote_ident(field) for field in output_fields)


def ensure_iterable_rows(data: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(data, Mapping):
        return [data]
    rows = list(data)
    if not all(isinstance(row, Mapping) for row in rows):
        raise VastbaseValidationError("data must be a mapping or an iterable of mappings")
    return rows
