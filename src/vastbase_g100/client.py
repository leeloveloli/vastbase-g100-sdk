from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .errors import VastbaseFeatureError, VastbaseValidationError
from .filters import compile_filter
from .functions import Function, FunctionType
from .index import IndexParams, normalize_index_entries
from .schema import (
    VERSION_GATED_VECTOR_TYPES,
    CollectionSchema,
    data_type_name,
    is_vector_data_type,
    vector_sql_base,
    vector_sql_type,
)
from .sql import (
    build_with_clause,
    ensure_iterable_rows,
    flatten_milvus_params,
    metric_opclass,
    metric_operator,
    normalize_fields,
    normalize_index_params,
    normalize_index_type,
    normalize_metric,
    normalize_search_params,
    normalize_vector_sql_type,
    quote_ident,
    vector_literal,
)


SCALAR_INDEX_METHODS = {"btree", "hash", "gin", "gist", "brin"}
SQL_PRIVILEGES = {
    "SELECT",
    "INSERT",
    "UPDATE",
    "DELETE",
    "TRUNCATE",
    "REFERENCES",
    "TRIGGER",
    "ALL",
    "ALL PRIVILEGES",
    "CREATE",
    "CONNECT",
    "TEMPORARY",
    "EXECUTE",
    "USAGE",
}


@dataclass(frozen=True)
class _RankerSpec:
    mode: str
    weights: list[float]
    rrf_k: int


class _BatchIterator:
    def __init__(
        self,
        fetch_batch: Callable[[int, int], list[Any]],
        *,
        batch_size: int,
        limit: int | None,
        offset: int = 0,
    ) -> None:
        if batch_size < 1:
            raise VastbaseValidationError("batch_size must be positive")
        if limit is not None and limit < 0:
            raise VastbaseValidationError("limit must be non-negative")
        if offset < 0:
            raise VastbaseValidationError("offset must be non-negative")
        self._fetch_batch = fetch_batch
        self._batch_size = batch_size
        self._limit = limit
        self._offset = offset
        self._consumed = 0
        self._closed = False

    def next(self) -> list[Any]:
        if self._closed:
            return []
        if self._limit is not None:
            remaining = self._limit - self._consumed
            if remaining <= 0:
                self.close()
                return []
            size = min(self._batch_size, remaining)
        else:
            size = self._batch_size
        rows = self._fetch_batch(self._offset + self._consumed, size)
        self._consumed += len(rows)
        if len(rows) < size:
            self.close()
        return rows

    def close(self) -> None:
        self._closed = True


class VastbaseG100Client:
    """Milvus-style client backed by Vastbase G100 SQL."""

    def __init__(
        self,
        uri: str | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 5432,
        database: str = "postgres",
        dbname: str | None = None,
        user: str | None = None,
        password: str | None = None,
        schema: str | None = None,
        autocommit: bool = True,
        connect_timeout: int | None = None,
        connection: Any | None = None,
        register_vector: bool = True,
        embedding_function: Any | None = None,
        rerank_function: Any | None = None,
        **kwargs: Any,
    ) -> None:
        timeout = kwargs.pop("timeout", None)
        statement_timeout = kwargs.pop("statement_timeout", timeout)
        self.schema = schema
        self.autocommit = autocommit
        self._collection_meta: dict[str, dict[str, Any]] = {}
        self._aliases: dict[str, str] = {}
        self._functions: dict[str, Any] = {}
        self.embedding_function = embedding_function
        self.rerank_function = rerank_function
        self._statement_timeout_ms: int | None = None
        self._version_info: dict[str, Any] | None = None
        self._owns_connection = connection is None
        self._conn = connection or self._connect(
            uri=uri,
            host=host,
            port=port,
            database=dbname or database,
            user=user,
            password=password,
            connect_timeout=connect_timeout,
            kwargs=kwargs,
        )
        if hasattr(self._conn, "autocommit"):
            self._conn.autocommit = autocommit
        if statement_timeout is not None:
            self.set_statement_timeout(statement_timeout)
        if register_vector:
            self._try_register_vector()
        if schema:
            self.execute(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(schema)}")
            self.execute(f"SET search_path TO {quote_ident(schema)}, public")

    @classmethod
    def from_uri(cls, uri: str, **kwargs: Any) -> "VastbaseG100Client":
        return cls(uri=uri, **kwargs)

    def __enter__(self) -> "VastbaseG100Client":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def connection(self) -> Any:
        return self._conn

    def _connect(self, **params: Any) -> Any:
        try:
            import psycopg2
        except ImportError as exc:
            raise VastbaseFeatureError("psycopg2 is required to connect to Vastbase G100") from exc

        uri = params.pop("uri", None)
        kwargs = params.pop("kwargs", {})
        connect_args = {key: value for key, value in params.items() if value is not None}
        connect_args.update(kwargs)
        if uri:
            return psycopg2.connect(uri, **connect_args)
        return psycopg2.connect(**connect_args)

    def _try_register_vector(self) -> None:
        try:
            from vastbase.psycopg2 import register_vector
        except Exception:
            return
        try:
            register_vector(self._conn)
        except Exception:
            return

    def cursor(self) -> Any:
        return self._conn.cursor()

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any:
        cur = self.cursor()
        try:
            cur.execute(sql, params or ())
            return cur
        except Exception:
            if hasattr(self._conn, "rollback"):
                self._conn.rollback()
            raise

    def set_statement_timeout(self, timeout: float | int | None) -> None:
        if timeout is None:
            self._statement_timeout_ms = None
            self.execute("SET statement_timeout = 0")
            return
        timeout_ms = self._timeout_to_ms(timeout)
        self._statement_timeout_ms = timeout_ms
        self.execute("SET statement_timeout = %s", (timeout_ms,))

    def _apply_timeout(self, timeout: float | int | None) -> None:
        if timeout is not None:
            self.set_statement_timeout(timeout)

    def _timeout_to_ms(self, timeout: float | int) -> int:
        value = float(timeout)
        if not math.isfinite(value) or value < 0:
            raise VastbaseValidationError("timeout must be a non-negative finite number")
        return int(value * 1000)

    def close(self) -> None:
        if self._owns_connection and self._conn is not None:
            self._conn.close()
        self._conn = None

    def get_vb_version(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._version_info is not None and not refresh:
            return dict(self._version_info)
        row = self.execute("SELECT vb_version()").fetchone()
        full = str(row[0] if row and row[0] is not None else "")
        version_match = re.search(r"version\s*:\s*V(\d+)\.(\d+)\s*\(Build\s+(\d+)\)", full, re.IGNORECASE)
        patch_match = re.search(r"patch\s*:\s*(\d+)", full, re.IGNORECASE)
        if not version_match:
            raise VastbaseFeatureError(f"cannot parse Vastbase vb_version() response: {full!r}")
        major, minor, build = (int(item) for item in version_match.groups())
        patch_level = int(patch_match.group(1)) if patch_match else 0
        has_309p1 = (major, minor, build, patch_level) >= (3, 0, 9, 1)
        self._version_info = {
            "full": full,
            "major": major,
            "minor": minor,
            "build": build,
            "patch_level": patch_level,
            "has_new_vector_types": has_309p1,
            "has_sparsevector": has_309p1,
            "has_int8vector": has_309p1,
            "has_halfvector": has_309p1,
            "has_bm25_highlight": has_309p1,
            "has_buffer_inspection": has_309p1,
        }
        return dict(self._version_info)

    def check_vb_version(self, required: tuple[int, int, int, int] = (3, 0, 9, 1)) -> bool:
        version = self.get_vb_version()
        return (version["major"], version["minor"], version["build"], version["patch_level"]) >= required

    def _require_vb_version(
        self,
        feature_name: str,
        required: tuple[int, int, int, int] = (3, 0, 9, 1),
    ) -> None:
        if self.check_vb_version(required):
            return
        version = self.get_vb_version()
        raise VastbaseFeatureError(
            f"{feature_name} requires Vastbase V{required[0]}.{required[1]} Build {required[2]} "
            f"Patch {required[3]}+, but server is V{version['major']}.{version['minor']} "
            f"Build {version['build']} Patch {version['patch_level']}"
        )

    def _require_vector_type(self, vector_type: Any) -> None:
        if data_type_name(vector_type) in VERSION_GATED_VECTOR_TYPES:
            self._require_vb_version(data_type_name(vector_type))

    def create_collection(
        self,
        collection_name: str,
        dimension: int | None = None,
        *,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        metric_type: str = "COSINE",
        auto_id: bool = False,
        id_type: str = "BIGINT",
        extra_fields: Mapping[str, str] | Sequence[Any] | None = None,
        schema: Mapping[str, str] | Sequence[Any] | None = None,
        index_params: Any | None = None,
        overwrite: bool = False,
        enable_dynamic_field: bool = False,
        dynamic_field_name: str = "$meta",
        enable_partitions: bool = False,
        partition_field_name: str = "_partition",
        timeout: float | int | None = None,
        **_: Any,
    ) -> None:
        self._apply_timeout(timeout)
        schema_fields = list(schema or ()) if schema and not isinstance(schema, Mapping) else []
        schema_functions = list(getattr(schema, "functions", []) or [])
        vector_fields = [field for field in schema_fields if is_vector_data_type(getattr(field, "dtype", None))]
        for field in schema_fields:
            if getattr(field, "is_primary", False):
                primary_field_name = getattr(field, "name", primary_field_name)
                auto_id = bool(getattr(field, "auto_id", auto_id))
                id_type = str(getattr(getattr(field, "dtype", id_type), "value", getattr(field, "dtype", id_type)))
        selected_vector = next((field for field in vector_fields if getattr(field, "name", None) == vector_field_name), None)
        if selected_vector is None and vector_fields:
            selected_vector = vector_fields[0]
        selected_vector_type: Any = "FLOAT_VECTOR"
        if selected_vector is not None:
            vector_field_name = getattr(selected_vector, "name", vector_field_name)
            dimension = getattr(selected_vector, "dim", dimension)
            selected_vector_type = getattr(selected_vector, "dtype", selected_vector_type)
        for field in vector_fields:
            self._require_vector_type(getattr(field, "dtype", "FLOAT_VECTOR"))
        enable_dynamic_field = enable_dynamic_field or bool(getattr(schema, "enable_dynamic_field", False))
        selected_sql_base = vector_sql_base(selected_vector_type)
        if selected_sql_base != "sparsevector":
            if dimension is None:
                raise VastbaseValidationError("dimension is required unless schema contains a vector field with dim")
            if dimension < 1 or dimension > 16384:
                raise VastbaseValidationError("Vastbase vector dimension must be in [1, 16384]")
        normalize_metric(metric_type)
        fields = normalize_fields(extra_fields or schema)
        fields.pop(primary_field_name, None)
        fields.pop(vector_field_name, None)
        if enable_dynamic_field:
            fields.pop(dynamic_field_name, None)
        if enable_partitions:
            fields.pop(partition_field_name, None)

        table = self._table(collection_name)
        if overwrite:
            self.drop_collection(collection_name, if_exists=True)

        normalized_id_type = str(id_type).upper()
        if normalized_id_type in {"DATA_TYPE.INT64", "INT64"}:
            normalized_id_type = "BIGINT"
        elif normalized_id_type in {"DATA_TYPE.VARCHAR", "VARCHAR", "STRING"}:
            normalized_id_type = "TEXT"
        elif normalized_id_type in {"BIGINT", "TEXT"}:
            pass
        else:
            raise VastbaseValidationError("id_type must be BIGINT/INT64 or VARCHAR/TEXT")
        if auto_id and normalized_id_type != "BIGINT":
            raise VastbaseValidationError("auto_id is only supported for BIGINT primary keys")
        primary_type = "BIGSERIAL" if auto_id else normalized_id_type
        columns = [
            f"{quote_ident(primary_field_name)} {primary_type} PRIMARY KEY",
            f"{quote_ident(vector_field_name)} {vector_sql_type(selected_vector_type, dimension)} NOT NULL",
        ]
        for name, sql_type in fields.items():
            columns.append(f"{quote_ident(name)} {sql_type}")
        if enable_partitions:
            columns.append(f"{quote_ident(partition_field_name)} TEXT NOT NULL DEFAULT '_default'")
        if enable_dynamic_field:
            columns.append(f"{quote_ident(dynamic_field_name)} JSONB NOT NULL DEFAULT '{{}}'::jsonb")
        self.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)})")
        self._collection_meta[collection_name] = {
            "fields": {primary_field_name, vector_field_name, *fields.keys()}
            | ({partition_field_name} if enable_partitions else set())
            | ({dynamic_field_name} if enable_dynamic_field else set()),
            "dynamic_field_name": dynamic_field_name if enable_dynamic_field else None,
            "partition_field_name": partition_field_name if enable_partitions else None,
            "functions": schema_functions,
            "vector_types": {
                **{getattr(field, "name"): vector_sql_base(getattr(field, "dtype")) for field in vector_fields},
                vector_field_name: selected_sql_base,
            },
            "vector_dimensions": {
                **{getattr(field, "name"): getattr(field, "dim", None) for field in vector_fields},
                vector_field_name: dimension,
            },
        }
        for index_entry in normalize_index_entries(index_params):
            entry = {
                "collection_name": collection_name,
                "field_name": vector_field_name,
                "metric_type": metric_type,
                **index_entry,
            }
            self.create_index(**entry)

    def prepare_index_params(self, field_name: str = "", **kwargs: Any) -> IndexParams:
        index_params = IndexParams()
        if field_name:
            index_params.add_index(field_name=field_name, **kwargs)
        return index_params

    def create_schema(
        self,
        *,
        auto_id: bool = False,
        enable_dynamic_field: bool = False,
        fields: Sequence[Any] | None = None,
        description: str | None = None,
        **_: Any,
    ) -> CollectionSchema:
        schema = CollectionSchema(enable_dynamic_field=enable_dynamic_field, description=description)
        for field in fields or ():
            if hasattr(field, "name") and hasattr(field, "dtype"):
                schema.add_field(
                    name=field.name,
                    dtype=field.dtype,
                    is_primary=bool(getattr(field, "is_primary", False)),
                    auto_id=bool(getattr(field, "auto_id", False)) or auto_id,
                    dim=getattr(field, "dim", None),
                    nullable=bool(getattr(field, "nullable", True)),
                )
            elif isinstance(field, Mapping):
                schema.add_field(**field)
            else:
                raise VastbaseValidationError("schema fields must be FieldSchema-like objects or mappings")
        return schema

    def create_index(
        self,
        collection_name: str,
        index_params: Any | None = None,
        timeout: float | int | None = None,
        *,
        field_name: str = "vector",
        index_name: str | None = None,
        index_type: str = "GRAPH_INDEX",
        metric_type: str = "COSINE",
        params: Mapping[str, Any] | None = None,
        **_: Any,
    ) -> None:
        self._apply_timeout(timeout)
        if index_params is not None:
            for index_entry in normalize_index_entries(index_params):
                self.create_index(collection_name, **index_entry)
            return
        table = self._table(collection_name)
        index_method = normalize_index_type(index_type)
        if index_method == "fulltext":
            self.create_fulltext_index(
                collection_name,
                field_names=[field_name],
                index_name=index_name,
                params=params,
            )
            return
        vector_type = self._vector_type_for_field(collection_name, field_name)
        self._require_vector_type(vector_type)
        opclass = metric_opclass(metric_type, vector_type=vector_type)
        index_params = normalize_index_params(params, index_method=index_method)
        with_clause = build_with_clause(index_params)
        index = quote_ident(index_name or f"{collection_name}_{field_name}_{index_method}_idx")
        field = quote_ident(field_name)
        self.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {table} USING {index_method} ({field} {opclass}){with_clause}")

    def create_fulltext_index(
        self,
        collection_name: str,
        *,
        field_name: str | None = None,
        field_names: Sequence[str] | None = None,
        index_name: str | None = None,
        params: Mapping[str, Any] | None = None,
        if_not_exists: bool = True,
        **_: Any,
    ) -> None:
        fields = list(field_names or ([field_name] if field_name else ["text"]))
        if not fields:
            raise VastbaseValidationError("fulltext index requires at least one field")
        normalized_params = normalize_index_params(params, index_method="fulltext")
        exists_sql = "IF NOT EXISTS " if if_not_exists else ""
        suffix = "_".join(field.strip("$").replace(".", "_") for field in fields)
        index = self._index_identifier(index_name or f"{collection_name}_{suffix}_fulltext_idx")
        field_sql = ", ".join(quote_ident(field) for field in fields)
        self.execute(
            f"CREATE INDEX {exists_sql}{index} ON {self._table(collection_name)} "
            f"USING fulltext ({field_sql}){build_with_clause(normalized_params)}"
        )

    def bm25_search_highlight(
        self,
        text: str | None,
        query: str,
        *,
        collection_name: str | None = None,
        field_name: str | None = None,
        start_sel: str = "<b>",
        stop_sel: str = "</b>",
        dictionary: str | None = None,
    ) -> str | list[str]:
        self._require_vb_version("bm25_search_highlight()")
        if not isinstance(query, str) or not query.strip():
            raise VastbaseValidationError("query must be a non-empty string")
        dict_sql = ", %s::regdictionary" if dictionary else ""
        dict_params: tuple[Any, ...] = (dictionary,) if dictionary else ()
        if collection_name or field_name:
            if not collection_name or not field_name:
                raise VastbaseValidationError("collection_name and field_name must be provided together")
            sql = (
                f"SELECT bm25_search_highlight({quote_ident(field_name)}, %s, %s, %s{dict_sql}) "
                f"FROM {self._table(collection_name)}"
            )
            rows = self.execute(sql, (query, start_sel, stop_sel, *dict_params)).fetchall()
            return [str(row[0] or "") for row in rows]
        if text is None:
            raise VastbaseValidationError("text is required in direct highlight mode")
        sql = f"SELECT bm25_search_highlight(%s, %s, %s, %s{dict_sql})"
        row = self.execute(sql, (text, query, start_sel, stop_sel, *dict_params)).fetchone()
        return str(row[0] if row and row[0] is not None else "")

    def vectorbuffer_inspect(self, buffer_id: int | None = None) -> list[dict[str, Any]]:
        self._require_vb_version("vectorbuffer_inspect()")
        if buffer_id is None:
            cur = self.execute("SELECT * FROM vectorbuffer_inspect()")
        else:
            cur = self.execute("SELECT * FROM vectorbuffer_inspect(%s)", (buffer_id,))
        return self._rows_as_dicts(cur)

    def bulkbuffer_inspect(self, buffer_id: int | None = None) -> list[dict[str, Any]]:
        self._require_vb_version("bulkbuffer_inspect()")
        if buffer_id is None:
            cur = self.execute("SELECT * FROM bulkbuffer_inspect()")
        else:
            cur = self.execute("SELECT * FROM bulkbuffer_inspect(%s)", (buffer_id,))
        return self._rows_as_dicts(cur)

    def create_scalar_index(
        self,
        collection_name: str,
        field_name: str,
        *,
        index_name: str | None = None,
        method: str = "btree",
        unique: bool = False,
        filter: str | None = None,
        if_not_exists: bool = True,
        **_: Any,
    ) -> None:
        method_name = method.lower()
        if method_name not in SCALAR_INDEX_METHODS:
            supported = ", ".join(sorted(SCALAR_INDEX_METHODS))
            raise VastbaseValidationError(f"unsupported scalar index method {method!r}; supported: {supported}")
        unique_sql = "UNIQUE " if unique else ""
        exists_sql = "IF NOT EXISTS " if if_not_exists else ""
        index = self._index_identifier(index_name or f"{collection_name}_{field_name}_{method_name}_idx")
        sql = f"CREATE {unique_sql}INDEX {exists_sql}{index} ON {self._table(collection_name)} USING {method_name} ({quote_ident(field_name)})"
        params: tuple[Any, ...] = ()
        if filter:
            filter_sql, filter_params = compile_filter(
                filter,
                static_fields=self._collection_metadata(collection_name).get("fields"),
                dynamic_field_name=self._collection_metadata(collection_name).get("dynamic_field_name"),
            )
            sql += " WHERE " + filter_sql
            params = filter_params
        self.execute(sql, params)

    def drop_index(
        self,
        collection_name: str,
        index_name: str | None = None,
        *,
        field_name: str = "vector",
        index_type: str = "GRAPH_INDEX",
        **_: Any,
    ) -> None:
        index_method = normalize_index_type(index_type)
        index = self._index_identifier(index_name or f"{collection_name}_{field_name}_{index_method}_idx")
        self.execute(f"DROP INDEX IF EXISTS {index}")

    def list_indexes(self, collection_name: str, **_: Any) -> list[str]:
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (self.schema, self._collection_table_name(collection_name)) if self.schema else (
            self._collection_table_name(collection_name),
        )
        sql = f"""
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = {schema_sql}
              AND tablename = %s
            ORDER BY indexname
        """
        return [row[0] for row in self.execute(sql, params).fetchall()]

    def describe_index(self, collection_name: str, index_name: str, **_: Any) -> dict[str, Any]:
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (
            (self.schema, self._collection_table_name(collection_name), index_name)
            if self.schema
            else (self._collection_table_name(collection_name), index_name)
        )
        sql = f"""
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = {schema_sql}
              AND tablename = %s
              AND indexname = %s
        """
        row = self.execute(sql, params).fetchone()
        if not row or not row[0]:
            raise VastbaseValidationError(f"index does not exist: {index_name!r}")
        return {"collection_name": self._aliases.get(collection_name, collection_name), "index_name": row[0], "indexdef": row[1]}

    def list_collections(self, **_: Any) -> list[str]:
        if self.schema:
            sql = """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = %s AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """
            cur = self.execute(sql, (self.schema,))
        else:
            sql = """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """
            cur = self.execute(sql)
        return [row[0] for row in cur.fetchall() if not str(row[0]).startswith("__vastbase_g100_")]

    def has_collection(self, collection_name: str, **_: Any) -> bool:
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (self.schema, collection_name) if self.schema else (collection_name,)
        sql = f"""
            SELECT EXISTS (
                SELECT 1
                FROM information_schema.tables
                WHERE table_schema = {schema_sql}
                  AND table_name = %s
                  AND table_type = 'BASE TABLE'
            )
        """
        return bool(self.execute(sql, params).fetchone()[0])

    def describe_collection(self, collection_name: str, **_: Any) -> dict[str, Any]:
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (self.schema, collection_name) if self.schema else (collection_name,)
        sql = f"""
            SELECT column_name, data_type, udt_name, is_nullable
            FROM information_schema.columns
            WHERE table_schema = {schema_sql}
              AND table_name = %s
            ORDER BY ordinal_position
        """
        rows = self.execute(sql, params).fetchall()
        fields = [
            {
                "name": row[0],
                "data_type": row[1],
                "udt_name": row[2],
                "nullable": row[3] == "YES",
            }
            for row in rows
        ]
        return {
            "collection_name": collection_name,
            "schema": self.schema,
            "fields": fields,
            "properties": self._get_properties("collection", collection_name),
        }

    def rename_collection(self, old_name: str, new_name: str, **_: Any) -> None:
        resolved_old = self._aliases.get(old_name, old_name)
        self.execute(f"ALTER TABLE {self._table(resolved_old)} RENAME TO {quote_ident(new_name)}")
        if resolved_old in self._collection_meta:
            self._collection_meta[new_name] = self._collection_meta.pop(resolved_old)
        if old_name in self._collection_meta:
            self._collection_meta[new_name] = self._collection_meta.pop(old_name)
        for alias, target in list(self._aliases.items()):
            if target == resolved_old:
                self._aliases[alias] = new_name
        for table_getter in (self._alias_table, self._partition_table, self._properties_table):
            try:
                self.execute(
                    f"UPDATE {table_getter()} SET collection_name = %s WHERE collection_name = %s",
                    (new_name, resolved_old),
                )
            except Exception:
                pass

    def truncate_collection(self, collection_name: str, **_: Any) -> None:
        self.execute(f"TRUNCATE TABLE {self._table(collection_name)}")

    def add_collection_field(
        self,
        collection_name: str,
        field_name: str | None = None,
        data_type: str | None = None,
        *,
        field: Any | None = None,
        nullable: bool = True,
        default: Any | None = None,
        **_: Any,
    ) -> None:
        if field is not None:
            field_name = getattr(field, "name", field_name)
            if hasattr(field, "sql_type"):
                data_type = field.sql_type()
            else:
                dtype = getattr(field, "dtype", data_type)
                data_type = str(getattr(dtype, "value", dtype))
            nullable = bool(getattr(field, "nullable", nullable))
        if not field_name or not data_type:
            raise VastbaseValidationError("add_collection_field requires field_name and data_type")
        null_sql = "" if nullable else " NOT NULL"
        sql = f"ALTER TABLE {self._table(collection_name)} ADD COLUMN {quote_ident(field_name)} {data_type}{null_sql}"
        if default is not None:
            sql += " DEFAULT %s"
            self.execute(sql, (default,))
        else:
            self.execute(sql)
        meta = self._collection_metadata(collection_name)
        meta.setdefault("fields", set()).add(field_name)

    def drop_collection_field(
        self,
        collection_name: str,
        field_name: str,
        *,
        if_exists: bool = True,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        **_: Any,
    ) -> None:
        meta = self._collection_metadata(collection_name)
        protected = {
            primary_field_name,
            vector_field_name,
            meta.get("dynamic_field_name"),
            meta.get("partition_field_name"),
        }
        if field_name in protected:
            raise VastbaseValidationError(f"cannot drop protected collection field {field_name!r}")
        exists_sql = "IF EXISTS " if if_exists else ""
        self.execute(f"ALTER TABLE {self._table(collection_name)} DROP COLUMN {exists_sql}{quote_ident(field_name)}")
        meta.setdefault("fields", set()).discard(field_name)

    def get_collection_stats(self, collection_name: str, **_: Any) -> dict[str, Any]:
        table_name = self._qualified_table_name(collection_name)
        sql = f"SELECT COUNT(*)::bigint, pg_total_relation_size(%s::regclass), pg_indexes_size(%s::regclass) FROM {self._table(collection_name)}"
        row = self.execute(sql, (table_name, table_name)).fetchone()
        count = int(row[0])
        return {
            "collection_name": self._aliases.get(collection_name, collection_name),
            "row_count": count,
            "num_entities": count,
            "total_bytes": int(row[1]) if len(row) > 1 and row[1] is not None else None,
            "index_bytes": int(row[2]) if len(row) > 2 and row[2] is not None else None,
        }

    def table_stats(self, collection_name: str, **_: Any) -> dict[str, Any]:
        table_name = self._qualified_table_name(collection_name)
        sql = """
            SELECT c.reltuples::bigint AS estimated_rows,
                   pg_relation_size(%s::regclass) AS table_bytes,
                   pg_total_relation_size(%s::regclass) AS total_bytes
            FROM pg_class c
            WHERE c.oid = %s::regclass
        """
        row = self.execute(sql, (table_name, table_name, table_name)).fetchone()
        return {
            "collection_name": self._aliases.get(collection_name, collection_name),
            "estimated_rows": int(row[0]) if row and row[0] is not None else None,
            "table_bytes": int(row[1]) if row and row[1] is not None else None,
            "total_bytes": int(row[2]) if row and row[2] is not None else None,
        }

    def index_stats(self, collection_name: str, **_: Any) -> list[dict[str, Any]]:
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (
            (self.schema, self._collection_table_name(collection_name))
            if self.schema
            else (self._collection_table_name(collection_name),)
        )
        sql = f"""
            SELECT indexrelname,
                   idx_scan,
                   idx_tup_read,
                   idx_tup_fetch,
                   pg_relation_size(indexrelid) AS index_bytes
            FROM pg_stat_user_indexes
            WHERE schemaname = {schema_sql}
              AND relname = %s
            ORDER BY indexrelname
        """
        rows = self.execute(sql, params).fetchall()
        return [
            {
                "collection_name": self._aliases.get(collection_name, collection_name),
                "index_name": row[0],
                "idx_scan": int(row[1]),
                "idx_tup_read": int(row[2]),
                "idx_tup_fetch": int(row[3]),
                "index_bytes": int(row[4]) if row[4] is not None else None,
            }
            for row in rows
        ]

    def analyze_table(self, collection_name: str, **_: Any) -> None:
        self.execute(f"ANALYZE {self._table(collection_name)}")

    def reindex_collection(self, collection_name: str, **_: Any) -> None:
        self.execute(f"REINDEX TABLE {self._table(collection_name)}")

    def compact_collection(self, collection_name: str, *, analyze: bool = True, **_: Any) -> None:
        option = "VACUUM (ANALYZE)" if analyze else "VACUUM"
        self.execute(f"{option} {self._table(collection_name)}")

    def create_jsonb_index(
        self,
        collection_name: str,
        *,
        field_name: str = "$meta",
        index_name: str | None = None,
        path_ops: bool = True,
        if_not_exists: bool = True,
        **_: Any,
    ) -> None:
        exists_sql = "IF NOT EXISTS " if if_not_exists else ""
        index = self._index_identifier(index_name or f"{collection_name}_{field_name.strip('$').replace('.', '_')}_jsonb_gin_idx")
        opclass = " jsonb_path_ops" if path_ops else ""
        self.execute(f"CREATE INDEX {exists_sql}{index} ON {self._table(collection_name)} USING gin ({quote_ident(field_name)}{opclass})")

    def query_json_contains(
        self,
        collection_name: str,
        contains: Mapping[str, Any],
        *,
        field_name: str = "$meta",
        output_fields: Sequence[str] | None = None,
        limit: int | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        if not isinstance(contains, Mapping):
            raise VastbaseValidationError("contains must be a mapping")
        select, select_params = self._select_fields(collection_name, output_fields)
        where, where_params = self._where_clause(
            collection_name,
            filter=None,
            partition_names=self._merge_partition_names(partition_name, partition_names),
        )
        clause = f"{quote_ident(field_name)} @> %s::jsonb"
        sql = f"SELECT {select} FROM {self._table(collection_name)}{self._combine_where_clauses(where, clause)}"
        params = select_params + where_params + (json.dumps(dict(contains), ensure_ascii=False, separators=(",", ":")),)
        if limit is not None:
            sql += " LIMIT %s"
            params += (limit,)
        return self._rows_as_dicts(self.execute(sql, params))

    def alter_collection_properties(self, collection_name: str, properties: Mapping[str, Any], **_: Any) -> None:
        current = self._get_properties("collection", collection_name)
        current.update(dict(properties))
        self._set_properties("collection", collection_name, current)

    def drop_collection_properties(
        self,
        collection_name: str,
        property_keys: Sequence[str] | None = None,
        **_: Any,
    ) -> None:
        if property_keys is None:
            self._drop_properties("collection", collection_name)
            return
        current = self._get_properties("collection", collection_name)
        for key in property_keys:
            current.pop(key, None)
        self._set_properties("collection", collection_name, current)

    def drop_collection(self, collection_name: str, *, if_exists: bool = True, **_: Any) -> None:
        resolved = self._aliases.get(collection_name, collection_name)
        clause = "IF EXISTS " if if_exists else ""
        self.execute(f"DROP TABLE {clause}{self._table(collection_name)} CASCADE")
        self._collection_meta.pop(collection_name, None)
        self._collection_meta.pop(resolved, None)
        for alias, target in list(self._aliases.items()):
            if alias == collection_name or target == resolved:
                self._aliases.pop(alias, None)
        try:
            self.execute(
                f"DELETE FROM {self._alias_table()} WHERE alias_name = %s OR collection_name = %s",
                (collection_name, resolved),
            )
        except Exception:
            pass
        try:
            self.execute(f"DELETE FROM {self._partition_table()} WHERE collection_name = %s", (resolved,))
        except Exception:
            pass
        try:
            self.execute(f"DELETE FROM {self._properties_table()} WHERE collection_name = %s", (resolved,))
        except Exception:
            pass

    def create_database(self, database_name: str | None = None, *, db_name: str | None = None, **_: Any) -> None:
        database_name = database_name or db_name
        if not database_name:
            raise VastbaseValidationError("database_name or db_name is required")
        self.execute(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(database_name)}")

    def drop_database(
        self,
        database_name: str | None = None,
        *,
        db_name: str | None = None,
        if_exists: bool = True,
        **_: Any,
    ) -> None:
        database_name = database_name or db_name
        if not database_name:
            raise VastbaseValidationError("database_name or db_name is required")
        clause = "IF EXISTS " if if_exists else ""
        self.execute(f"DROP SCHEMA {clause}{quote_ident(database_name)} CASCADE")

    def use_database(self, database_name: str | None = None, *, db_name: str | None = None, **_: Any) -> None:
        database_name = database_name or db_name
        if not database_name:
            raise VastbaseValidationError("database_name or db_name is required")
        self.schema = database_name
        self.execute(f"CREATE SCHEMA IF NOT EXISTS {quote_ident(database_name)}")
        self.execute(f"SET search_path TO {quote_ident(database_name)}, public")

    def using_database(self, database_name: str | None = None, *, db_name: str | None = None, **kwargs: Any) -> None:
        database_name = database_name or db_name
        if not database_name:
            raise VastbaseValidationError("database_name or db_name is required")
        self.use_database(database_name, **kwargs)

    def list_databases(self, **_: Any) -> list[str]:
        sql = """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name NOT LIKE 'pg_%'
              AND schema_name <> 'information_schema'
            ORDER BY schema_name
        """
        return [row[0] for row in self.execute(sql).fetchall()]

    def describe_database(self, database_name: str | None = None, *, db_name: str | None = None, **_: Any) -> dict[str, Any]:
        name = database_name or db_name or self.schema or "public"
        row = self.execute(
            """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name = %s
            """,
            (name,),
        ).fetchone()
        exists = bool(row and row[0])
        if not exists:
            raise VastbaseValidationError(f"database does not exist: {name!r}")
        return {"database_name": name, "schema_name": name, "properties": self._get_properties("database", name)}

    def create_alias(self, collection_name: str, alias: str, **_: Any) -> None:
        collection_name = self._aliases.get(collection_name, collection_name)
        self._ensure_alias_table()
        self.execute(f"DELETE FROM {self._alias_table()} WHERE alias_name = %s", (alias,))
        self.execute(
            f"INSERT INTO {self._alias_table()} (alias_name, collection_name) VALUES (%s, %s)",
            (alias, collection_name),
        )
        self._aliases[alias] = collection_name

    def alter_alias(self, collection_name: str, alias: str, **kwargs: Any) -> None:
        self.create_alias(collection_name, alias, **kwargs)

    def drop_alias(self, alias: str, **_: Any) -> None:
        self._ensure_alias_table()
        self.execute(f"DELETE FROM {self._alias_table()} WHERE alias_name = %s", (alias,))
        self._aliases.pop(alias, None)

    def list_aliases(
        self,
        collection_name: str | None = None,
        *,
        include_details: bool = False,
        with_details: bool | None = None,
        timeout: float | int | None = None,
        **_: Any,
    ) -> list[str] | list[dict[str, str]]:
        self._apply_timeout(timeout)
        self._ensure_alias_table()
        if collection_name:
            resolved = self._aliases.get(collection_name, collection_name)
            rows = self.execute(
                f"SELECT alias_name, collection_name FROM {self._alias_table()} "
                "WHERE collection_name = %s ORDER BY alias_name",
                (resolved,),
            ).fetchall()
        else:
            rows = self.execute(f"SELECT alias_name, collection_name FROM {self._alias_table()} ORDER BY alias_name").fetchall()
        details = [{"alias": row[0], "collection_name": row[1]} for row in rows]
        if include_details or with_details:
            return details
        return [item["alias"] for item in details]

    def describe_alias(self, alias: str, **_: Any) -> dict[str, str]:
        if alias in self._aliases:
            return {"alias": alias, "collection_name": self._aliases[alias]}
        self._ensure_alias_table()
        row = self.execute(f"SELECT collection_name FROM {self._alias_table()} WHERE alias_name = %s", (alias,)).fetchone()
        if not row or not row[0]:
            raise VastbaseValidationError(f"alias does not exist: {alias!r}")
        self._aliases[alias] = row[0]
        return {"alias": alias, "collection_name": row[0]}

    def load_aliases(self, **_: Any) -> dict[str, str]:
        aliases = self.list_aliases(include_details=True)
        self._aliases.update({item["alias"]: item["collection_name"] for item in aliases})
        return dict(self._aliases)

    def create_partition(self, collection_name: str, partition_name: str, **_: Any) -> None:
        collection_name = self._aliases.get(collection_name, collection_name)
        meta = self._collection_metadata(collection_name)
        if not meta.get("partition_field_name"):
            raise VastbaseFeatureError("partitions require create_collection(..., enable_partitions=True)")
        # Logical partitions are represented by a hidden partition column; creation is metadata-only.
        self.execute(
            f"CREATE TABLE IF NOT EXISTS {self._partition_table()} "
            "(collection_name TEXT NOT NULL, partition_name TEXT NOT NULL, PRIMARY KEY(collection_name, partition_name))"
        )
        self.execute(
            f"DELETE FROM {self._partition_table()} WHERE collection_name = %s AND partition_name = %s",
            (collection_name, partition_name),
        )
        self.execute(
            f"INSERT INTO {self._partition_table()} (collection_name, partition_name) VALUES (%s, %s)",
            (collection_name, partition_name),
        )

    def list_partitions(self, collection_name: str, **_: Any) -> list[str]:
        collection_name = self._aliases.get(collection_name, collection_name)
        meta = self._collection_metadata(collection_name)
        partition_field = meta.get("partition_field_name")
        if not partition_field:
            return []
        partitions: set[str] = set()
        try:
            rows = self.execute(
                f"SELECT partition_name FROM {self._partition_table()} WHERE collection_name = %s",
                (collection_name,),
            ).fetchall()
            partitions.update(row[0] for row in rows)
        except Exception:
            pass
        sql = f"SELECT DISTINCT {quote_ident(partition_field)} FROM {self._table(collection_name)} ORDER BY {quote_ident(partition_field)}"
        partitions.update(row[0] for row in self.execute(sql).fetchall())
        return sorted(partitions)

    def has_partition(self, collection_name: str, partition_name: str, **_: Any) -> bool:
        return partition_name in set(self.list_partitions(collection_name))

    def get_partition_stats(self, collection_name: str, partition_name: str, **_: Any) -> dict[str, Any]:
        collection_name = self._aliases.get(collection_name, collection_name)
        meta = self._collection_metadata(collection_name)
        partition_field = meta.get("partition_field_name")
        if not partition_field:
            raise VastbaseFeatureError("partitions require create_collection(..., enable_partitions=True)")
        sql = f"SELECT COUNT(*)::bigint FROM {self._table(collection_name)} WHERE {quote_ident(partition_field)} = %s"
        row = self.execute(sql, (partition_name,)).fetchone()
        count = int(row[0]) if row and row[0] is not None else 0
        return {
            "collection_name": collection_name,
            "partition_name": partition_name,
            "row_count": count,
            "num_entities": count,
        }

    def drop_partition(self, collection_name: str, partition_name: str, **_: Any) -> dict[str, int]:
        collection_name = self._aliases.get(collection_name, collection_name)
        meta = self._collection_metadata(collection_name)
        partition_field = meta.get("partition_field_name")
        if not partition_field:
            raise VastbaseFeatureError("partitions require create_collection(..., enable_partitions=True)")
        sql = f"DELETE FROM {self._table(collection_name)} WHERE {quote_ident(partition_field)} = %s"
        cur = self.execute(sql, (partition_name,))
        try:
            self.execute(
                f"DELETE FROM {self._partition_table()} WHERE collection_name = %s AND partition_name = %s",
                (collection_name, partition_name),
            )
        except Exception:
            pass
        return {"delete_count": cur.rowcount}

    def load_collection(self, collection_name: str, **_: Any) -> None:
        self.has_collection(collection_name)

    def release_collection(self, collection_name: str, **_: Any) -> None:
        self.has_collection(collection_name)

    def load_partitions(self, collection_name: str, partition_names: Sequence[str], **_: Any) -> None:
        missing = [name for name in partition_names if not self.has_partition(collection_name, name)]
        if missing:
            raise VastbaseValidationError(f"partition does not exist: {missing[0]!r}")

    def release_partitions(self, collection_name: str, partition_names: Sequence[str], **kwargs: Any) -> None:
        self.load_partitions(collection_name, partition_names, **kwargs)

    def insert(
        self,
        collection_name: str,
        data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        timeout: float | int | None = None,
        *,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
        embedding_function: Any | None = None,
        embedding_field_name: str = "text",
        **_: Any,
    ) -> dict[str, Any]:
        self._apply_timeout(timeout)
        raw_rows = self._embed_rows_for_write(
            collection_name,
            ensure_iterable_rows(data),
            vector_field_name=vector_field_name,
            embedding_field_name=embedding_field_name,
            embedding_function=embedding_function,
        )
        rows = self._prepare_rows_for_write(collection_name, raw_rows, partition_name=partition_name)
        if not rows:
            return {"insert_count": 0, "ids": []}
        vector_type = self._vector_type_for_field(collection_name, vector_field_name)
        self._require_vector_type(vector_type)
        columns = self._ordered_columns(
            rows,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
        )
        sql, params = self._build_insert_sql(
            collection_name,
            rows,
            columns,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            dimension=dimension,
            vector_type=vector_type,
            dynamic_field_name=self._collection_metadata(collection_name).get("dynamic_field_name"),
            upsert=False,
        )
        cur = self.execute(sql, params)
        ids = [row[0] for row in cur.fetchall()]
        return {"insert_count": len(ids), "ids": ids, "primary_keys": ids}

    def upsert(
        self,
        collection_name: str,
        data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        timeout: float | int | None = None,
        *,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
        partial_update: bool = False,
        embedding_function: Any | None = None,
        embedding_field_name: str = "text",
        **_: Any,
    ) -> dict[str, Any]:
        self._apply_timeout(timeout)
        raw_rows = self._embed_rows_for_write(
            collection_name,
            ensure_iterable_rows(data),
            vector_field_name=vector_field_name,
            embedding_field_name=embedding_field_name,
            embedding_function=embedding_function,
        )
        rows = self._prepare_rows_for_write(collection_name, raw_rows, partition_name=partition_name)
        if not rows:
            return {"upsert_count": 0, "ids": [], "primary_keys": []}
        if any(primary_field_name not in row for row in rows):
            raise VastbaseValidationError("upsert requires primary key values")
        vector_type = self._vector_type_for_field(collection_name, vector_field_name)
        self._require_vector_type(vector_type)
        columns = self._ordered_columns(
            rows,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            require_vector=not partial_update,
        )
        sql, params = self._build_insert_sql(
            collection_name,
            rows,
            columns,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            dimension=dimension,
            vector_type=vector_type,
            dynamic_field_name=self._collection_metadata(collection_name).get("dynamic_field_name"),
            upsert=True,
            partial_update=partial_update,
        )
        self.execute(sql, params)
        ids = [row[primary_field_name] for row in rows]
        return {"upsert_count": len(ids), "ids": ids, "primary_keys": ids}

    def search(
        self,
        collection_name: str,
        data: Sequence[Any],
        filter: str | None = None,
        limit: int = 10,
        output_fields: Sequence[str] | None = None,
        search_params: Mapping[str, Any] | None = None,
        timeout: float | int | None = None,
        *,
        anns_field: str = "vector",
        vector_field_name: str | None = None,
        primary_field_name: str = "id",
        metric_type: str = "COSINE",
        dimension: int | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        group_by_field: str | None = None,
        group_size: int = 1,
        highlighter: Any | None = None,
        embedding_function: Any | None = None,
        query_texts: Sequence[str] | None = None,
        ranker: Any | None = None,
        rerank_function: Any | None = None,
        rerank_field_name: str = "text",
        rerank_top_k: int | None = None,
        **_: Any,
    ) -> list[list[dict[str, Any]]]:
        self._apply_timeout(timeout)
        field = vector_field_name or anns_field
        if limit < 1:
            raise VastbaseValidationError("limit must be positive")
        if group_size < 1:
            raise VastbaseValidationError("group_size must be positive")
        self._apply_search_params(search_params)
        results: list[list[dict[str, Any]]] = []
        operator = metric_operator(metric_type)
        vector_type = self._vector_type_for_field(collection_name, field)
        self._require_vector_type(vector_type)
        out_sql, out_params = self._search_output_fields(collection_name, output_fields)
        resolved_partition_names = self._merge_partition_names(partition_name, partition_names)
        where, where_params = self._where_clause(collection_name, filter=filter, partition_names=resolved_partition_names)
        query_vectors, embedded_query_texts = self._query_vectors(
            collection_name,
            data,
            vector_field_name=field,
            embedding_function=embedding_function,
            query_texts=query_texts,
        )
        model_reranker = self._coerce_rerank_function(rerank_function or ranker or self.rerank_function)
        ranker_query_texts = list(query_texts or self._ranker_queries(rerank_function or ranker) or embedded_query_texts or [])
        for query_index, query_vector in enumerate(query_vectors):
            literal = vector_literal(query_vector, dimension=dimension, vector_type=vector_type)
            range_clause, range_params = self._search_range_clause(field, metric_type, literal, search_params, vector_type=vector_type)
            effective_where = self._combine_where_clauses(where, range_clause)
            effective_params = (*where_params, *range_params)
            effective_sql, params = self._build_search_sql(
                collection_name,
                primary_field_name=primary_field_name,
                vector_field_name=field,
                operator=operator,
                output_sql=out_sql,
                query_literal=literal,
                vector_type=vector_type,
                output_params=out_params,
                where_sql=effective_where,
                where_params=effective_params,
                limit=limit,
                group_by_field=group_by_field,
                group_size=group_size,
            )
            cur = self.execute(effective_sql, params)
            hits = self._format_search_rows(cur, output_fields)
            highlighter_query = (
                ranker_query_texts[query_index]
                if query_index < len(ranker_query_texts)
                else self._highlighter_query_text(highlighter)
            )
            hits = self._apply_highlighter(
                hits,
                highlighter,
                query_text=highlighter_query,
                output_fields=output_fields,
            )
            if model_reranker is not None:
                query_text = ranker_query_texts[query_index] if query_index < len(ranker_query_texts) else None
                hits = self._rerank_hits(
                    hits,
                    query_text=query_text,
                    rerank_function=model_reranker,
                    field_name=rerank_field_name,
                    top_k=rerank_top_k or limit,
                )
            results.append(hits)
        return results

    def text_search(
        self,
        collection_name: str,
        query_text: str,
        *,
        field_name: str | None = None,
        field_names: Sequence[str] | None = None,
        primary_field_name: str = "id",
        output_fields: Sequence[str] | None = None,
        limit: int = 10,
        filter: str | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        boost: float | None = None,
        minimum_should_match: str | int | None = None,
        highlight_fields: Sequence[str] | None = None,
        highlight_pre_tag: str = "<mark>",
        highlight_post_tag: str = "</mark>",
        **_: Any,
    ) -> list[dict[str, Any]]:
        if not isinstance(query_text, str) or not query_text.strip():
            raise VastbaseValidationError("query_text must be a non-empty string")
        if limit < 1:
            raise VastbaseValidationError("limit must be positive")
        fields = list(field_names or ([field_name] if field_name else ["text"]))
        if not fields:
            raise VastbaseValidationError("text_search requires at least one field")
        query_literal = self._fulltext_query_literal(
            query_text,
            boost=boost,
            minimum_should_match=minimum_should_match,
        )
        text_clauses = [f"{quote_ident(field)} @~@ %s" for field in fields]
        text_clause = " AND ".join(text_clauses)
        text_params: tuple[Any, ...] = tuple(query_literal for _ in fields)
        out_sql, out_params = self._search_output_fields(collection_name, output_fields)
        where, where_params = self._where_clause(
            collection_name,
            filter=filter,
            partition_names=self._merge_partition_names(partition_name, partition_names),
        )
        effective_where = self._combine_where_clauses(where, text_clause)
        sql = (
            f"SELECT {quote_ident(primary_field_name)} AS id, bm25_score() AS score"
            f"{out_sql} FROM {self._table(collection_name)}{effective_where} "
            "ORDER BY score DESC NULLS LAST LIMIT %s"
        )
        params = (*out_params, *where_params, *text_params, limit)
        hits = self._format_text_search_rows(
            self.execute(sql, params),
            output_fields,
            highlight_fields=highlight_fields,
            query_text=query_text,
            pre_tag=highlight_pre_tag,
            post_tag=highlight_post_tag,
        )
        return hits

    def hybrid_text_search(
        self,
        collection_name: str,
        *,
        data: Sequence[Sequence[float]] | Sequence[float],
        query_text: str,
        text_field_name: str = "text",
        anns_field: str = "vector",
        metric_type: str = "COSINE",
        limit: int = 10,
        candidate_limit: int | None = None,
        output_fields: Sequence[str] | None = None,
        filter: str | None = None,
        search_params: Mapping[str, Any] | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        ranker: Any | None = "rrf",
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
        highlight_fields: Sequence[str] | None = None,
        **_: Any,
    ) -> list[list[dict[str, Any]]]:
        if limit < 1:
            raise VastbaseValidationError("limit must be positive")
        candidate_limit = candidate_limit or max(limit, 20)
        ranker_spec = self._parse_ranker(ranker, request_count=2, default_rrf_k=rrf_k)
        query_vector = self._single_query_vector(data) if data and isinstance(data[0], (int, float)) else data  # type: ignore[index]
        vector_hits = self.search(
            collection_name,
            data=[query_vector] if query_vector and isinstance(query_vector[0], (int, float)) else query_vector,  # type: ignore[index]
            anns_field=anns_field,
            metric_type=metric_type,
            limit=candidate_limit,
            output_fields=output_fields,
            filter=filter,
            search_params=search_params,
            partition_name=partition_name,
            partition_names=partition_names,
        )[0]
        text_hits = self.text_search(
            collection_name,
            query_text,
            field_name=text_field_name,
            output_fields=output_fields,
            limit=candidate_limit,
            filter=filter,
            partition_name=partition_name,
            partition_names=partition_names,
            highlight_fields=highlight_fields,
        )
        scores: dict[Any, float] = {}
        entities: dict[Any, dict[str, Any]] = {}
        for source_index, (hits, explicit_weight) in enumerate(((vector_hits, vector_weight), (text_hits, text_weight))):
            weight = ranker_spec.weights[source_index] if source_index < len(ranker_spec.weights) else explicit_weight
            if ranker_spec.mode == "rrf":
                weight = explicit_weight if ranker == "rrf" else weight
            for rank, hit in enumerate(hits, start=1):
                item_id = hit["id"]
                scores[item_id] = scores.get(item_id, 0.0) + float(weight) / (ranker_spec.rrf_k + rank)
                entities.setdefault(item_id, {}).update(hit.get("entity", {}))
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [[{"id": item_id, "score": score, "entity": entities.get(item_id, {})} for item_id, score in ranked]]

    def search_iterator(
        self,
        collection_name: str,
        data: Sequence[Any],
        *,
        batch_size: int = 1000,
        filter: str = "",
        limit: int = 10,
        output_fields: Sequence[str] | None = None,
        search_params: Mapping[str, Any] | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        anns_field: str | None = None,
        round_decimal: int = -1,
        **kwargs: Any,
    ) -> _BatchIterator:
        if limit < 0:
            raise VastbaseValidationError("limit must be non-negative")
        if round_decimal < -1:
            raise VastbaseValidationError("round_decimal must be -1 or greater")
        query_vector = self._single_query_vector(data)
        field = kwargs.get("vector_field_name") or anns_field or "vector"
        group_by_field = kwargs.get("group_by_field")
        group_size = int(kwargs.get("group_size", 1) or 1)
        if group_size < 1:
            raise VastbaseValidationError("group_size must be positive")
        metric_type = kwargs.get("metric_type")
        if metric_type is None and isinstance(search_params, Mapping):
            metric_type = search_params.get("metric_type")
        metric_type = metric_type or "COSINE"
        dimension = kwargs.get("dimension")
        offset = int(kwargs.get("offset", 0) or 0)
        vector_type = self._vector_type_for_field(collection_name, field)
        self._require_vector_type(vector_type)

        def fetch_batch(batch_offset: int, size: int) -> list[dict[str, Any]]:
            self._apply_search_params(search_params)
            operator = metric_operator(metric_type)
            out_sql, out_params = self._search_output_fields(collection_name, output_fields)
            where, where_params = self._where_clause(
                collection_name,
                filter=filter or None,
                partition_names=self._merge_partition_names(partition_name, partition_names),
            )
            literal = vector_literal(query_vector, dimension=dimension, vector_type=vector_type)
            range_clause, range_params = self._search_range_clause(field, metric_type, literal, search_params, vector_type=vector_type)
            effective_where = self._combine_where_clauses(where, range_clause)
            effective_params = (*where_params, *range_params)
            sql, params = self._build_search_sql(
                collection_name,
                primary_field_name=kwargs.get("primary_field_name", "id"),
                vector_field_name=field,
                operator=operator,
                output_sql=out_sql,
                query_literal=literal,
                vector_type=vector_type,
                output_params=out_params,
                where_sql=effective_where,
                where_params=effective_params,
                limit=size,
                offset=batch_offset,
                group_by_field=group_by_field,
                group_size=group_size,
            )
            hits = self._format_search_rows(
                self.execute(sql, params),
                output_fields,
            )
            if round_decimal >= 0:
                for hit in hits:
                    hit["distance"] = round(hit["distance"], round_decimal)
            return hits

        return _BatchIterator(fetch_batch, batch_size=batch_size, limit=limit, offset=offset)

    def query(
        self,
        collection_name: str,
        filter: str | None = None,
        output_fields: Sequence[str] | None = None,
        timeout: float | int | None = None,
        *,
        limit: int | None = None,
        offset: int | None = None,
        ids: Sequence[Any] | Any | None = None,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        _params: Sequence[Any] | None = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        self._apply_timeout(timeout)
        select, select_params = self._select_fields(collection_name, output_fields)
        sql = f"SELECT {select} FROM {self._table(collection_name)}"
        resolved_partition_names = self._merge_partition_names(partition_name, partition_names)
        id_values = self._normalize_ids(ids)
        if filter or resolved_partition_names or id_values is not None:
            where, where_params = self._where_clause(collection_name, filter=filter, partition_names=resolved_partition_names)
            if id_values is not None:
                if not id_values:
                    return []
                id_placeholders = ", ".join(["%s"] * len(id_values))
                id_clause = f"{quote_ident(primary_field_name)} IN ({id_placeholders})"
                if where:
                    where = self._combine_where_clauses(where, id_clause)
                else:
                    where = f"WHERE {id_clause}"
                where_params = where_params + tuple(id_values)
            sql += where
            params = select_params + where_params
        else:
            params = select_params + tuple(_params or ())
        if limit is not None:
            sql += " LIMIT %s"
        if offset is not None:
            sql += " OFFSET %s"
        params = params + tuple(value for value in (limit, offset) if value is not None)
        return self._rows_as_dicts(self.execute(sql, params))

    def query_iterator(
        self,
        collection_name: str,
        *,
        batch_size: int = 1000,
        limit: int | None = None,
        filter: str = "",
        output_fields: Sequence[str] | None = None,
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> _BatchIterator:
        offset = int(kwargs.get("offset", 0) or 0)

        def fetch_batch(batch_offset: int, size: int) -> list[dict[str, Any]]:
            return self.query(
                collection_name,
                filter=filter or None,
                output_fields=output_fields,
                limit=size,
                offset=batch_offset,
                partition_name=partition_name,
                partition_names=partition_names,
            )

        return _BatchIterator(fetch_batch, batch_size=batch_size, limit=limit, offset=offset)

    def get(
        self,
        collection_name: str,
        ids: Sequence[Any] | Any,
        output_fields: Sequence[str] | None = None,
        timeout: float | int | None = None,
        *,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        **_: Any,
    ) -> list[dict[str, Any]]:
        self._apply_timeout(timeout)
        ids = self._normalize_ids(ids) or []
        if not ids:
            return []
        placeholders = ", ".join(["%s"] * len(ids))
        requested_primary = output_fields is None or "*" in output_fields or primary_field_name in output_fields
        select_fields = output_fields
        if output_fields and "*" not in output_fields and primary_field_name not in output_fields:
            select_fields = [primary_field_name, *output_fields]
        select, select_params = self._select_fields(collection_name, select_fields)
        sql = (
            f"SELECT {select} FROM {self._table(collection_name)} "
            f"WHERE {quote_ident(primary_field_name)} IN ({placeholders})"
        )
        params = select_params + tuple(ids)
        resolved_partition_names = self._merge_partition_names(partition_name, partition_names)
        if resolved_partition_names:
            where, where_params = self._where_clause(
                collection_name,
                filter=None,
                partition_names=resolved_partition_names,
                include_where=False,
            )
            sql += f" AND ({where})"
            params += where_params
        rows = self._rows_as_dicts(self.execute(sql, params))
        order = {item_id: index for index, item_id in enumerate(ids)}
        rows.sort(key=lambda row: order.get(row.get(primary_field_name), len(order)))
        if not requested_primary:
            for row in rows:
                row.pop(primary_field_name, None)
        return rows

    def delete(
        self,
        collection_name: str,
        ids: Sequence[Any] | Any | None = None,
        timeout: float | int | None = None,
        *,
        filter: str | None = None,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: Sequence[str] | None = None,
        **_: Any,
    ) -> dict[str, int]:
        self._apply_timeout(timeout)
        resolved_partition_names = self._merge_partition_names(partition_name, partition_names)
        id_values = self._normalize_ids(ids)
        if not id_values and not filter and not resolved_partition_names:
            raise VastbaseValidationError("delete requires ids or filter")
        params: list[Any] = []
        clauses: list[str] = []
        if id_values:
            placeholders = ", ".join(["%s"] * len(id_values))
            clauses.append(f"{quote_ident(primary_field_name)} IN ({placeholders})")
            params.extend(id_values)
        if filter or resolved_partition_names:
            where, where_params = self._where_clause(
                collection_name,
                filter=filter,
                partition_names=resolved_partition_names,
                include_where=False,
            )
            if where:
                clauses.append(f"({where})")
                params.extend(where_params)
        sql = f"DELETE FROM {self._table(collection_name)} WHERE {' AND '.join(clauses)}"
        cur = self.execute(sql, tuple(params))
        return {"delete_count": cur.rowcount}

    def bulk_insert(
        self,
        collection_name: str,
        data: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = 1000,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if batch_size < 1:
            raise VastbaseValidationError("batch_size must be positive")
        rows = list(data)
        ids: list[Any] = []
        for start in range(0, len(rows), batch_size):
            result = self.insert(collection_name, rows[start : start + batch_size], **kwargs)
            ids.extend(result["ids"])
        return {"insert_count": len(ids), "ids": ids, "primary_keys": ids}

    def copy_insert(
        self,
        collection_name: str,
        data: Sequence[Mapping[str, Any]],
        *,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
        embedding_function: Any | None = None,
        embedding_field_name: str = "text",
        **_: Any,
    ) -> dict[str, Any]:
        raw_rows = self._embed_rows_for_write(
            collection_name,
            ensure_iterable_rows(data),
            vector_field_name=vector_field_name,
            embedding_field_name=embedding_field_name,
            embedding_function=embedding_function,
        )
        rows = self._prepare_rows_for_write(collection_name, raw_rows, partition_name=partition_name)
        if not rows:
            return {"insert_count": 0, "ids": [], "primary_keys": []}
        vector_type = self._vector_type_for_field(collection_name, vector_field_name)
        self._require_vector_type(vector_type)
        meta = self._collection_metadata(collection_name)
        dynamic_field_name = meta.get("dynamic_field_name")
        columns = self._ordered_columns(
            rows,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
        )
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        for row in rows:
            writer.writerow(
                [
                    self._copy_value(
                        row.get(column),
                        column=column,
                        vector_field_name=vector_field_name,
                        dimension=dimension,
                        vector_type=vector_type,
                        dynamic_field_name=dynamic_field_name,
                    )
                    for column in columns
                ]
            )
        buffer.seek(0)
        column_sql = ", ".join(quote_ident(column) for column in columns)
        sql = f"COPY {self._table(collection_name)} ({column_sql}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
        cur = self.cursor()
        if not hasattr(cur, "copy_expert"):
            raise VastbaseFeatureError("copy_insert requires a psycopg2-compatible cursor with copy_expert()")
        try:
            cur.copy_expert(sql, buffer)
        except Exception:
            if hasattr(self._conn, "rollback"):
                self._conn.rollback()
            raise
        ids = [row[primary_field_name] for row in rows if primary_field_name in row]
        return {"insert_count": len(rows), "ids": ids, "primary_keys": ids}

    def hybrid_search(
        self,
        collection_name: str,
        requests: Sequence[Any] | None = None,
        ranker: Any | None = "rrf",
        limit: int = 10,
        output_fields: Sequence[str] | None = None,
        timeout: float | int | None = None,
        *,
        reqs: Sequence[Any] | None = None,
        filter: str | None = None,
        rrf_k: int = 60,
        **_: Any,
    ) -> list[list[dict[str, Any]]]:
        self._apply_timeout(timeout)
        if limit < 1:
            raise VastbaseValidationError("limit must be positive")
        requests = requests if requests is not None else reqs
        if not requests:
            return [[]]
        ranker_spec = self._parse_ranker(ranker, request_count=len(requests), default_rrf_k=rrf_k)
        scores: dict[Any, float] = {}
        entities: dict[Any, dict[str, Any]] = {}
        for request_index, request in enumerate(requests):
            weight = self._request_weight(request, request_index, ranker_spec)
            request_limit = int(self._request_value(request, "limit", max(limit, 10)))
            request_filter = (
                self._request_value(request, "filter", None)
                or self._request_value(request, "expr", None)
                or filter
            )
            data = self._request_value(request, "data", None)
            vector = self._request_value(request, "vector", None)
            query_text = (
                self._request_value(request, "query_text", None)
                or self._request_value(request, "text", None)
                or self._request_value(request, "query", None)
            )
            if data is None and vector is not None:
                data = [vector]
            if data:
                search_params = (
                    self._request_value(request, "search_params", None)
                    or self._request_value(request, "param", None)
                    or self._request_value(request, "params", None)
                )
                hits = self.search(
                    collection_name,
                    data=data,
                    anns_field=self._request_value(request, "anns_field", "vector"),
                    vector_field_name=self._request_value(request, "vector_field_name", None),
                    metric_type=self._request_value(request, "metric_type", "COSINE"),
                    limit=request_limit,
                    output_fields=output_fields,
                    filter=request_filter,
                    search_params=search_params,
                    partition_names=self._merge_partition_names(
                        self._request_value(request, "partition_name", None),
                        self._request_value(request, "partition_names", None),
                    ),
                )[0]
            elif query_text:
                hits = self.text_search(
                    collection_name,
                    str(query_text),
                    field_name=self._request_value(request, "field_name", None)
                    or self._request_value(request, "text_field_name", "text"),
                    field_names=self._request_value(request, "field_names", None),
                    limit=request_limit,
                    output_fields=output_fields,
                    filter=request_filter,
                    partition_names=self._merge_partition_names(
                        self._request_value(request, "partition_name", None),
                        self._request_value(request, "partition_names", None),
                    ),
                    highlight_fields=self._request_value(request, "highlight_fields", None),
                )
            else:
                raise VastbaseValidationError("hybrid search requests require data, vector, or query_text")
            for rank, hit in enumerate(hits, start=1):
                scores[hit["id"]] = scores.get(hit["id"], 0.0) + weight / (ranker_spec.rrf_k + rank)
                entities.setdefault(hit["id"], {}).update(hit.get("entity", {}))
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [[{"id": item_id, "score": score, "entity": entities.get(item_id, {})} for item_id, score in ranked]]

    def get_load_state(self, collection_name: str, **_: Any) -> dict[str, str]:
        self.has_collection(collection_name)
        return {"state": "Loaded"}

    def get_loading_progress(self, collection_name: str, **_: Any) -> dict[str, int]:
        self.has_collection(collection_name)
        return {"loading_progress": 100}

    def create_function(self, function: Any | None = None, *args: Any, **kwargs: Any) -> Any:
        if function is None:
            function = Function(*args, **kwargs)
        elif isinstance(function, Mapping):
            function = Function(**function)
        name = getattr(function, "name", None)
        if not name:
            raise VastbaseValidationError("function name is required")
        self._functions[str(name)] = function
        return function

    def list_functions(self, *args: Any, **kwargs: Any) -> list[Any]:
        return list(self._functions.values())

    def drop_function(self, function_name: str, *args: Any, **kwargs: Any) -> None:
        self._functions.pop(function_name, None)

    def create_user(
        self,
        user_name: str | None = None,
        password: str | None = None,
        *,
        user: str | None = None,
        **_: Any,
    ) -> None:
        principal = self._principal_name(user_name or user, "user_name")
        if password is None:
            self.execute(f"CREATE USER {quote_ident(principal)}")
            return
        self.execute(f"CREATE USER {quote_ident(principal)} WITH PASSWORD %s", (password,))

    def drop_user(
        self,
        user_name: str | None = None,
        *,
        user: str | None = None,
        if_exists: bool = True,
        **_: Any,
    ) -> None:
        principal = self._principal_name(user_name or user, "user_name")
        clause = "IF EXISTS " if if_exists else ""
        self.execute(f"DROP USER {clause}{quote_ident(principal)}")

    def update_password(
        self,
        user_name: str | None = None,
        old_password: str | None = None,
        new_password: str | None = None,
        *,
        user: str | None = None,
        password: str | None = None,
        **_: Any,
    ) -> None:
        del old_password
        principal = self._principal_name(user_name or user, "user_name")
        resolved_password = new_password if new_password is not None else password
        if resolved_password is None:
            raise VastbaseValidationError("new_password is required")
        self.execute(f"ALTER USER {quote_ident(principal)} WITH PASSWORD %s", (resolved_password,))

    def reset_password(
        self,
        user: str | None = None,
        new_password: str | None = None,
        **kwargs: Any,
    ) -> None:
        user_name = kwargs.pop("user_name", None) or user
        self.update_password(user_name=user_name, new_password=new_password, **kwargs)

    def list_users(self, **_: Any) -> list[str]:
        sql = "SELECT rolname FROM pg_roles WHERE rolcanlogin ORDER BY rolname"
        return [row[0] for row in self.execute(sql).fetchall()]

    def create_role(self, role_name: str, **_: Any) -> None:
        self.execute(f"CREATE ROLE {quote_ident(role_name)}")

    def drop_role(self, role_name: str, *, if_exists: bool = True, **_: Any) -> None:
        clause = "IF EXISTS " if if_exists else ""
        self.execute(f"DROP ROLE {clause}{quote_ident(role_name)}")

    def list_roles(self, **_: Any) -> list[str]:
        sql = "SELECT rolname FROM pg_roles WHERE NOT rolcanlogin ORDER BY rolname"
        return [row[0] for row in self.execute(sql).fetchall()]

    def grant_role(self, role_name: str, user_name: str, **_: Any) -> None:
        self.execute(f"GRANT {quote_ident(role_name)} TO {quote_ident(user_name)}")

    def revoke_role(self, role_name: str, user_name: str, **_: Any) -> None:
        self.execute(f"REVOKE {quote_ident(role_name)} FROM {quote_ident(user_name)}")

    def grant_privilege(
        self,
        role_name: str,
        object_type: str,
        privilege: str,
        object_name: str,
        **_: Any,
    ) -> None:
        privilege_sql = self._privilege_sql(privilege)
        target_sql = self._privilege_target_sql(object_type, object_name)
        self.execute(f"GRANT {privilege_sql} {target_sql} TO {quote_ident(role_name)}")

    def revoke_privilege(
        self,
        role_name: str,
        object_type: str,
        privilege: str,
        object_name: str,
        **_: Any,
    ) -> None:
        privilege_sql = self._privilege_sql(privilege)
        target_sql = self._privilege_target_sql(object_type, object_name)
        self.execute(f"REVOKE {privilege_sql} {target_sql} FROM {quote_ident(role_name)}")

    def grant(self, privilege: str, object_type: str, object_name: str, user: str, **kwargs: Any) -> None:
        self.grant_privilege(user, object_type, privilege, object_name, **kwargs)

    def revoke(self, privilege: str, object_type: str, object_name: str, user: str, **kwargs: Any) -> None:
        self.revoke_privilege(user, object_type, privilege, object_name, **kwargs)

    def grant_privilege_v2(self, role_name: str, privilege: str, collection_name: str, **kwargs: Any) -> None:
        object_type = kwargs.pop("object_type", "COLLECTION")
        self.grant_privilege(role_name, object_type, privilege, collection_name, **kwargs)

    def revoke_privilege_v2(self, role_name: str, privilege: str, collection_name: str, **kwargs: Any) -> None:
        object_type = kwargs.pop("object_type", "COLLECTION")
        self.revoke_privilege(role_name, object_type, privilege, collection_name, **kwargs)

    def _principal_name(self, value: str | None, field_name: str) -> str:
        if not isinstance(value, str) or not value:
            raise VastbaseValidationError(f"{field_name} is required")
        return value

    def _privilege_sql(self, privilege: str) -> str:
        normalized = str(privilege).replace("_", " ").upper()
        if normalized == "ALL":
            normalized = "ALL PRIVILEGES"
        if normalized not in SQL_PRIVILEGES:
            supported = ", ".join(sorted(SQL_PRIVILEGES))
            raise VastbaseValidationError(f"unsupported privilege {privilege!r}; supported: {supported}")
        return normalized

    def _privilege_target_sql(self, object_type: str, object_name: str) -> str:
        normalized = str(object_type).replace("_", " ").upper()
        if normalized in {"COLLECTION", "TABLE"}:
            return f"ON TABLE {self._table(object_name)}"
        if normalized == "DATABASE":
            return f"ON DATABASE {quote_ident(object_name)}"
        if normalized == "SCHEMA":
            return f"ON SCHEMA {quote_ident(object_name)}"
        if normalized == "FUNCTION":
            return f"ON FUNCTION {quote_ident(object_name)}"
        raise VastbaseValidationError(f"unsupported object_type {object_type!r}")

    def _table(self, collection_name: str) -> str:
        collection_name = self._aliases.get(collection_name, collection_name)
        if self.schema and "." not in collection_name:
            return f"{quote_ident(self.schema)}.{quote_ident(collection_name)}"
        return quote_ident(collection_name)

    def _collection_table_name(self, collection_name: str) -> str:
        resolved = self._aliases.get(collection_name, collection_name)
        return resolved.split(".")[-1]

    def _qualified_table_name(self, collection_name: str) -> str:
        resolved = self._aliases.get(collection_name, collection_name)
        if "." in resolved:
            return resolved
        return f"{self.schema or 'public'}.{resolved}"

    def _index_identifier(self, index_name: str) -> str:
        if "." in index_name:
            return quote_ident(index_name)
        if self.schema:
            return f"{quote_ident(self.schema)}.{quote_ident(index_name)}"
        return quote_ident(index_name)

    def _alias_table(self) -> str:
        table = "__vastbase_g100_aliases"
        if self.schema:
            return f"{quote_ident(self.schema)}.{quote_ident(table)}"
        return quote_ident(table)

    def _partition_table(self) -> str:
        table = "__vastbase_g100_partitions"
        if self.schema:
            return f"{quote_ident(self.schema)}.{quote_ident(table)}"
        return quote_ident(table)

    def _properties_table(self) -> str:
        table = "__vastbase_g100_properties"
        if self.schema:
            return f"{quote_ident(self.schema)}.{quote_ident(table)}"
        return quote_ident(table)

    def _ensure_alias_table(self) -> None:
        self.execute(
            f"CREATE TABLE IF NOT EXISTS {self._alias_table()} "
            "(alias_name TEXT PRIMARY KEY, collection_name TEXT NOT NULL)"
        )

    def _ensure_properties_table(self) -> None:
        self.execute(
            f"CREATE TABLE IF NOT EXISTS {self._properties_table()} "
            "(object_type TEXT NOT NULL, object_name TEXT NOT NULL, collection_name TEXT NOT NULL DEFAULT '', "
            "properties JSONB NOT NULL DEFAULT '{}'::jsonb, PRIMARY KEY(object_type, object_name))"
        )

    def _get_properties(self, object_type: str, object_name: str) -> dict[str, Any]:
        try:
            self._ensure_properties_table()
            row = self.execute(
                f"SELECT properties FROM {self._properties_table()} WHERE object_type = %s AND object_name = %s",
                (object_type, object_name),
            ).fetchone()
        except Exception:
            return {}
        if not row or not row[0]:
            return {}
        if isinstance(row[0], Mapping):
            return dict(row[0])
        try:
            return dict(json.loads(row[0]))
        except Exception:
            return {}

    def _set_properties(self, object_type: str, object_name: str, properties: Mapping[str, Any]) -> None:
        self._ensure_properties_table()
        collection_name = object_name if object_type == "collection" else ""
        payload = json.dumps(dict(properties), ensure_ascii=False, separators=(",", ":"))
        self.execute(
            f"INSERT INTO {self._properties_table()} (object_type, object_name, collection_name, properties) "
            "VALUES (%s, %s, %s, %s::jsonb) "
            "ON CONFLICT (object_type, object_name) DO UPDATE SET "
            "collection_name = EXCLUDED.collection_name, properties = EXCLUDED.properties",
            (object_type, object_name, collection_name, payload),
        )

    def _drop_properties(self, object_type: str, object_name: str) -> None:
        self._ensure_properties_table()
        self.execute(
            f"DELETE FROM {self._properties_table()} WHERE object_type = %s AND object_name = %s",
            (object_type, object_name),
        )

    def _collection_metadata(self, collection_name: str) -> dict[str, Any]:
        resolved = self._aliases.get(collection_name, collection_name)
        if resolved in self._collection_meta:
            return self._collection_meta[resolved]
        if collection_name in self._collection_meta:
            return self._collection_meta[collection_name]
        schema_sql = "%s" if self.schema else "current_schema()"
        params: tuple[Any, ...] = (self.schema, resolved) if self.schema else (resolved,)
        sql = f"""
            SELECT column_name, udt_name
            FROM information_schema.columns
            WHERE table_schema = {schema_sql}
              AND table_name = %s
        """
        try:
            rows = self.execute(sql, params).fetchall()
        except Exception:
            rows = []
        fields = {row[0] for row in rows}
        vector_types: dict[str, str] = {}
        for row in rows:
            if len(row) < 2:
                continue
            try:
                vector_types[row[0]] = normalize_vector_sql_type(row[1])
            except VastbaseValidationError:
                continue
        meta = {
            "fields": fields,
            "dynamic_field_name": "$meta" if "$meta" in fields else None,
            "partition_field_name": "_partition" if "_partition" in fields else None,
            "functions": [],
            "vector_types": vector_types,
            "vector_dimensions": {},
        }
        self._collection_meta[resolved] = meta
        return meta

    def _vector_type_for_field(self, collection_name: str, field_name: str) -> str:
        vector_types = self._collection_metadata(collection_name).get("vector_types") or {}
        return normalize_vector_sql_type(vector_types.get(field_name, "floatvector"))

    def _prepare_rows_for_write(
        self,
        collection_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        partition_name: str | None = None,
    ) -> list[Mapping[str, Any]]:
        meta = self._collection_metadata(collection_name)
        dynamic_field = meta.get("dynamic_field_name")
        partition_field = meta.get("partition_field_name")
        static_fields = set(meta.get("fields") or ())
        if partition_name and not partition_field:
            raise VastbaseFeatureError("partition_name requires create_collection(..., enable_partitions=True)")
        prepared: list[Mapping[str, Any]] = []
        for row in rows:
            item = dict(row)
            if partition_name and partition_field:
                item.setdefault(partition_field, partition_name)
            if dynamic_field:
                dynamic_value = item.get(dynamic_field, {})
                if dynamic_value is None:
                    dynamic_value = {}
                if not isinstance(dynamic_value, Mapping):
                    raise VastbaseValidationError("dynamic field value must be a mapping")
                dynamic: dict[str, Any] = dict(dynamic_value)
                normalized: dict[str, Any] = {}
                for key, value in item.items():
                    if key == dynamic_field:
                        continue
                    if key in static_fields:
                        normalized[key] = value
                    else:
                        dynamic[key] = value
                if dynamic:
                    normalized[dynamic_field] = dynamic
                prepared.append(normalized)
            else:
                prepared.append(item)
        return prepared

    def _where_clause(
        self,
        collection_name: str,
        *,
        filter: str | None,
        partition_names: Sequence[str] | None = None,
        include_where: bool = True,
    ) -> tuple[str, tuple[Any, ...]]:
        meta = self._collection_metadata(collection_name)
        clauses: list[str] = []
        params: list[Any] = []
        if filter:
            filter_sql, filter_params = compile_filter(
                filter,
                static_fields=meta.get("fields"),
                dynamic_field_name=meta.get("dynamic_field_name"),
            )
            clauses.append(filter_sql)
            params.extend(filter_params)
        if partition_names:
            partition_field = meta.get("partition_field_name")
            if not partition_field:
                raise VastbaseFeatureError("partition_names requires create_collection(..., enable_partitions=True)")
            placeholders = ", ".join(["%s"] * len(partition_names))
            clauses.append(f"{quote_ident(partition_field)} IN ({placeholders})")
            params.extend(partition_names)
        if not clauses:
            return "", ()
        prefix = " WHERE " if include_where else ""
        return prefix + " AND ".join(f"({clause})" for clause in clauses), tuple(params)

    def _combine_where_clauses(self, where: str, extra_clause: str) -> str:
        if not extra_clause:
            return where
        if not where:
            return f" WHERE ({extra_clause})"
        return f"{where} AND ({extra_clause})"

    def _build_search_sql(
        self,
        collection_name: str,
        *,
        primary_field_name: str,
        vector_field_name: str,
        operator: str,
        output_sql: str,
        query_literal: str,
        vector_type: str = "floatvector",
        output_params: Sequence[Any],
        where_sql: str,
        where_params: Sequence[Any],
        limit: int,
        offset: int | None = None,
        group_by_field: str | None = None,
        group_size: int = 1,
    ) -> tuple[str, tuple[Any, ...]]:
        cast_type = normalize_vector_sql_type(vector_type)
        distance_expr = f"{quote_ident(vector_field_name)} {operator} %s::{cast_type}"
        if group_by_field:
            inner_sql = (
                f"SELECT {quote_ident(primary_field_name)} AS id, {distance_expr} AS distance"
                f"{output_sql}, ROW_NUMBER() OVER ("
                f"PARTITION BY {quote_ident(group_by_field)} ORDER BY {distance_expr}"
                f") AS __vb_group_rank FROM {self._table(collection_name)}{where_sql}"
            )
            sql = f"SELECT * FROM ({inner_sql}) AS __vb_grouped WHERE __vb_group_rank <= %s ORDER BY distance LIMIT %s"
            params: tuple[Any, ...] = (
                query_literal,
                *output_params,
                query_literal,
                *where_params,
                group_size,
                limit,
            )
        else:
            sql = (
                f"SELECT {quote_ident(primary_field_name)} AS id, {distance_expr} AS distance"
                f"{output_sql} FROM {self._table(collection_name)}"
                f"{where_sql} ORDER BY {distance_expr} LIMIT %s"
            )
            params = (query_literal, *output_params, *where_params, query_literal, limit)
        if offset is not None:
            sql += " OFFSET %s"
            params = (*params, offset)
        return sql, params

    def _search_range_clause(
        self,
        field: str,
        metric_type: str,
        query_literal: str,
        search_params: Mapping[str, Any] | None,
        *,
        vector_type: str = "floatvector",
    ) -> tuple[str, tuple[Any, ...]]:
        flat = flatten_milvus_params(search_params)
        has_radius = "radius" in flat and flat["radius"] is not None
        has_range_filter = "range_filter" in flat and flat["range_filter"] is not None
        if not has_radius and not has_range_filter:
            return "", ()

        radius = self._finite_float(flat["radius"], "radius") if has_radius else None
        range_filter = self._finite_float(flat["range_filter"], "range_filter") if has_range_filter else None
        metric = normalize_metric(metric_type)
        lower: float | None = None
        upper: float | None = None
        if metric in {"L2", "EUCLIDEAN"}:
            if radius is not None and range_filter is not None and radius <= range_filter:
                raise VastbaseValidationError("L2 range search requires radius > range_filter")
            lower = range_filter
            upper = radius
        elif metric == "COSINE":
            if radius is not None and range_filter is not None and radius >= range_filter:
                raise VastbaseValidationError("COSINE range search requires radius < range_filter")
            lower = 1.0 - range_filter if range_filter is not None else None
            upper = 1.0 - radius if radius is not None else None
        elif metric in {"IP", "INNER_PRODUCT"}:
            if radius is not None and range_filter is not None and radius >= range_filter:
                raise VastbaseValidationError("IP range search requires radius < range_filter")
            lower = -range_filter if range_filter is not None else None
            upper = -radius if radius is not None else None
        else:
            raise VastbaseValidationError(f"range search is not supported for metric_type {metric_type!r}")

        operator = metric_operator(metric)
        cast_type = normalize_vector_sql_type(vector_type)
        distance_expr = f"({quote_ident(field)} {operator} %s::{cast_type})"
        clauses: list[str] = []
        params: list[Any] = []
        if lower is not None:
            clauses.append(f"{distance_expr} >= %s")
            params.extend([query_literal, lower])
        if upper is not None:
            clauses.append(f"{distance_expr} < %s")
            params.extend([query_literal, upper])
        return " AND ".join(clauses), tuple(params)

    def _finite_float(self, value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VastbaseValidationError(f"{name} must be a finite number")
        result = float(value)
        if not math.isfinite(result):
            raise VastbaseValidationError(f"{name} must be a finite number")
        return result

    def _select_fields(self, collection_name: str, output_fields: Sequence[str] | None) -> tuple[str, tuple[Any, ...]]:
        if not output_fields:
            return "*", ()
        if "*" in output_fields:
            return "*", ()
        if len(output_fields) == 1 and output_fields[0].replace(" ", "").lower() == "count(*)":
            return "COUNT(*) AS count", ()
        meta = self._collection_metadata(collection_name)
        static_fields = set(meta.get("fields") or ())
        dynamic_field = meta.get("dynamic_field_name")
        parts: list[str] = []
        params: list[Any] = []
        for field in output_fields:
            if field == dynamic_field or field in static_fields or not dynamic_field:
                parts.append(quote_ident(field))
            elif field.startswith("$meta."):
                key = field[len("$meta.") :]
                parts.append(self._dynamic_output_expression(dynamic_field, key))
                params.append(self._dynamic_path(key))
            else:
                parts.append(self._dynamic_output_expression(dynamic_field, field))
                params.append(self._dynamic_path(field))
        return ", ".join(parts), tuple(params)

    def _search_output_fields(self, collection_name: str, output_fields: Sequence[str] | None) -> tuple[str, tuple[Any, ...]]:
        if not output_fields:
            return "", ()
        select, params = self._select_fields(collection_name, output_fields)
        return ", " + select, params

    def _dynamic_output_expression(self, dynamic_field: str, key: str) -> str:
        alias = key.replace('"', '""')
        if "." in key:
            return f"{quote_ident(dynamic_field)} #>> %s AS \"{alias}\""
        return f"{quote_ident(dynamic_field)} ->> %s AS \"{alias}\""

    def _dynamic_path(self, key: str) -> str | list[str]:
        if not key:
            raise VastbaseValidationError("dynamic field path cannot be empty")
        path = key.split(".")
        if any(not part or "\x00" in part for part in path):
            raise VastbaseValidationError("invalid dynamic field path")
        return path if len(path) > 1 else path[0]

    def _single_query_vector(self, data: Sequence[Any]) -> Sequence[float]:
        if not isinstance(data, Sequence) or isinstance(data, (str, bytes, bytearray)):
            raise VastbaseValidationError("data must be a vector or a sequence containing one vector")
        if not data:
            raise VastbaseValidationError("data must not be empty")
        first = data[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            return data  # type: ignore[return-value]
        if len(data) != 1:
            raise VastbaseFeatureError("search_iterator currently supports one query vector")
        vector = data[0]
        if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
            raise VastbaseValidationError("data must contain a vector sequence")
        return vector  # type: ignore[return-value]

    def _ordered_columns(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        primary_field_name: str,
        vector_field_name: str,
        require_vector: bool = True,
    ) -> list[str]:
        seen: list[str] = []
        for preferred in (primary_field_name, vector_field_name):
            if any(preferred in row for row in rows):
                seen.append(preferred)
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        if require_vector and vector_field_name not in seen:
            raise VastbaseValidationError(f"missing vector field {vector_field_name!r}")
        return seen

    def _build_insert_sql(
        self,
        collection_name: str,
        rows: Sequence[Mapping[str, Any]],
        columns: Sequence[str],
        *,
        primary_field_name: str,
        vector_field_name: str,
        dimension: int | None,
        vector_type: str = "floatvector",
        dynamic_field_name: str | None,
        upsert: bool,
        partial_update: bool = False,
    ) -> tuple[str, tuple[Any, ...]]:
        params: list[Any] = []
        value_groups: list[str] = []
        for row in rows:
            placeholders: list[str] = []
            for column in columns:
                value = row.get(column)
                if column == vector_field_name:
                    cast_type = normalize_vector_sql_type(vector_type)
                    params.append(vector_literal(value, dimension=dimension, vector_type=cast_type))
                    placeholders.append(f"%s::{cast_type}")
                elif column == dynamic_field_name:
                    params.append(json.dumps(value or {}, ensure_ascii=False, separators=(",", ":")))
                    placeholders.append("%s::jsonb")
                else:
                    params.append(value)
                    placeholders.append("%s")
            value_groups.append("(" + ", ".join(placeholders) + ")")

        column_sql = ", ".join(quote_ident(column) for column in columns)
        sql = f"INSERT INTO {self._table(collection_name)} ({column_sql}) VALUES {', '.join(value_groups)}"
        if upsert:
            update_columns = [column for column in columns if column != primary_field_name]
            if not update_columns:
                raise VastbaseValidationError("upsert requires at least one non-primary column")
            if partial_update:
                set_parts: list[str] = []
                for column in update_columns:
                    target = quote_ident(column)
                    excluded = f"EXCLUDED.{target}"
                    if column == dynamic_field_name:
                        set_parts.append(f"{target} = {self._table(collection_name)}.{target} || {excluded}")
                    else:
                        set_parts.append(f"{target} = COALESCE({excluded}, {self._table(collection_name)}.{target})")
                set_sql = ", ".join(set_parts)
            else:
                set_sql = ", ".join(f"{quote_ident(column)} = EXCLUDED.{quote_ident(column)}" for column in update_columns)
            sql += f" ON CONFLICT ({quote_ident(primary_field_name)}) DO UPDATE SET {set_sql}"
        else:
            sql += f" RETURNING {quote_ident(primary_field_name)}"
        return sql, tuple(params)

    def _copy_value(
        self,
        value: Any,
        *,
        column: str,
        vector_field_name: str,
        dimension: int | None,
        vector_type: str = "floatvector",
        dynamic_field_name: str | None,
    ) -> Any:
        if column == dynamic_field_name:
            return json.dumps(value or {}, ensure_ascii=False, separators=(",", ":"))
        if value is None:
            return r"\N"
        if column == vector_field_name:
            return vector_literal(value, dimension=dimension, vector_type=vector_type)
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, Mapping):
            return json.dumps(dict(value), ensure_ascii=False, separators=(",", ":"))
        return value

    def _merge_partition_names(
        self,
        partition_name: str | None,
        partition_names: Sequence[str] | None,
    ) -> list[str] | None:
        if partition_name and partition_names:
            return [partition_name, *partition_names]
        if partition_name:
            return [partition_name]
        if partition_names:
            return list(partition_names)
        return None

    def _normalize_ids(self, ids: Sequence[Any] | Any | None) -> list[Any] | None:
        if ids is None:
            return None
        if isinstance(ids, (bytes, bytearray)):
            return [ids.decode()]
        if isinstance(ids, str):
            return [ids]
        if isinstance(ids, Sequence):
            return list(ids)
        return [ids]

    def _embed_rows_for_write(
        self,
        collection_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        vector_field_name: str,
        embedding_field_name: str,
        embedding_function: Any | None,
    ) -> list[Mapping[str, Any]]:
        embedder = self._resolve_embedding_function(collection_name, vector_field_name, embedding_function)
        prepared = [dict(row) for row in rows]
        if embedder is None:
            return prepared
        positions: list[int] = []
        documents: list[str] = []
        for index, row in enumerate(prepared):
            if row.get(vector_field_name) is not None:
                continue
            document = row.get(embedding_field_name)
            if document is None:
                raise VastbaseValidationError(
                    f"row missing vector field {vector_field_name!r} and embedding source field {embedding_field_name!r}"
                )
            positions.append(index)
            documents.append(str(document))
        if not documents:
            return prepared
        vectors = self._encode_documents(embedder, documents)
        if len(vectors) != len(documents):
            raise VastbaseFeatureError("embedding function returned a different number of vectors")
        for row_index, vector in zip(positions, vectors):
            prepared[row_index][vector_field_name] = vector
        return prepared

    def _query_vectors(
        self,
        collection_name: str,
        data: Sequence[Any],
        *,
        vector_field_name: str,
        embedding_function: Any | None,
        query_texts: Sequence[str] | None,
    ) -> tuple[list[Any], list[str] | None]:
        embedder = self._resolve_embedding_function(collection_name, vector_field_name, embedding_function)
        texts: list[str] | None = None
        if query_texts is not None and not data:
            texts = [str(text) for text in query_texts]
        elif isinstance(data, str):
            texts = [data]
        elif isinstance(data, Sequence) and data and all(isinstance(item, str) for item in data):
            texts = [str(item) for item in data]

        if texts is None:
            return list(data), None
        if embedder is None:
            raise VastbaseFeatureError("embedding_function is required when search data contains text queries")
        vectors = self._encode_queries(embedder, texts)
        if len(vectors) != len(texts):
            raise VastbaseFeatureError("embedding function returned a different number of query vectors")
        return vectors, texts

    def _resolve_embedding_function(
        self,
        collection_name: str,
        vector_field_name: str,
        embedding_function: Any | None,
    ) -> Any | None:
        if embedding_function is not None:
            return self._coerce_embedding_function(embedding_function)
        if self.embedding_function is not None:
            return self._coerce_embedding_function(self.embedding_function)
        for function in self._collection_metadata(collection_name).get("functions") or []:
            output_fields = getattr(function, "output_field_names", None)
            if isinstance(function, Mapping):
                output_fields = function.get("output_field_names")
            if output_fields and vector_field_name in list(output_fields):
                return self._coerce_embedding_function(function)
        return None

    def _coerce_embedding_function(self, function: Any) -> Any:
        if hasattr(function, "encode_documents") and hasattr(function, "encode_queries"):
            return function
        payload = self._function_payload(function)
        function_type = self._function_type(payload)
        if function_type and function_type != FunctionType.TEXTEMBEDDING.value:
            raise VastbaseFeatureError("embedding_function must be a TEXTEMBEDDING function or embedding callable")
        params = dict(payload.get("params") or {})
        provider = str(params.get("provider") or "openai").lower()
        model_name = params.get("model_name") or params.get("model")
        api_key = params.get("api_key")
        dimensions = params.get("dimensions", params.get("dim"))
        dimensions = int(dimensions) if dimensions is not None else None
        timeout = float(params.get("timeout", 60.0))
        if provider == "tei":
            from .model.dense import TEIEmbeddingFunction

            endpoint = params.get("endpoint") or params.get("base_url")
            if not endpoint:
                raise VastbaseValidationError("TEI embedding function requires endpoint")
            return TEIEmbeddingFunction(
                str(endpoint),
                model_name=str(model_name or "text-embeddings-inference"),
                api_key=api_key,
                dimensions=dimensions,
                timeout=timeout,
            )
        if provider in {"openai", "openai_compatible", "vllm"}:
            from .model.dense import OpenAICompatibleEmbeddingFunction

            base_url = params.get("base_url") or params.get("endpoint") or "https://api.openai.com/v1"
            return OpenAICompatibleEmbeddingFunction(
                model_name=str(model_name or "text-embedding-3-small"),
                api_key=api_key,
                base_url=str(base_url),
                dimensions=dimensions,
                timeout=timeout,
            )
        raise VastbaseFeatureError(f"unsupported embedding provider {provider!r}")

    def _encode_documents(self, embedder: Any, documents: list[str]) -> list[Any]:
        if hasattr(embedder, "encode_documents"):
            return list(embedder.encode_documents(documents))
        return list(embedder(documents))

    def _encode_queries(self, embedder: Any, queries: list[str]) -> list[Any]:
        if hasattr(embedder, "encode_queries"):
            return list(embedder.encode_queries(queries))
        return list(embedder(queries))

    def _coerce_rerank_function(self, function: Any | None) -> Any | None:
        if function is None:
            return None
        if callable(function) and not isinstance(function, Mapping):
            return function
        payload = self._function_payload(function)
        function_type = self._function_type(payload)
        if function_type and function_type != FunctionType.RERANK.value:
            raise VastbaseFeatureError("ranker must be a RERANK function or rerank callable")
        params = dict(payload.get("params") or payload)
        reranker_kind = str(params.get("reranker") or "model").lower()
        if reranker_kind in {"weighted", "rrf", "decay"}:
            raise VastbaseFeatureError("search ranker only supports model rerankers; use hybrid_search for RRF/Weighted")
        provider = str(params.get("provider") or "tei").lower()
        endpoint = params.get("endpoint") or params.get("base_url")
        if not endpoint:
            raise VastbaseValidationError("model reranker requires endpoint")
        kwargs = {
            "model_name": params.get("model_name") or params.get("model"),
            "api_key": params.get("api_key"),
            "timeout": float(params.get("timeout", 60.0)),
        }
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        if provider == "tei":
            from .model.reranker import TEIRerankFunction

            return TEIRerankFunction(str(endpoint), **kwargs)
        if provider in {"vllm", "openai"}:
            from .model.reranker import VLLMRerankFunction

            return VLLMRerankFunction(str(endpoint), **kwargs)
        raise VastbaseFeatureError(f"unsupported rerank provider {provider!r}")

    def _ranker_queries(self, function: Any | None) -> list[str] | None:
        if function is None or callable(function):
            return None
        payload = self._function_payload(function)
        params = dict(payload.get("params") or {})
        queries = params.get("queries")
        if queries is None:
            return None
        if isinstance(queries, str):
            return [queries]
        return [str(query) for query in queries]

    def _rerank_hits(
        self,
        hits: list[dict[str, Any]],
        *,
        query_text: str | None,
        rerank_function: Any,
        field_name: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not hits:
            return hits
        if not query_text:
            raise VastbaseValidationError("query_texts or ranker.params['queries'] is required for reranking")
        documents: list[str] = []
        for hit in hits:
            entity = hit.get("entity") or {}
            value = entity.get(field_name)
            if value is None:
                value = hit.get(field_name)
            if value is None:
                raise VastbaseValidationError(f"rerank field {field_name!r} must be included in output_fields")
            documents.append(str(value))
        reranked = rerank_function(str(query_text), documents, top_k=top_k)
        output: list[dict[str, Any]] = []
        for item in reranked:
            index = int(item["index"] if isinstance(item, Mapping) else getattr(item, "index"))
            score = float(item["score"] if isinstance(item, Mapping) else getattr(item, "score"))
            if index < 0 or index >= len(hits):
                continue
            hit = dict(hits[index])
            hit["score"] = score
            hit["rerank_score"] = score
            output.append(hit)
        return output

    def _function_payload(self, function: Any) -> dict[str, Any]:
        if isinstance(function, Mapping):
            return dict(function)
        if hasattr(function, "to_dict"):
            value = function.to_dict()
            if isinstance(value, Mapping):
                return dict(value)
        return {
            "name": getattr(function, "name", None),
            "function_type": getattr(function, "function_type", None),
            "input_field_names": getattr(function, "input_field_names", None),
            "output_field_names": getattr(function, "output_field_names", None),
            "params": getattr(function, "params", None),
        }

    def _function_type(self, payload: Mapping[str, Any]) -> str | None:
        value = payload.get("function_type") or payload.get("type")
        if value is None:
            return None
        if isinstance(value, FunctionType):
            return value.value
        text = str(getattr(value, "value", value)).upper()
        return text.split(".")[-1]

    def _request_value(self, request: Any, key: str, default: Any = None) -> Any:
        if isinstance(request, Mapping):
            return request.get(key, default)
        if hasattr(request, key):
            return getattr(request, key)
        return default

    def _request_weight(self, request: Any, request_index: int, ranker_spec: _RankerSpec) -> float:
        explicit = self._request_value(request, "weight", None)
        if explicit is not None:
            return float(explicit)
        if request_index < len(ranker_spec.weights):
            return float(ranker_spec.weights[request_index])
        return 1.0

    def _parse_ranker(self, ranker: Any, *, request_count: int, default_rrf_k: int) -> _RankerSpec:
        if ranker is None:
            return _RankerSpec(mode="rrf", weights=[1.0] * request_count, rrf_k=default_rrf_k)
        if isinstance(ranker, str):
            mode = ranker.lower()
            if mode not in {"rrf", "weighted"}:
                raise VastbaseFeatureError("only RRF/Weighted ranker shapes are supported")
            return _RankerSpec(mode=mode, weights=[1.0] * request_count, rrf_k=default_rrf_k)
        if isinstance(ranker, Mapping):
            mode = str(ranker.get("mode") or ranker.get("type") or "rrf").lower()
            if mode not in {"rrf", "weighted"}:
                raise VastbaseFeatureError("only RRF/Weighted ranker shapes are supported")
            weights_value = ranker.get("weights")
            weights = [1.0] * request_count if weights_value is None else [float(value) for value in weights_value]
            if len(weights) != request_count:
                raise VastbaseValidationError("WeightedRanker weights must match request count")
            return _RankerSpec(mode=mode, weights=weights, rrf_k=int(ranker.get("k") or ranker.get("rrf_k") or default_rrf_k))

        name = ranker.__class__.__name__.lower()
        payload: Mapping[str, Any] = {}
        if hasattr(ranker, "to_dict"):
            try:
                value = ranker.to_dict()
                if isinstance(value, Mapping):
                    payload = value
            except Exception:
                payload = {}

        if "rrf" in name:
            k = (
                getattr(ranker, "k", None)
                or getattr(ranker, "rrf_k", None)
                or payload.get("k")
                or payload.get("rrf_k")
                or default_rrf_k
            )
            return _RankerSpec(mode="rrf", weights=[1.0] * request_count, rrf_k=int(k))
        if "weighted" in name:
            weights = (
                getattr(ranker, "weights", None)
                or getattr(ranker, "_weights", None)
                or payload.get("weights")
                or payload.get("params", {}).get("weights", None)
            )
            if weights is None:
                raise VastbaseValidationError("WeightedRanker requires weights")
            values = [float(value) for value in weights]
            if len(values) != request_count:
                raise VastbaseValidationError("WeightedRanker weights must match request count")
            return _RankerSpec(mode="weighted", weights=values, rrf_k=default_rrf_k)

        raise VastbaseFeatureError("only RRF/Weighted ranker shapes are supported")

    def _apply_search_params(self, search_params: Mapping[str, Any] | None) -> None:
        for guc, value in normalize_search_params(search_params).items():
            self.execute(f"SET {guc} = %s", (value,))

    def _fulltext_query_literal(
        self,
        query_text: str,
        *,
        boost: float | None = None,
        minimum_should_match: str | int | None = None,
    ) -> str:
        params: list[str] = []
        if boost is not None:
            boost_value = self._finite_float(boost, "boost")
            if boost_value <= 0:
                raise VastbaseValidationError("boost must be positive")
            params.append(f"BOOST={boost_value:g}")
        if minimum_should_match is not None:
            msm = str(minimum_should_match)
            if not re.fullmatch(r"-?\d+%?", msm):
                raise VastbaseValidationError("minimum_should_match must be an integer or percentage")
            params.append(f"MINIMUM_SHOULD_MATCH={msm}")
        if not params:
            return query_text.strip()
        return f"{query_text.strip()} @<PARAM:{' PARAM:'.join(params)}>@"

    def _format_text_search_rows(
        self,
        cur: Any,
        output_fields: Sequence[str] | None,
        *,
        highlight_fields: Sequence[str] | None,
        query_text: str,
        pre_tag: str,
        post_tag: str,
    ) -> list[dict[str, Any]]:
        rows = cur.fetchall()
        fields = [desc[0] for desc in cur.description]
        formatted: list[dict[str, Any]] = []
        for row in rows:
            item = dict(zip(fields, row))
            if output_fields and "*" in output_fields:
                entity = {
                    field: self._normalize_value(value)
                    for field, value in item.items()
                    if field not in {"id", "score"}
                }
            else:
                entity = {field: self._normalize_value(item[field]) for field in (output_fields or []) if field in item}
            highlights = self._build_highlights(entity, highlight_fields, query_text, pre_tag, post_tag)
            if highlights:
                entity["_highlights"] = highlights
            formatted.append(
                {
                    "id": item["id"],
                    "score": float(item["score"]),
                    "entity": entity,
                }
            )
        return formatted

    def _build_highlights(
        self,
        entity: Mapping[str, Any],
        highlight_fields: Sequence[str] | None,
        query_text: str,
        pre_tag: str,
        post_tag: str,
    ) -> dict[str, str]:
        if not highlight_fields:
            return {}
        raw_terms = re.findall(r"[\w\u4e00-\u9fff]+", query_text, flags=re.UNICODE)
        terms = [term for term in raw_terms if term.upper() not in {"AND", "OR", "NOT", "PARAM", "BOOST"}]
        if not terms:
            return {}
        pattern = re.compile("|".join(re.escape(term) for term in sorted(set(terms), key=len, reverse=True)), re.IGNORECASE)
        highlights: dict[str, str] = {}
        for field in highlight_fields:
            value = entity.get(field)
            if isinstance(value, str):
                highlighted = pattern.sub(lambda match: f"{pre_tag}{match.group(0)}{post_tag}", value)
                if highlighted != value:
                    highlights[field] = highlighted
        return highlights

    def _apply_highlighter(
        self,
        hits: list[dict[str, Any]],
        highlighter: Any | None,
        *,
        query_text: str | None,
        output_fields: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        if highlighter is None:
            return hits
        highlight_query = self._highlighter_query_text(highlighter) or query_text
        if not highlight_query:
            return hits
        highlight_fields = self._highlighter_fields(highlighter, output_fields)
        pre_tag, post_tag = self._highlighter_tags(highlighter)
        for hit in hits:
            entity = hit.get("entity")
            if not isinstance(entity, dict):
                continue
            fields = highlight_fields or [field for field, value in entity.items() if isinstance(value, str)]
            highlights = self._build_highlights(entity, fields, highlight_query, pre_tag, post_tag)
            if highlights:
                entity["_highlights"] = highlights
        return hits

    def _highlighter_query_text(self, highlighter: Any | None) -> str | None:
        if highlighter is None:
            return None
        value: Any
        if isinstance(highlighter, Mapping):
            value = highlighter.get("highlight_query") or highlighter.get("query")
        else:
            value = getattr(highlighter, "highlight_query", None)
        if value is None:
            return None
        if isinstance(value, (str, bytes, bytearray)):
            return value.decode() if isinstance(value, (bytes, bytearray)) else value
        if isinstance(value, Sequence):
            return " ".join(str(item) for item in value)
        return str(value)

    def _highlighter_fields(self, highlighter: Any | None, output_fields: Sequence[str] | None) -> list[str] | None:
        value: Any = None
        if isinstance(highlighter, Mapping):
            value = highlighter.get("fields") or highlighter.get("highlight_fields") or highlighter.get("field_names")
        else:
            value = (
                getattr(highlighter, "fields", None)
                or getattr(highlighter, "highlight_fields", None)
                or getattr(highlighter, "field_names", None)
            )
        if value is None:
            if output_fields and "*" not in output_fields:
                return list(output_fields)
            return None
        if isinstance(value, str):
            return [value]
        return [str(item) for item in value]

    def _highlighter_tags(self, highlighter: Any | None) -> tuple[str, str]:
        def first(value: Any, default: str) -> str:
            if value is None:
                return default
            if isinstance(value, str):
                return value
            if isinstance(value, Sequence) and value:
                return str(value[0])
            return default

        if isinstance(highlighter, Mapping):
            pre = highlighter.get("pre_tags") or highlighter.get("pre_tag")
            post = highlighter.get("post_tags") or highlighter.get("post_tag")
        else:
            pre = getattr(highlighter, "pre_tag", None) or getattr(highlighter, "pre_tags", None)
            post = getattr(highlighter, "post_tag", None) or getattr(highlighter, "post_tags", None)
        return first(pre, "<mark>"), first(post, "</mark>")

    def _format_search_rows(self, cur: Any, output_fields: Sequence[str] | None) -> list[dict[str, Any]]:
        rows = cur.fetchall()
        fields = [desc[0] for desc in cur.description]
        formatted: list[dict[str, Any]] = []
        for row in rows:
            item = dict(zip(fields, row))
            if output_fields and "*" in output_fields:
                entity = {
                    field: self._normalize_value(value)
                    for field, value in item.items()
                    if field not in {"id", "distance", "__vb_group_rank"}
                }
            else:
                entity = {field: self._normalize_value(item[field]) for field in (output_fields or []) if field in item}
            formatted.append(
                {
                    "id": item["id"],
                    "distance": float(item["distance"]),
                    "entity": entity,
                }
            )
        return formatted

    def _rows_as_dicts(self, cur: Any) -> list[dict[str, Any]]:
        fields = [desc[0] for desc in cur.description]
        return [{key: self._normalize_value(value) for key, value in zip(fields, row)} for row in cur.fetchall()]

    def _normalize_value(self, value: Any) -> Any:
        if hasattr(value, "tolist"):
            return value.tolist()
        return value
