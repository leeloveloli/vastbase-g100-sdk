from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from typing import Any, get_type_hints

from .client import VastbaseG100Client
from .errors import VastbaseFeatureError, VastbaseValidationError


def _load_fastmcp() -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise VastbaseFeatureError(
            "MCP support requires the official MCP Python SDK. "
            "Install it with `pip install -e .[mcp]` or `pip install mcp[cli]`."
        ) from exc
    return FastMCP


def _env_int(name: str, default: int | None = None) -> int | None:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise VastbaseValidationError(f"{name} must be an integer") from exc


def _env_float(name: str) -> float | None:
    value = os.getenv(name)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise VastbaseValidationError(f"{name} must be a number") from exc


def _schema_from_fields(client: VastbaseG100Client, fields: Sequence[dict[str, Any]] | None, *, enable_dynamic_field: bool) -> Any | None:
    if not fields:
        return None
    schema = client.create_schema(enable_dynamic_field=enable_dynamic_field)
    for field in fields:
        schema.add_field(
            field_name=field.get("field_name") or field.get("name"),
            datatype=field.get("datatype") or field.get("dtype"),
            is_primary=bool(field.get("is_primary", False)),
            auto_id=bool(field.get("auto_id", False)),
            dim=field.get("dim"),
            nullable=bool(field.get("nullable", True)),
        )
    return schema


def _json_resource(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _resolve_annotations(func: Any) -> Any:
    func.__annotations__ = {key: (object if value is Any else value) for key, value in get_type_hints(func).items()}
    return func


def _mcp_tool(mcp: Any) -> Any:
    def decorator(func: Any) -> Any:
        return mcp.tool()(_resolve_annotations(func))

    return decorator


def _mcp_resource(mcp: Any, uri: str) -> Any:
    def decorator(func: Any) -> Any:
        return mcp.resource(uri)(_resolve_annotations(func))

    return decorator


def client_from_env() -> VastbaseG100Client:
    """Create a Vastbase client from VASTBASE_* environment variables."""

    uri = os.getenv("VASTBASE_URI") or None
    common_kwargs = {
        "schema": os.getenv("VASTBASE_SCHEMA") or None,
        "connect_timeout": _env_int("VASTBASE_CONNECT_TIMEOUT"),
        "timeout": _env_float("VASTBASE_STATEMENT_TIMEOUT"),
    }
    if uri:
        uri_kwargs: dict[str, Any] = dict(common_kwargs)
        if os.getenv("VASTBASE_HOST"):
            uri_kwargs["host"] = os.getenv("VASTBASE_HOST")
        if os.getenv("VASTBASE_PORT"):
            uri_kwargs["port"] = _env_int("VASTBASE_PORT")
        if os.getenv("VASTBASE_DATABASE") or os.getenv("VASTBASE_DB"):
            uri_kwargs["database"] = os.getenv("VASTBASE_DATABASE") or os.getenv("VASTBASE_DB")
        if os.getenv("VASTBASE_USER"):
            uri_kwargs["user"] = os.getenv("VASTBASE_USER")
        if os.getenv("VASTBASE_PASSWORD"):
            uri_kwargs["password"] = os.getenv("VASTBASE_PASSWORD")
        return VastbaseG100Client(uri=uri, **uri_kwargs)
    return VastbaseG100Client(
        host=os.getenv("VASTBASE_HOST", "127.0.0.1"),
        port=_env_int("VASTBASE_PORT", 5432) or 5432,
        database=os.getenv("VASTBASE_DATABASE") or os.getenv("VASTBASE_DB") or "postgres",
        user=os.getenv("VASTBASE_USER") or None,
        password=os.getenv("VASTBASE_PASSWORD") or None,
        **common_kwargs,
    )


def create_server(client: VastbaseG100Client | None = None, *, name: str = "Vastbase G100 MCP") -> Any:
    """Build a FastMCP server exposing the SDK's common vector-search API."""

    FastMCP = _load_fastmcp()
    mcp = FastMCP(name)
    sdk = client or client_from_env()

    @_mcp_tool(mcp)
    def vastbase_ping(refresh_version: bool = False) -> dict[str, Any]:
        """Check the Vastbase connection and return parsed vb_version() details."""

        return {"ok": True, "version": sdk.get_vb_version(refresh=refresh_version)}

    @_mcp_tool(mcp)
    def vastbase_list_collections() -> list[str]:
        """List SDK collections in the current Vastbase schema."""

        return sdk.list_collections()

    @_mcp_tool(mcp)
    def vastbase_describe_collection(collection_name: str) -> dict[str, Any]:
        """Describe a collection's fields and stored SDK properties."""

        return sdk.describe_collection(collection_name)

    @_mcp_tool(mcp)
    def vastbase_collection_stats(collection_name: str) -> dict[str, Any]:
        """Return row count and storage statistics for a collection."""

        return sdk.get_collection_stats(collection_name)

    @_mcp_tool(mcp)
    def vastbase_create_collection(
        collection_name: str,
        dimension: int | None = None,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        metric_type: str = "COSINE",
        auto_id: bool = False,
        id_type: str = "BIGINT",
        extra_fields: dict[str, str] | None = None,
        fields: list[dict[str, Any]] | None = None,
        index_params: dict[str, Any] | list[dict[str, Any]] | None = None,
        overwrite: bool = False,
        enable_dynamic_field: bool = False,
        dynamic_field_name: str = "$meta",
        enable_partitions: bool = False,
        partition_field_name: str = "_partition",
    ) -> dict[str, Any]:
        """Create a Vastbase-backed vector collection.

        Use extra_fields for simple scalar SQL columns, or fields for a Milvus-style
        schema list with name/dtype/is_primary/dim entries.
        """

        schema = _schema_from_fields(sdk, fields, enable_dynamic_field=enable_dynamic_field)
        sdk.create_collection(
            collection_name=collection_name,
            dimension=dimension,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            metric_type=metric_type,
            auto_id=auto_id,
            id_type=id_type,
            extra_fields=extra_fields,
            schema=schema,
            index_params=index_params,
            overwrite=overwrite,
            enable_dynamic_field=enable_dynamic_field,
            dynamic_field_name=dynamic_field_name,
            enable_partitions=enable_partitions,
            partition_field_name=partition_field_name,
        )
        return {"ok": True, "collection_name": collection_name}

    @_mcp_tool(mcp)
    def vastbase_drop_collection(collection_name: str, if_exists: bool = True) -> dict[str, Any]:
        """Drop a collection and its SDK metadata."""

        sdk.drop_collection(collection_name, if_exists=if_exists)
        return {"ok": True, "collection_name": collection_name}

    @_mcp_tool(mcp)
    def vastbase_create_index(
        collection_name: str,
        field_name: str = "vector",
        index_name: str | None = None,
        index_type: str = "GRAPH_INDEX",
        metric_type: str = "COSINE",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a vector or fulltext index using SDK index-type mapping."""

        sdk.create_index(
            collection_name,
            field_name=field_name,
            index_name=index_name,
            index_type=index_type,
            metric_type=metric_type,
            params=params,
        )
        return {"ok": True, "collection_name": collection_name, "field_name": field_name}

    @_mcp_tool(mcp)
    def vastbase_list_indexes(collection_name: str) -> list[str]:
        """List indexes for a collection."""

        return sdk.list_indexes(collection_name)

    @_mcp_tool(mcp)
    def vastbase_describe_index(collection_name: str, index_name: str) -> dict[str, Any]:
        """Describe one collection index."""

        return sdk.describe_index(collection_name, index_name)

    @_mcp_tool(mcp)
    def vastbase_insert(
        collection_name: str,
        data: dict[str, Any] | list[dict[str, Any]],
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
    ) -> dict[str, Any]:
        """Insert one row or a list of rows into a collection."""

        return sdk.insert(
            collection_name,
            data,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            dimension=dimension,
            partition_name=partition_name,
        )

    @_mcp_tool(mcp)
    def vastbase_bulk_insert(
        collection_name: str,
        data: list[dict[str, Any]],
        batch_size: int = 1000,
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
    ) -> dict[str, Any]:
        """Insert rows in SDK-managed batches."""

        return sdk.bulk_insert(
            collection_name,
            data,
            batch_size=batch_size,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            dimension=dimension,
            partition_name=partition_name,
        )

    @_mcp_tool(mcp)
    def vastbase_upsert(
        collection_name: str,
        data: dict[str, Any] | list[dict[str, Any]],
        primary_field_name: str = "id",
        vector_field_name: str = "vector",
        dimension: int | None = None,
        partition_name: str | None = None,
        partial_update: bool = False,
    ) -> dict[str, Any]:
        """Insert or update rows by primary key."""

        return sdk.upsert(
            collection_name,
            data,
            primary_field_name=primary_field_name,
            vector_field_name=vector_field_name,
            dimension=dimension,
            partition_name=partition_name,
            partial_update=partial_update,
        )

    @_mcp_tool(mcp)
    def vastbase_search(
        collection_name: str,
        data: list[Any],
        filter: str | None = None,
        limit: int = 10,
        output_fields: list[str] | None = None,
        search_params: dict[str, Any] | None = None,
        anns_field: str = "vector",
        vector_field_name: str | None = None,
        primary_field_name: str = "id",
        metric_type: str = "COSINE",
        dimension: int | None = None,
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Run dense vector search and return Milvus-style grouped hits."""

        return sdk.search(
            collection_name,
            data=data,
            filter=filter,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params,
            anns_field=anns_field,
            vector_field_name=vector_field_name,
            primary_field_name=primary_field_name,
            metric_type=metric_type,
            dimension=dimension,
            partition_name=partition_name,
            partition_names=partition_names,
        )

    @_mcp_tool(mcp)
    def vastbase_text_search(
        collection_name: str,
        query_text: str,
        field_name: str | None = None,
        field_names: list[str] | None = None,
        primary_field_name: str = "id",
        output_fields: list[str] | None = None,
        limit: int = 10,
        filter: str | None = None,
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
        highlight_fields: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run Vastbase BM25/fulltext search."""

        return sdk.text_search(
            collection_name,
            query_text,
            field_name=field_name,
            field_names=field_names,
            primary_field_name=primary_field_name,
            output_fields=output_fields,
            limit=limit,
            filter=filter,
            partition_name=partition_name,
            partition_names=partition_names,
            highlight_fields=highlight_fields,
        )

    @_mcp_tool(mcp)
    def vastbase_hybrid_text_search(
        collection_name: str,
        data: list[Any],
        query_text: str,
        text_field_name: str = "text",
        anns_field: str = "vector",
        metric_type: str = "COSINE",
        limit: int = 10,
        candidate_limit: int | None = None,
        output_fields: list[str] | None = None,
        filter: str | None = None,
        search_params: dict[str, Any] | None = None,
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
        ranker: str | dict[str, Any] | None = "rrf",
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        text_weight: float = 1.0,
        highlight_fields: list[str] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Fuse vector search and BM25 text search client-side."""

        return sdk.hybrid_text_search(
            collection_name,
            data=data,
            query_text=query_text,
            text_field_name=text_field_name,
            anns_field=anns_field,
            metric_type=metric_type,
            limit=limit,
            candidate_limit=candidate_limit,
            output_fields=output_fields,
            filter=filter,
            search_params=search_params,
            partition_name=partition_name,
            partition_names=partition_names,
            ranker=ranker,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            text_weight=text_weight,
            highlight_fields=highlight_fields,
        )

    @_mcp_tool(mcp)
    def vastbase_hybrid_search(
        collection_name: str,
        requests: list[dict[str, Any]],
        ranker: str | dict[str, Any] | None = "rrf",
        limit: int = 10,
        output_fields: list[str] | None = None,
        filter: str | None = None,
        rrf_k: int = 60,
    ) -> list[list[dict[str, Any]]]:
        """Fuse multiple vector and/or text requests client-side."""

        return sdk.hybrid_search(
            collection_name,
            requests=requests,
            ranker=ranker,
            limit=limit,
            output_fields=output_fields,
            filter=filter,
            rrf_k=rrf_k,
        )

    @_mcp_tool(mcp)
    def vastbase_query(
        collection_name: str,
        filter: str | None = None,
        output_fields: list[str] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        ids: Any | None = None,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query scalar fields with the SDK's parameterized filter compiler."""

        return sdk.query(
            collection_name,
            filter=filter,
            output_fields=output_fields,
            limit=limit,
            offset=offset,
            ids=ids,
            primary_field_name=primary_field_name,
            partition_name=partition_name,
            partition_names=partition_names,
        )

    @_mcp_tool(mcp)
    def vastbase_get(
        collection_name: str,
        ids: Any,
        output_fields: list[str] | None = None,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch rows by primary key."""

        return sdk.get(
            collection_name,
            ids=ids,
            output_fields=output_fields,
            primary_field_name=primary_field_name,
            partition_name=partition_name,
            partition_names=partition_names,
        )

    @_mcp_tool(mcp)
    def vastbase_delete(
        collection_name: str,
        ids: Any | None = None,
        filter: str | None = None,
        primary_field_name: str = "id",
        partition_name: str | None = None,
        partition_names: list[str] | None = None,
    ) -> dict[str, int]:
        """Delete rows by ids, filter, or partition."""

        return sdk.delete(
            collection_name,
            ids=ids,
            filter=filter,
            primary_field_name=primary_field_name,
            partition_name=partition_name,
            partition_names=partition_names,
        )

    @_mcp_tool(mcp)
    def vastbase_create_alias(collection_name: str, alias: str) -> dict[str, Any]:
        """Create or replace a collection alias."""

        sdk.create_alias(collection_name, alias)
        return {"ok": True, "collection_name": collection_name, "alias": alias}

    @_mcp_tool(mcp)
    def vastbase_list_aliases(collection_name: str | None = None, include_details: bool = False) -> list[Any]:
        """List aliases, optionally filtered by collection."""

        return sdk.list_aliases(collection_name=collection_name, include_details=include_details)

    @_mcp_tool(mcp)
    def vastbase_describe_alias(alias: str) -> dict[str, str]:
        """Describe one alias."""

        return sdk.describe_alias(alias)

    @_mcp_tool(mcp)
    def vastbase_drop_alias(alias: str) -> dict[str, Any]:
        """Drop a collection alias."""

        sdk.drop_alias(alias)
        return {"ok": True, "alias": alias}

    @_mcp_tool(mcp)
    def vastbase_create_partition(collection_name: str, partition_name: str) -> dict[str, Any]:
        """Register a logical partition for a partition-enabled collection."""

        sdk.create_partition(collection_name, partition_name)
        return {"ok": True, "collection_name": collection_name, "partition_name": partition_name}

    @_mcp_tool(mcp)
    def vastbase_list_partitions(collection_name: str) -> list[str]:
        """List logical partitions for a collection."""

        return sdk.list_partitions(collection_name)

    @_mcp_tool(mcp)
    def vastbase_drop_partition(collection_name: str, partition_name: str) -> dict[str, int]:
        """Delete rows in a logical partition and remove partition metadata."""

        return sdk.drop_partition(collection_name, partition_name)

    @_mcp_tool(mcp)
    def vastbase_get_vb_version(refresh: bool = False) -> dict[str, Any]:
        """Return parsed SELECT vb_version() details."""

        return sdk.get_vb_version(refresh=refresh)

    @_mcp_tool(mcp)
    def vastbase_check_vb_version(required: list[int] | None = None) -> bool:
        """Check whether the server version is at least the required 4-part version."""

        values = tuple(required or [3, 0, 9, 1])
        if len(values) != 4:
            raise VastbaseValidationError("required must contain [major, minor, build, patch_level]")
        return sdk.check_vb_version(values)  # type: ignore[arg-type]

    @_mcp_resource(mcp, "vastbase://collections")
    def vastbase_collections_resource() -> str:
        """JSON list of collections in the current schema."""

        return _json_resource(sdk.list_collections())

    @_mcp_resource(mcp, "vastbase://collections/{collection_name}")
    def vastbase_collection_resource(collection_name: str) -> str:
        """JSON collection description for one collection."""

        return _json_resource(sdk.describe_collection(collection_name))

    @_mcp_resource(mcp, "vastbase://collections/{collection_name}/stats")
    def vastbase_collection_stats_resource(collection_name: str) -> str:
        """JSON collection statistics for one collection."""

        return _json_resource(sdk.get_collection_stats(collection_name))

    return mcp


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Vastbase G100 MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default=os.getenv("MCP_TRANSPORT", "stdio"),
        help="MCP transport to use. Defaults to stdio.",
    )
    parser.add_argument(
        "--name",
        default=os.getenv("MCP_SERVER_NAME", "Vastbase G100 MCP"),
        help="MCP server display name.",
    )
    args = parser.parse_args(argv)
    create_server(name=args.name).run(transport=args.transport)


if __name__ == "__main__":
    main()

