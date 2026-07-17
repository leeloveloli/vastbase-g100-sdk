from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100 import VastbaseG100Client
from vastbase_g100.mcp_server import create_server


def _content_value(item: Any) -> Any:
    text = getattr(item, "text", None)
    if text is None:
        return item
    try:
        import json

        return json.loads(text)
    except Exception:
        return text


def _connect_args() -> dict[str, Any]:
    args: dict[str, Any] = {
        "host": os.environ.get("VASTBASE_HOST", "/tmp"),
        "port": int(os.environ.get("VASTBASE_PORT", "15432")),
        "database": os.environ.get("VASTBASE_DATABASE", "postgres"),
        "user": os.environ.get("VASTBASE_USER", "your_user"),
        "schema": os.environ.get("VASTBASE_SCHEMA", "zhishiku"),
    }
    password = os.environ.get("VASTBASE_PASSWORD")
    if password:
        args["password"] = password
    return args


async def _call(server: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    result = await server.call_tool(name, arguments or {})
    if isinstance(result, tuple) and len(result) == 2:
        return result[1]
    if isinstance(result, list):
        values = [_content_value(item) for item in result]
        if len(values) == 1:
            return values[0]
        if values and all(isinstance(value, dict) for value in values):
            return values
        if values and all(isinstance(value, list) for value in values):
            return values
        return values
    return result


def _first_hit(hits: Any) -> dict[str, Any]:
    if hits and isinstance(hits[0], dict):
        return hits[0]
    if hits and isinstance(hits[0], list) and hits[0]:
        return hits[0][0]
    raise AssertionError(f"expected at least one hit, got {hits!r}")


async def main() -> None:
    schema_name = os.environ.get("VASTBASE_MCP_TEST_SCHEMA", "vb_mcp_live_schema")
    collection = os.environ.get("VASTBASE_MCP_TEST_COLLECTION", "vb_mcp_live_docs")
    alias = os.environ.get("VASTBASE_MCP_TEST_ALIAS", "vb_mcp_live_alias")

    setup_client = VastbaseG100Client(**_connect_args())
    setup_client.create_database(schema_name)
    setup_client.use_database(schema_name)
    try:
        setup_client.drop_alias(alias)
    except Exception:
        pass
    setup_client.drop_collection(collection, if_exists=True)

    server = create_server(setup_client)
    try:
        ping = await _call(server, "vastbase_ping", {"refresh_version": True})
        assert ping["ok"] is True
        assert ping["version"]["major"] >= 3
        print("ping", ping["version"]["major"], ping["version"]["minor"], ping["version"]["build"], ping["version"]["patch_level"])

        created = await _call(
            server,
            "vastbase_create_collection",
            {
                "collection_name": collection,
                "dimension": 3,
                "extra_fields": {
                    "text": "TEXT",
                    "category": "TEXT",
                    "score": "INTEGER",
                    "vector_b": "floatvector(3)",
                },
                "enable_dynamic_field": True,
                "enable_partitions": True,
                "overwrite": True,
            },
        )
        assert created["ok"] is True
        print("create_collection ok")

        partition = await _call(server, "vastbase_create_partition", {"collection_name": collection, "partition_name": "p1"})
        assert partition["ok"] is True
        print("create_partition ok")

        inserted = await _call(
            server,
            "vastbase_insert",
            {
                "collection_name": collection,
                "data": [
                    {"id": 1, "vector": [1, 0, 0], "vector_b": [0, 1, 0], "text": "alpha fox", "category": "animal", "score": 10, "color": "red"},
                    {"id": 2, "vector": [0, 1, 0], "vector_b": [1, 0, 0], "text": "beta dog", "category": "animal", "score": 20, "color": "blue"},
                ],
                "partition_name": "p1",
            },
        )
        assert inserted["insert_count"] == 2

        upserted = await _call(
            server,
            "vastbase_upsert",
            {
                "collection_name": collection,
                "data": {"id": 3, "vector": [2, 0, 0], "vector_b": [0, 2, 0], "text": "gamma fox", "category": "animal", "score": 30, "color": "red"},
            },
        )
        assert upserted["upsert_count"] == 1
        print("write ok", inserted["insert_count"], upserted["upsert_count"])

        index = await _call(
            server,
            "vastbase_create_index",
            {
                "collection_name": collection,
                "field_name": "vector",
                "index_type": "HNSW",
                "metric_type": "COSINE",
                "params": {"M": 8, "efConstruction": 32},
            },
        )
        assert index["ok"] is True
        text_index = await _call(
            server,
            "vastbase_create_index",
            {
                "collection_name": collection,
                "field_name": "text",
                "index_type": "FULLTEXT",
                "params": {"algorithms": "BM25"},
            },
        )
        assert text_index["ok"] is True
        indexes = await _call(server, "vastbase_list_indexes", {"collection_name": collection})
        assert indexes
        print("index ok", indexes)

        collections = await _call(server, "vastbase_list_collections")
        assert collection in collections
        description = await _call(server, "vastbase_describe_collection", {"collection_name": collection})
        assert any(field["name"] == "vector" for field in description["fields"])
        print("metadata ok")

        query_rows = await _call(
            server,
            "vastbase_query",
            {
                "collection_name": collection,
                "filter": 'color == "red" and score >= 10',
                "output_fields": ["id", "text", "color"],
                "limit": 10,
            },
        )
        assert {row["id"] for row in query_rows} == {1, 3}
        print("query ok", query_rows)

        get_rows = await _call(server, "vastbase_get", {"collection_name": collection, "ids": [3, 1], "output_fields": ["id", "text"]})
        assert [row["id"] for row in get_rows] == [3, 1]
        print("get ok", get_rows)

        vector_hits = await _call(
            server,
            "vastbase_search",
            {
                "collection_name": collection,
                "data": [[1, 0, 0]],
                "output_fields": ["text", "category"],
                "filter": 'category == "animal"',
                "limit": 2,
            },
        )
        first_vector_hit = _first_hit(vector_hits)
        assert first_vector_hit["id"] in {1, 3}
        print("search ok", first_vector_hit)

        text_hits = await _call(
            server,
            "vastbase_text_search",
            {
                "collection_name": collection,
                "query_text": "fox",
                "field_name": "text",
                "output_fields": ["text", "category"],
                "highlight_fields": ["text"],
                "limit": 3,
            },
        )
        assert text_hits and any("fox" in hit["entity"]["text"] for hit in text_hits)
        print("text_search ok", text_hits[0])

        hybrid_text_hits = await _call(
            server,
            "vastbase_hybrid_text_search",
            {
                "collection_name": collection,
                "data": [1, 0, 0],
                "query_text": "fox",
                "text_field_name": "text",
                "output_fields": ["text", "category"],
                "limit": 2,
                "candidate_limit": 3,
            },
        )
        first_hybrid_text_hit = _first_hit(hybrid_text_hits)
        assert first_hybrid_text_hit["id"] in {1, 3}
        print("hybrid_text_search ok", first_hybrid_text_hit)

        hybrid_hits = await _call(
            server,
            "vastbase_hybrid_search",
            {
                "collection_name": collection,
                "requests": [
                    {"data": [[1, 0, 0]], "anns_field": "vector", "limit": 3},
                    {"data": [[0, 1, 0]], "anns_field": "vector_b", "limit": 3, "weight": 0.5},
                ],
                "output_fields": ["text"],
                "limit": 2,
            },
        )
        first_hybrid_hit = _first_hit(hybrid_hits)
        assert first_hybrid_hit["id"] in {1, 2, 3}
        print("hybrid_search ok", first_hybrid_hit)

        alias_result = await _call(server, "vastbase_create_alias", {"collection_name": collection, "alias": alias})
        assert alias_result["ok"] is True
        alias_desc = await _call(server, "vastbase_describe_alias", {"alias": alias})
        assert alias_desc["collection_name"] == collection
        print("alias ok", alias_desc)

        stats = await _call(server, "vastbase_collection_stats", {"collection_name": collection})
        assert stats["num_entities"] == 3
        resource_rows = await server.read_resource("vastbase://collections")
        assert any(collection in item.content for item in resource_rows)
        print("stats_resource ok", stats["num_entities"])

        deleted = await _call(server, "vastbase_delete", {"collection_name": collection, "ids": [2]})
        assert deleted["delete_count"] == 1
        after_delete = await _call(server, "vastbase_query", {"collection_name": collection, "output_fields": ["id"], "limit": 10})
        assert {row["id"] for row in after_delete} == {1, 3}
        print("delete ok", deleted)

        await _call(server, "vastbase_drop_alias", {"alias": alias})
        await _call(server, "vastbase_drop_collection", {"collection_name": collection})
        print("cleanup ok")
        print("MCP live check passed")
    finally:
        try:
            setup_client.drop_alias(alias)
        except Exception:
            pass
        setup_client.drop_collection(collection, if_exists=True)
        setup_client.drop_database(schema_name, if_exists=True)
        setup_client.close()


if __name__ == "__main__":
    asyncio.run(main())
