import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100 import mcp_server


class FakeFastMCP:
    instances = []

    def __init__(self, name):
        self.name = name
        self.tools = {}
        self.resources = {}
        self.runs = []
        FakeFastMCP.instances.append(self)

    def tool(self):
        def decorator(func):
            self.tools[func.__name__] = func
            return func

        return decorator

    def resource(self, uri):
        def decorator(func):
            self.resources[uri] = func
            return func

        return decorator

    def run(self, transport="stdio"):
        self.runs.append(transport)


class FakeClient:
    def __init__(self):
        self.calls = []

    def get_vb_version(self, refresh=False):
        self.calls.append(("get_vb_version", refresh))
        return {"full": "version:V3.0 (Build 9)\npatch:1", "major": 3, "minor": 0, "build": 9, "patch_level": 1}

    def check_vb_version(self, required=(3, 0, 9, 1)):
        self.calls.append(("check_vb_version", required))
        return tuple(required) <= (3, 0, 9, 1)

    def list_collections(self):
        self.calls.append(("list_collections",))
        return ["items"]

    def describe_collection(self, collection_name):
        self.calls.append(("describe_collection", collection_name))
        return {"collection_name": collection_name, "fields": []}

    def get_collection_stats(self, collection_name):
        self.calls.append(("get_collection_stats", collection_name))
        return {"collection_name": collection_name, "row_count": 2}

    def create_schema(self, enable_dynamic_field=False):
        self.calls.append(("create_schema", enable_dynamic_field))
        return FakeSchema()

    def create_collection(self, **kwargs):
        self.calls.append(("create_collection", kwargs))

    def drop_collection(self, collection_name, if_exists=True):
        self.calls.append(("drop_collection", collection_name, if_exists))

    def create_index(self, collection_name, **kwargs):
        self.calls.append(("create_index", collection_name, kwargs))

    def list_indexes(self, collection_name):
        self.calls.append(("list_indexes", collection_name))
        return ["items_vector_hnsw_idx"]

    def describe_index(self, collection_name, index_name):
        self.calls.append(("describe_index", collection_name, index_name))
        return {"collection_name": collection_name, "index_name": index_name}

    def insert(self, collection_name, data, **kwargs):
        self.calls.append(("insert", collection_name, data, kwargs))
        return {"insert_count": 1, "ids": [1], "primary_keys": [1]}

    def bulk_insert(self, collection_name, data, **kwargs):
        self.calls.append(("bulk_insert", collection_name, data, kwargs))
        return {"insert_count": len(data), "ids": [row["id"] for row in data], "primary_keys": [row["id"] for row in data]}

    def upsert(self, collection_name, data, **kwargs):
        self.calls.append(("upsert", collection_name, data, kwargs))
        return {"upsert_count": 1, "ids": [1], "primary_keys": [1]}

    def search(self, collection_name, **kwargs):
        self.calls.append(("search", collection_name, kwargs))
        return [[{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}]]

    def text_search(self, collection_name, query_text, **kwargs):
        self.calls.append(("text_search", collection_name, query_text, kwargs))
        return [{"id": 1, "score": 2.5, "entity": {"text": "alpha"}}]

    def hybrid_text_search(self, collection_name, **kwargs):
        self.calls.append(("hybrid_text_search", collection_name, kwargs))
        return [[{"id": 1, "score": 0.5, "entity": {"text": "alpha"}}]]

    def hybrid_search(self, collection_name, **kwargs):
        self.calls.append(("hybrid_search", collection_name, kwargs))
        return [[{"id": 1, "score": 0.5, "entity": {"text": "alpha"}}]]

    def query(self, collection_name, **kwargs):
        self.calls.append(("query", collection_name, kwargs))
        return [{"id": 1, "text": "alpha"}]

    def get(self, collection_name, **kwargs):
        self.calls.append(("get", collection_name, kwargs))
        return [{"id": 1, "text": "alpha"}]

    def delete(self, collection_name, **kwargs):
        self.calls.append(("delete", collection_name, kwargs))
        return {"delete_count": 1}

    def create_alias(self, collection_name, alias):
        self.calls.append(("create_alias", collection_name, alias))

    def list_aliases(self, collection_name=None, include_details=False):
        self.calls.append(("list_aliases", collection_name, include_details))
        return [{"alias": "items_live", "collection_name": "items"}] if include_details else ["items_live"]

    def describe_alias(self, alias):
        self.calls.append(("describe_alias", alias))
        return {"alias": alias, "collection_name": "items"}

    def drop_alias(self, alias):
        self.calls.append(("drop_alias", alias))

    def create_partition(self, collection_name, partition_name):
        self.calls.append(("create_partition", collection_name, partition_name))

    def list_partitions(self, collection_name):
        self.calls.append(("list_partitions", collection_name))
        return ["p1"]

    def drop_partition(self, collection_name, partition_name):
        self.calls.append(("drop_partition", collection_name, partition_name))
        return {"delete_count": 1}


class FakeSchema:
    def __init__(self):
        self.fields = []

    def add_field(self, **kwargs):
        self.fields.append(kwargs)


class McpServerTest(unittest.TestCase):
    def setUp(self):
        FakeFastMCP.instances = []
        self.original_load_fastmcp = mcp_server._load_fastmcp
        mcp_server._load_fastmcp = lambda: FakeFastMCP

    def tearDown(self):
        mcp_server._load_fastmcp = self.original_load_fastmcp

    def test_create_server_registers_vastbase_tools_and_resources(self):
        client = FakeClient()
        server = mcp_server.create_server(client)

        self.assertIs(server, FakeFastMCP.instances[0])
        self.assertEqual(server.name, "Vastbase G100 MCP")
        self.assertIn("vastbase_search", server.tools)
        self.assertIn("vastbase_create_collection", server.tools)
        self.assertIn("vastbase://collections/{collection_name}", server.resources)

    def test_collection_tool_builds_schema_and_delegates_to_sdk(self):
        client = FakeClient()
        server = mcp_server.create_server(client)

        result = server.tools["vastbase_create_collection"](
            "items",
            fields=[
                {"name": "id", "dtype": "INT64", "is_primary": True},
                {"name": "embedding", "dtype": "FLOAT_VECTOR", "dim": 3},
            ],
            vector_field_name="embedding",
            overwrite=True,
            enable_dynamic_field=True,
        )

        self.assertEqual(result, {"ok": True, "collection_name": "items"})
        self.assertEqual(client.calls[0], ("create_schema", True))
        call_name, kwargs = client.calls[1]
        self.assertEqual(call_name, "create_collection")
        self.assertEqual(kwargs["collection_name"], "items")
        self.assertEqual(kwargs["vector_field_name"], "embedding")
        self.assertTrue(kwargs["overwrite"])
        self.assertEqual(len(kwargs["schema"].fields), 2)

    def test_search_query_and_resource_tools_delegate_to_sdk(self):
        client = FakeClient()
        server = mcp_server.create_server(client)

        hits = server.tools["vastbase_search"](
            "items",
            data=[[1, 2, 3]],
            output_fields=["text"],
            filter='text == "alpha"',
            limit=1,
        )
        rows = server.tools["vastbase_query"]("items", ids=[1], output_fields=["id", "text"])
        resource = server.resources["vastbase://collections/{collection_name}"]("items")

        self.assertEqual(hits[0][0]["id"], 1)
        self.assertEqual(rows, [{"id": 1, "text": "alpha"}])
        self.assertIn('"collection_name":"items"', resource)
        self.assertIn(
            (
                "search",
                "items",
                {
                    "data": [[1, 2, 3]],
                    "filter": 'text == "alpha"',
                    "limit": 1,
                    "output_fields": ["text"],
                    "search_params": None,
                    "anns_field": "vector",
                    "vector_field_name": None,
                    "primary_field_name": "id",
                    "metric_type": "COSINE",
                    "dimension": None,
                    "partition_name": None,
                    "partition_names": None,
                },
            ),
            client.calls,
        )

    def test_check_version_validates_required_length(self):
        client = FakeClient()
        server = mcp_server.create_server(client)

        self.assertTrue(server.tools["vastbase_check_vb_version"]([3, 0, 9, 1]))
        with self.assertRaises(ValueError):
            server.tools["vastbase_check_vb_version"]([3, 0, 9])

    def test_main_runs_server_with_requested_transport(self):
        original_create_server = mcp_server.create_server
        try:
            server = FakeFastMCP("test")
            mcp_server.create_server = lambda name="Vastbase G100 MCP": server

            mcp_server.main(["--transport", "stdio", "--name", "custom"])

            self.assertEqual(server.runs, ["stdio"])
        finally:
            mcp_server.create_server = original_create_server


if __name__ == "__main__":
    unittest.main()
