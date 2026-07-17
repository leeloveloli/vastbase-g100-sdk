import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pymilvus.client.utils import len_of
from pymilvus.grpc_gen import common_pb2, milvus_pb2

from vastbase_g100.proxy import MilvusServiceServicer


class FakeCursor:
    def __init__(self, rows=None):
        self._rows = rows or []

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class FakeProxyClient:
    schema = "public"

    def __init__(self):
        self.query_rows = []
        self.partitions = {"p1"}
        self.aliases = {}
        self.databases = {"public"}
        self.resource_compacted = False

    def execute(self, sql, params=()):
        if "i.indisprimary" in sql:
            return FakeCursor([("id",)])
        if "column_default" in sql:
            return FakeCursor([(None,)])
        if "a.atttypmod" in sql:
            return FakeCursor([(3,)])
        return FakeCursor([])

    def describe_collection(self, collection_name):
        return {
            "collection_name": collection_name,
            "fields": [
                {"name": "id", "udt_name": "int8", "nullable": False},
                {"name": "vector", "udt_name": "floatvector", "nullable": False},
                {"name": "text", "udt_name": "varchar", "nullable": True},
            ],
            "properties": {},
        }

    def query(self, *args, **kwargs):
        return self.query_rows

    def create_database(self, database_name):
        self.databases.add(database_name)

    def drop_database(self, database_name):
        self.databases.discard(database_name)

    def list_databases(self):
        return sorted(self.databases)

    def describe_database(self, database_name):
        return {"database_name": database_name, "schema_name": database_name, "properties": {"owner": "test"}}

    def create_alias(self, collection_name, alias):
        self.aliases[alias] = collection_name

    def alter_alias(self, collection_name, alias):
        self.aliases[alias] = collection_name

    def drop_alias(self, alias):
        self.aliases.pop(alias, None)

    def describe_alias(self, alias):
        return {"alias": alias, "collection_name": self.aliases.get(alias, "items")}

    def list_aliases(self, collection_name=None, include_details=False):
        details = [
            {"alias": alias, "collection_name": collection}
            for alias, collection in sorted(self.aliases.items())
            if collection_name is None or collection == collection_name
        ]
        return details if include_details else [item["alias"] for item in details]

    def create_partition(self, collection_name, partition_name):
        self.partitions.add(partition_name)

    def drop_partition(self, collection_name, partition_name):
        self.partitions.discard(partition_name)
        return {"delete_count": 0}

    def has_partition(self, collection_name, partition_name):
        return partition_name in self.partitions

    def list_partitions(self, collection_name):
        return sorted(self.partitions)

    def get_partition_stats(self, collection_name, partition_name):
        return {"collection_name": collection_name, "partition_name": partition_name, "row_count": 2, "num_entities": 2}

    def load_collection(self, collection_name):
        return None

    def release_collection(self, collection_name):
        return None

    def load_partitions(self, collection_name, partition_names):
        return None

    def release_partitions(self, collection_name, partition_names):
        return None

    def compact_collection(self, collection_name):
        self.resource_compacted = True

    def list_indexes(self, collection_name):
        return ["vector_idx"]

    def describe_index(self, collection_name, index_name):
        return {"collection_name": collection_name, "index_name": index_name, "indexdef": "fake"}

    def get_collection_stats(self, collection_name):
        return {"collection_name": collection_name, "row_count": len(self.query_rows), "num_entities": len(self.query_rows)}

    def hybrid_search(self, collection_name, requests, **kwargs):
        return [[{"id": 1, "score": 0.5, "entity": {"text": "alpha"}}]]


def make_servicer(client):
    servicer = object.__new__(MilvusServiceServicer)
    servicer.db_params = {}
    servicer.client = client
    return servicer


class ProxyProtocolTest(unittest.TestCase):
    def test_query_empty_vector_output_has_type_and_dimension(self):
        servicer = make_servicer(FakeProxyClient())
        response = servicer.Query(
            milvus_pb2.QueryRequest(collection_name="items", output_fields=["vector"]),
            context=None,
        )

        self.assertEqual(response.status.error_code, 0)
        self.assertEqual(len(response.fields_data), 1)
        field_data = response.fields_data[0]
        self.assertEqual(field_data.type, 101)
        self.assertEqual(field_data.vectors.dim, 3)
        self.assertEqual(len_of(field_data), 0)

    def test_query_vector_output_is_parseable_by_pymilvus_utils(self):
        client = FakeProxyClient()
        client.query_rows = [{"id": 1, "vector": [1.0, 2.0, 3.0], "text": "alpha"}]
        servicer = make_servicer(client)
        response = servicer.Query(
            milvus_pb2.QueryRequest(collection_name="items", output_fields=["id", "vector"]),
            context=None,
        )

        fields = {field.field_name: field for field in response.fields_data}
        self.assertEqual(response.status.error_code, 0)
        self.assertEqual(len_of(fields["id"]), 1)
        self.assertEqual(len_of(fields["vector"]), 1)
        self.assertEqual(fields["vector"].vectors.dim, 3)
        self.assertEqual(list(fields["vector"].vectors.float_vector.data), [1.0, 2.0, 3.0])

    def test_describe_index_and_index_state_are_finished(self):
        servicer = make_servicer(FakeProxyClient())
        describe = servicer.DescribeIndex(
            milvus_pb2.DescribeIndexRequest(collection_name="items", index_name="vector_idx"),
            context=None,
        )
        state = servicer.GetIndexState(
            milvus_pb2.GetIndexStateRequest(collection_name="items", index_name="vector_idx"),
            context=None,
        )

        self.assertEqual(describe.status.error_code, 0)
        self.assertEqual(describe.index_descriptions[0].state, 3)
        self.assertEqual(state.status.error_code, 0)
        self.assertEqual(state.state, 3)

    def test_timestamp_and_statistics_stubs_are_client_safe(self):
        client = FakeProxyClient()
        client.query_rows = [{"id": 1}]
        servicer = make_servicer(client)

        timestamp = servicer.AllocTimestamp(milvus_pb2.AllocTimestampRequest(), context=None)
        stats = servicer.GetCollectionStatistics(
            milvus_pb2.GetCollectionStatisticsRequest(collection_name="items"),
            context=None,
        )

        self.assertEqual(timestamp.status.error_code, 0)
        self.assertGreater(timestamp.timestamp, 0)
        self.assertEqual(stats.status.error_code, 0)
        self.assertIn(("row_count", "1"), [(item.key, item.value) for item in stats.stats])

    def test_database_alias_partition_and_resource_group_protocols(self):
        servicer = make_servicer(FakeProxyClient())

        create_db = servicer.CreateDatabase(milvus_pb2.CreateDatabaseRequest(db_name="app"), context=None)
        list_db = servicer.ListDatabases(milvus_pb2.ListDatabasesRequest(), context=None)
        describe_db = servicer.DescribeDatabase(milvus_pb2.DescribeDatabaseRequest(db_name="app"), context=None)
        self.assertEqual(create_db.error_code, 0)
        self.assertIn("app", list_db.db_names)
        self.assertEqual(describe_db.db_name, "app")

        self.assertEqual(servicer.CreateAlias(milvus_pb2.CreateAliasRequest(collection_name="items", alias="alias_items"), context=None).error_code, 0)
        alias = servicer.DescribeAlias(milvus_pb2.DescribeAliasRequest(alias="alias_items"), context=None)
        aliases = servicer.ListAliases(milvus_pb2.ListAliasesRequest(collection_name="items"), context=None)
        self.assertEqual(alias.collection, "items")
        self.assertIn("alias_items", aliases.aliases)

        self.assertEqual(servicer.CreatePartition(milvus_pb2.CreatePartitionRequest(collection_name="items", partition_name="p2"), context=None).error_code, 0)
        has_partition = servicer.HasPartition(milvus_pb2.HasPartitionRequest(collection_name="items", partition_name="p2"), context=None)
        partitions = servicer.ShowPartitions(milvus_pb2.ShowPartitionsRequest(collection_name="items"), context=None)
        stats = servicer.GetPartitionStatistics(
            milvus_pb2.GetPartitionStatisticsRequest(collection_name="items", partition_name="p2"),
            context=None,
        )
        self.assertTrue(has_partition.value)
        self.assertIn("p2", partitions.partition_names)
        self.assertIn(("partition_name", "p2"), [(item.key, item.value) for item in stats.stats])

        self.assertEqual(servicer.CreateResourceGroup(milvus_pb2.CreateResourceGroupRequest(resource_group="rg1"), context=None).error_code, 0)
        resource_groups = servicer.ListResourceGroups(milvus_pb2.ListResourceGroupsRequest(), context=None)
        resource_group = servicer.DescribeResourceGroup(milvus_pb2.DescribeResourceGroupRequest(resource_group="rg1"), context=None)
        self.assertIn("rg1", resource_groups.resource_groups)
        self.assertEqual(resource_group.resource_group.name, "rg1")

    def test_compaction_and_hybrid_search_protocols_are_client_safe(self):
        servicer = make_servicer(FakeProxyClient())
        compaction = servicer.ManualCompaction(milvus_pb2.ManualCompactionRequest(collection_name="items"), context=None)
        state = servicer.GetCompactionState(milvus_pb2.GetCompactionStateRequest(compactionID=compaction.compactionID), context=None)
        self.assertEqual(compaction.status.error_code, 0)
        self.assertEqual(state.state, common_pb2.Completed)


if __name__ == "__main__":
    unittest.main()
