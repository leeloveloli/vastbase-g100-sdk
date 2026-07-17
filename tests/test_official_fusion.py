import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SRC = ROOT / "guanfang" / "pyvastbase_official_src"
if not OFFICIAL_SRC.exists():
    raise unittest.SkipTest("optional pyvastbase comparison source is not included in the public copy")
sys.path.insert(0, str(OFFICIAL_SRC))

from pyvastbase import (  # noqa: E402
    BaseEmbeddingFunction,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    RerankResult,
    compile_safe_expr,
)
from pyvastbase.core.exceptions import ExpressionError  # noqa: E402
from pyvastbase.core.mutation_result import MutationResult, MutationResultWrapper  # noqa: E402


class FakeCursor:
    def __init__(self, rows, columns):
        self._rows = rows
        self.description = [(column,) for column in columns]

    def fetchall(self):
        return self._rows


class FakeConnectionHandle:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


class FakeConnection:
    is_connected = True

    def __init__(self, rows=None, columns=None):
        self.calls = []
        self.connection = FakeConnectionHandle()
        self.rows = rows or [(1,)]
        self.columns = columns or ["id"]

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return FakeCursor(self.rows, self.columns)


def make_collection():
    schema = CollectionSchema(
        name="items",
        fields=[
            FieldSchema("id", DataType.INT64, is_primary_key=True),
            FieldSchema("age", DataType.INT64),
            FieldSchema("status", DataType.VARCHAR, max_length=32),
        ],
    )
    collection = Collection("items", schema=schema)
    collection._conn = FakeConnection()
    return collection


class OfficialFusionTest(unittest.TestCase):
    def test_compile_safe_expr_parameterizes_milvus_filter(self):
        sql, params = compile_safe_expr(
            'age >= 18 and status == "ok"',
            static_fields={"age", "status"},
        )

        self.assertEqual(sql, '("age" >= %s AND "status" = %s)')
        self.assertEqual(params, (18, "ok"))

    def test_compile_safe_expr_rejects_unknown_fields(self):
        with self.assertRaises(ExpressionError):
            compile_safe_expr("unknown == 1", static_fields={"age"})

    def test_query_safe_expr_keeps_sql_parameterized(self):
        collection = make_collection()

        result = collection.query(
            safe_expr='age >= 18 and status == "ok"',
            output_fields=["id"],
        )

        self.assertEqual(result, [{"id": 1}])
        self.assertEqual(
            collection._conn.calls[0],
            (
                'SELECT "id" FROM "items" WHERE ("age" >= %s AND "status" = %s);',
                (18, "ok"),
            ),
        )

    def test_get_binds_primary_key_values(self):
        collection = make_collection()

        collection.get([1, 2], output_fields=["id"])

        self.assertEqual(
            collection._conn.calls[0],
            (
                'SELECT "id" FROM "items" WHERE "id" IN (%s, %s);',
                (1, 2),
            ),
        )

    def test_mutation_result_exposes_milvus_ids_alias(self):
        result = MutationResultWrapper(MutationResult(primary_keys=[1, 2], insert_count=2))

        self.assertEqual(
            result.to_milvus_dict(),
            {
                "ids": [1, 2],
                "primary_keys": [1, 2],
                "insert_count": 2,
                "delete_count": 0,
                "upsert_count": 0,
                "timestamp": result.timestamp,
                "acknowledge": True,
            },
        )

    def test_model_base_contracts_are_importable(self):
        class EchoEmbedding(BaseEmbeddingFunction):
            def encode_documents(self, documents):
                return [[len(document)] for document in documents]

        self.assertEqual(EchoEmbedding().encode_queries(["abc"]), [[3]])
        self.assertEqual(RerankResult("doc", 0.9, 1).to_dict(), {"text": "doc", "score": 0.9, "index": 1})

    def test_milvus_client_uri_normalization(self):
        kwargs = {}

        MilvusClient._normalize_uri("http://user:pass@127.0.0.1:19530/appdb", kwargs)

        self.assertEqual(
            kwargs,
            {
                "host": "127.0.0.1",
                "port": 19530,
                "user": "user",
                "password": "pass",
                "database": "appdb",
            },
        )


if __name__ == "__main__":
    unittest.main()
