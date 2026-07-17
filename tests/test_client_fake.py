import unittest
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vastbase_g100 import (
    AnnSearchRequest,
    AsyncMilvusClient,
    DataType,
    FieldSchema,
    Function,
    FunctionType,
    MilvusClient,
    RRFRanker,
    VastbaseFeatureError,
    VastbaseG100Client,
    VastbaseValidationError,
    WeightedRanker,
)
from vastbase_g100.model import RerankResult


class FakeEmbeddingFunction:
    def encode_documents(self, documents):
        return [[float(index + 1), 0.0, 0.0] for index, _ in enumerate(documents)]

    def encode_queries(self, queries):
        return [[0.0, float(index + 1), 0.0] for index, _ in enumerate(queries)]


class FakeRerankFunction:
    def __call__(self, query, documents, top_k=5):
        return [RerankResult(text=documents[0], score=0.99, index=0)]


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = []
        self.rowcount = 0
        self._rows = []

    def execute(self, sql, params=()):
        self.connection.calls.append((sql, tuple(params)))
        self.description = []
        self._rows = []
        if "SELECT vb_version()" in sql:
            self.description = [("vb_version",)]
            self._rows = [(self.connection.vb_version,)]
            self.rowcount = 1
        elif "bm25_search_highlight" in sql:
            self.description = [("bm25_search_highlight",)]
            self._rows = [("alpha <b>fox</b>",)]
            self.rowcount = 1
        elif "vectorbuffer_inspect" in sql:
            self.description = [("buffer_id",), ("table_name",), ("status",)]
            self._rows = [(7, "items", "ready")]
            self.rowcount = 1
        elif "bulkbuffer_inspect" in sql:
            self.description = [("buffer_id",), ("table_name",), ("size_bytes",)]
            self._rows = [(8, "items", 1024)]
            self.rowcount = 1
        elif "FROM information_schema.columns" in sql and "data_type" in sql:
            self.description = [("column_name",), ("data_type",), ("udt_name",), ("is_nullable",)]
            self._rows = [
                ("id", "bigint", "int8", "NO"),
                ("vector", "USER-DEFINED", "floatvector", "NO"),
                ("text", "text", "text", "YES"),
            ]
            self.rowcount = len(self._rows)
        elif "FROM information_schema.columns" in sql:
            self.description = [("column_name",), ("udt_name",)]
            self._rows = [("id", "int8"), ("vector", "floatvector"), ("text", "text")]
            self.rowcount = len(self._rows)
        elif "FROM pg_roles" in sql and "NOT rolcanlogin" in sql:
            self.description = [("rolname",)]
            self._rows = [("app_role",)]
            self.rowcount = 1
        elif "FROM pg_roles" in sql and "rolcanlogin" in sql:
            self.description = [("rolname",)]
            self._rows = [("reader",), ("writer",)]
            self.rowcount = 2
        elif "RETURNING" in sql:
            self.description = [("id",)]
            self._rows = [(row_id,) for row_id in self.connection.returning_ids]
            self.rowcount = len(self._rows)
        elif " AS distance" in sql:
            self.description = [("id",), ("distance",), ("text",)]
            self._rows = [(1, 0.1, "alpha")]
            self.rowcount = 1
        elif "bm25_score() AS score" in sql:
            self.description = [("id",), ("score",), ("text",)]
            self._rows = [(1, 2.5, "alpha fox")]
            self.rowcount = 1
        elif "COUNT(*) AS count" in sql:
            self.description = [("count",)]
            self._rows = [(1,)]
            self.rowcount = 1
        elif "pg_total_relation_size" in sql and "COUNT(*)::bigint" in sql:
            self.description = [("count",), ("total_bytes",), ("index_bytes",)]
            self._rows = [(2, 4096, 1024)]
            self.rowcount = 1
        elif "pg_relation_size" in sql and "estimated_rows" in sql:
            self.description = [("estimated_rows",), ("table_bytes",), ("total_bytes",)]
            self._rows = [(2, 2048, 4096)]
            self.rowcount = 1
        elif "FROM pg_stat_user_indexes" in sql:
            self.description = [("indexrelname",), ("idx_scan",), ("idx_tup_read",), ("idx_tup_fetch",), ("index_bytes",)]
            self._rows = [("items_vector_hnsw_idx", 3, 10, 8, 1024)]
            self.rowcount = 1
        elif "SELECT alias_name, collection_name" in sql:
            self.description = [("alias_name",), ("collection_name",)]
            self._rows = [("alias_items", "items")]
            self.rowcount = 1
        elif "SELECT partition_name" in sql:
            self.description = [("partition_name",)]
            self._rows = [("p1",)]
            self.rowcount = 1
        elif "SELECT DISTINCT" in sql:
            self.description = [("_partition",)]
            self._rows = [("p1",)]
            self.rowcount = 1
        elif sql.strip().startswith("SELECT") and 'WHERE "id" IN' in sql:
            self.description = [("id",), ("text",)]
            self._rows = [(2, "beta"), (1, "alpha")]
            self.rowcount = 2
        elif sql.strip().startswith("SELECT"):
            self.description = [("id",), ("text",)]
            self._rows = [(1, "alpha")]
            self.rowcount = 1
        elif sql.strip().startswith("DELETE"):
            self.rowcount = 1
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else (False,)

    def copy_expert(self, sql, file):
        self.connection.copy_calls.append((sql, file.getvalue()))
        self.rowcount = len([line for line in file.getvalue().splitlines() if line])


class FakeConnection:
    def __init__(self):
        self.calls = []
        self.copy_calls = []
        self.returning_ids = [1, 2]
        self.vb_version = "version:V3.0 (Build 9)\npatch:1"
        self.autocommit = False

    def cursor(self):
        return FakeCursor(self)

    def rollback(self):
        pass

    def close(self):
        pass


class ClientSqlTest(unittest.TestCase):
    def test_create_collection_sql(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT"}, overwrite=False)
        sql, params = conn.calls[-1]
        self.assertIn('CREATE TABLE IF NOT EXISTS "items"', sql)
        self.assertIn('"vector" floatvector(3) NOT NULL', sql)
        self.assertIn('"text" TEXT', sql)
        self.assertEqual(params, ())

    def test_insert_sql(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.insert("items", [{"id": 1, "vector": [1, 2, 3], "text": "alpha"}, {"id": 2, "vector": [4, 5, 6], "text": "beta"}])
        sql, params = conn.calls[-1]
        self.assertIn('INSERT INTO "items"', sql)
        self.assertIn("%s::floatvector", sql)
        self.assertEqual(params[1], "[1,2,3]")
        self.assertEqual(result["ids"], [1, 2])
        self.assertEqual(result["primary_keys"], [1, 2])

    def test_insert_can_call_embedding_function(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.insert(
            "items",
            [{"id": 1, "text": "alpha"}],
            embedding_function=FakeEmbeddingFunction(),
            embedding_field_name="text",
        )
        sql, params = conn.calls[-1]
        self.assertIn("%s::floatvector", sql)
        self.assertEqual(params[1], "[1,0,0]")

    def test_search_shape(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.search("items", data=[[1, 2, 3]], output_fields=["text"], filter='text == "alpha"')
        sql, params = conn.calls[-1]
        self.assertIn('WHERE ("text" = %s)', sql)
        self.assertIn('ORDER BY "vector" <=> %s::floatvector', sql)
        self.assertEqual(params[0], "[1,2,3]")
        self.assertEqual(params[1], "alpha")
        self.assertEqual(params[2], "[1,2,3]")
        self.assertEqual(result, [[{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}]])

    def test_search_can_embed_text_and_rerank_hits(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.search(
            "items",
            data=["alpha query"],
            output_fields=["text"],
            embedding_function=FakeEmbeddingFunction(),
            rerank_function=FakeRerankFunction(),
        )
        sql, params = conn.calls[-1]
        self.assertIn('ORDER BY "vector" <=> %s::floatvector', sql)
        self.assertEqual(params[0], "[0,1,0]")
        self.assertEqual(result[0][0]["rerank_score"], 0.99)

    def test_search_accepts_function_model_reranker_shape(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        def transport(url, payload, headers, timeout):
            self.assertTrue(url.endswith("/rerank"))
            self.assertEqual(payload["query"], "alpha query")
            return {"results": [{"index": 0, "score": 0.88}]}

        ranker = Function(
            name="tei_ranker",
            function_type=FunctionType.RERANK,
            input_field_names=["text"],
            params={
                "reranker": "model",
                "provider": "tei",
                "queries": ["alpha query"],
                "endpoint": "http://tei.local",
            },
        )
        from vastbase_g100.model.reranker import TEIRerankFunction

        result = client.search(
            "items",
            data=[[1, 2, 3]],
            output_fields=["text"],
            ranker=TEIRerankFunction("http://tei.local", transport=transport),
            query_texts=["alpha query"],
        )
        self.assertEqual(result[0][0]["rerank_score"], 0.88)
        self.assertEqual(ranker.function_type, FunctionType.RERANK)

    def test_search_range_params_filter_distance(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.search(
            "items",
            data=[[1, 2, 3]],
            metric_type="L2",
            output_fields=["text"],
            search_params={"params": {"radius": 1.0, "range_filter": 0.2}},
        )
        sql, params = conn.calls[-1]
        self.assertIn('("vector" <-> %s::floatvector) >= %s', sql)
        self.assertIn('("vector" <-> %s::floatvector) < %s', sql)
        self.assertEqual(params, ("[1,2,3]", "[1,2,3]", 0.2, "[1,2,3]", 1.0, "[1,2,3]", 10))

    def test_search_range_params_transform_cosine_score_bounds(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.search(
            "items",
            data=[[1, 2, 3]],
            metric_type="COSINE",
            search_params={"params": {"radius": 0.4, "range_filter": 0.6}},
        )
        _, params = conn.calls[-1]
        self.assertEqual(params, ("[1,2,3]", "[1,2,3]", 0.4, "[1,2,3]", 0.6, "[1,2,3]", 10))

    def test_search_range_params_reject_invalid_bounds(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        with self.assertRaises(VastbaseValidationError):
            client.search(
                "items",
                data=[[1, 2, 3]],
                metric_type="L2",
                search_params={"params": {"radius": 0.2, "range_filter": 1.0}},
            )

    def test_search_accepts_partition_name_and_group_by_field(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT", "doc_id": "TEXT"}, enable_partitions=True)
        client.search(
            "items",
            data=[[1, 2, 3]],
            output_fields=["text"],
            partition_name="p1",
            group_by_field="doc_id",
            group_size=2,
            limit=5,
        )
        sql, params = conn.calls[-1]
        self.assertIn("ROW_NUMBER() OVER", sql)
        self.assertIn('PARTITION BY "doc_id"', sql)
        self.assertIn("__vb_group_rank <= %s", sql)
        self.assertIn('"_partition" IN (%s)', sql)
        self.assertEqual(params, ("[1,2,3]", "[1,2,3]", "p1", 2, 5))

    def test_upsert_does_not_use_returning(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.upsert("items", [{"id": 2, "vector": [5, 5, 5], "text": "updated"}])
        sql, params = conn.calls[-1]
        self.assertIn("ON CONFLICT", sql)
        self.assertNotIn("RETURNING", sql)
        self.assertEqual(params[1], "[5,5,5]")
        self.assertEqual(result, {"upsert_count": 1, "ids": [2], "primary_keys": [2]})

    def test_upsert_partial_update_allows_missing_vector(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.upsert("items", [{"id": 2, "text": "updated"}], partial_update=True)
        sql, params = conn.calls[-1]
        self.assertIn("ON CONFLICT", sql)
        self.assertIn('COALESCE(EXCLUDED."text", "items"."text")', sql)
        self.assertNotIn("%s::floatvector", sql)
        self.assertEqual(params, (2, "updated"))
        self.assertEqual(result["primary_keys"], [2])

    def test_query_filter_is_parameterized(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.query("items", filter='text like "a%"', output_fields=["id", "text"], limit=5)
        sql, params = conn.calls[-1]
        self.assertIn('WHERE ("text" LIKE %s)', sql)
        self.assertEqual(params, ("a%", 5))
        self.assertEqual(result, [{"id": 1, "text": "alpha"}])

    def test_query_supports_count_and_star_output_fields(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        count_result = client.query("items", output_fields=["count(*)"])
        sql, _ = conn.calls[-1]
        self.assertIn("COUNT(*) AS count", sql)
        self.assertEqual(count_result, [{"count": 1}])

        client.query("items", output_fields=["*"])
        sql, _ = conn.calls[-1]
        self.assertIn("SELECT * FROM", sql)

    def test_query_iterator_batches_with_next_and_close(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        iterator = client.query_iterator("items", batch_size=1, limit=2, filter='text == "alpha"', output_fields=["id", "text"])

        self.assertEqual(iterator.next(), [{"id": 1, "text": "alpha"}])
        sql, params = conn.calls[-1]
        self.assertIn("LIMIT %s OFFSET %s", sql)
        self.assertEqual(params, ("alpha", 1, 0))
        self.assertEqual(iterator.next(), [{"id": 1, "text": "alpha"}])
        self.assertEqual(iterator.next(), [])
        iterator.close()
        self.assertEqual(iterator.next(), [])

    def test_search_iterator_batches_single_vector(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        iterator = client.search_iterator(
            "items",
            data=[1, 2, 3],
            batch_size=1,
            limit=2,
            output_fields=["text"],
            search_params={"metric_type": "IP", "params": {"ef": 20}},
            round_decimal=2,
        )

        self.assertEqual(iterator.next(), [{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}])
        sql, params = conn.calls[-1]
        self.assertIn('ORDER BY "vector" <#> %s::floatvector LIMIT %s OFFSET %s', sql)
        self.assertEqual(params[-2:], (1, 0))
        self.assertIn(("SET hnsw_ef_search = %s", (20,)), conn.calls)
        self.assertEqual(iterator.next(), [{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}])
        self.assertEqual(iterator.next(), [])

    def test_search_iterator_rejects_multiple_query_vectors(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        with self.assertRaises(VastbaseFeatureError):
            client.search_iterator("items", data=[[1, 2, 3], [2, 3, 4]])

    def test_delete_filter_is_parameterized(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.delete("items", ids=[1], filter='text == "alpha"')
        sql, params = conn.calls[-1]
        self.assertIn('WHERE "id" IN (%s) AND (("text" = %s))', sql)
        self.assertEqual(params, (1, "alpha"))
        self.assertEqual(result, {"delete_count": 1})

    def test_milvus_single_id_and_query_ids_syntax_is_accepted(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        client.search("items", [[1, 2, 3]], 'text == "alpha"', 1, ["text"])
        sql, params = conn.calls[-1]
        self.assertIn('WHERE ("text" = %s)', sql)
        self.assertEqual(params[-2:], ("[1,2,3]", 1))

        client.query("items", 'text == "alpha"', ["id", "text"])
        sql, params = conn.calls[-1]
        self.assertIn('WHERE ("text" = %s)', sql)
        self.assertEqual(params, ("alpha",))

        client.query("items", ids=1, output_fields=["id", "text"])
        sql, params = conn.calls[-1]
        self.assertIn('WHERE "id" IN (%s)', sql)
        self.assertEqual(params, (1,))

        client.get("items", 1, ["text"])
        sql, params = conn.calls[-1]
        self.assertIn('WHERE "id" IN (%s)', sql)
        self.assertEqual(params, (1,))

        client.delete("items", 1)
        sql, params = conn.calls[-1]
        self.assertIn('WHERE "id" IN (%s)', sql)
        self.assertEqual(params, (1,))

    def test_prepare_index_params_create_collection(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        index_params = client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE", params={"M": 16, "efConstruction": 64})
        client.create_collection("items", 3, index_params=index_params)
        index_sql, params = conn.calls[-1]
        self.assertIn('CREATE INDEX IF NOT EXISTS "items_vector_hnsw_idx"', index_sql)
        self.assertIn("USING hnsw", index_sql)
        self.assertIn("WITH (m=16, ef_construction=64)", index_sql)
        self.assertEqual(params, ())

    def test_milvus_index_param_syntax_is_accepted(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        index_params = client.prepare_index_params(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        client.create_index("items", index_params)
        index_sql, _ = conn.calls[-1]
        self.assertIn("USING graph_index", index_sql)

        index_params = client.prepare_index_params()
        index_params.add_index("vector", index_type="HNSW", metric_type="COSINE", params={"M": 16})
        client.create_index("items", index_params)
        index_sql, _ = conn.calls[-1]
        self.assertIn("USING hnsw", index_sql)

    def test_vector_index_params_cover_vastbase_index_types(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        client.create_index("items", index_type="GRAPH_INDEX", params={"quantizer": "rabitq", "parallel_workers": 2})
        sql, _ = conn.calls[-1]
        self.assertIn("USING graph_index", sql)
        self.assertIn("WITH (quantizer=rabitq, parallel_workers=2)", sql)

        client.create_index("items", index_type="DISKANN", params={"m": 32, "enable_quantization": True})
        sql, _ = conn.calls[-1]
        self.assertIn("USING diskann", sql)
        self.assertIn("WITH (m=32, enable_quantization=true)", sql)

        client.create_index("items", index_type="HYBRIDANN", params={"m": 16, "graph_magnitude_threshold": 20000})
        sql, _ = conn.calls[-1]
        self.assertIn("USING hybridann", sql)
        self.assertIn("WITH (m=16, graph_magnitude_threshold=20000)", sql)

    def test_dynamic_fields_are_folded_into_meta(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT"}, enable_dynamic_field=True)
        result = client.insert("items", [{"id": 1, "vector": [1, 2, 3], "text": "alpha", "color": "red"}])
        sql, params = conn.calls[-1]
        self.assertIn('"$meta"', sql)
        self.assertIn("%s::jsonb", sql)
        self.assertIn('{"color":"red"}', params)
        self.assertEqual(result["ids"], [1, 2])

    def test_dynamic_filter_and_output_fields(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT"}, enable_dynamic_field=True)
        client.query("items", filter='color == "red"', output_fields=["id", "color"], limit=5)
        sql, params = conn.calls[-1]
        self.assertIn('"$meta" ->> %s AS "color"', sql)
        self.assertIn('"$meta" ->> %s', sql)
        self.assertEqual(params, ("color", "color", "red", 5))

        client.query("items", filter="$meta.profile.age >= 18", output_fields=["$meta.profile.age"], limit=5)
        sql, params = conn.calls[-1]
        self.assertIn('"$meta" #>> %s AS "profile.age"', sql)
        self.assertIn('("$meta" #>> %s)::double precision >= %s', sql)
        self.assertEqual(params, (["profile", "age"], ["profile", "age"], 18, 5))

    def test_jsonb_index_and_contains_query(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_dynamic_field=True)
        client.create_jsonb_index("items")
        sql, params = conn.calls[-1]
        self.assertIn('CREATE INDEX IF NOT EXISTS "items_meta_jsonb_gin_idx"', sql)
        self.assertIn('USING gin ("$meta" jsonb_path_ops)', sql)
        self.assertEqual(params, ())

        client.query_json_contains("items", {"profile": {"tier": "gold"}}, output_fields=["id"], limit=3)
        sql, params = conn.calls[-1]
        self.assertIn('"$meta" @> %s::jsonb', sql)
        self.assertEqual(params, ('{"profile":{"tier":"gold"}}', 3))

    def test_text_match_and_phrase_match_filters(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        client.query("items", filter='TEXT_MATCH(text, "alpha fox")', output_fields=["id"])
        sql, params = conn.calls[-1]
        self.assertIn('"text" @~@ %s', sql)
        self.assertEqual(params, ("alpha fox",))

        client.query("items", filter='PHRASE_MATCH(text, "alpha fox")', output_fields=["id"])
        sql, params = conn.calls[-1]
        self.assertIn('"text" ILIKE %s', sql)
        self.assertEqual(params, ("%alpha fox%",))

    def test_fulltext_index_and_text_search(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_fulltext_index("items", field_name="text", params={"algorithms": "BM25", "coefficients": "b=0.75:k=1.2"})
        sql, params = conn.calls[-1]
        self.assertIn('USING fulltext ("text")', sql)
        self.assertIn("WITH (algorithms=BM25, coefficients='b=0.75:k=1.2')", sql)
        self.assertEqual(params, ())

        result = client.text_search(
            "items",
            "fox",
            field_name="text",
            output_fields=["text"],
            filter='text like "a%"',
            limit=3,
            highlight_fields=["text"],
        )
        sql, params = conn.calls[-1]
        self.assertIn('"text" @~@ %s', sql)
        self.assertIn("bm25_score() AS score", sql)
        self.assertEqual(params, ("a%", "fox", 3))
        self.assertEqual(result[0]["score"], 2.5)
        self.assertEqual(result[0]["entity"]["_highlights"]["text"], "alpha <mark>fox</mark>")

    def test_hybrid_text_search_and_text_request_fusion(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.hybrid_text_search(
            "items",
            data=[1, 2, 3],
            query_text="fox",
            output_fields=["text"],
            limit=1,
            candidate_limit=1,
        )
        self.assertEqual(result[0][0]["id"], 1)
        self.assertIn("score", result[0][0])

        fused = client.hybrid_search(
            "items",
            [
                {"data": [[1, 2, 3]], "limit": 1},
                {"query_text": "fox", "field_name": "text", "limit": 1},
            ],
            output_fields=["text"],
            limit=1,
        )
        self.assertEqual(fused[0][0]["id"], 1)

    def test_query_accepts_milvus_partition_name(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_partitions=True)
        client.query("items", partition_name="p1", output_fields=["id"])
        sql, params = conn.calls[-1]
        self.assertIn('"_partition" IN (%s)', sql)
        self.assertEqual(params, ("p1",))

    def test_partition_filter(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_partitions=True)
        client.insert("items", [{"id": 1, "vector": [1, 2, 3]}], partition_name="p1")
        sql, params = conn.calls[-1]
        self.assertIn('"_partition"', sql)
        self.assertIn("p1", params)
        client.query("items", partition_names=["p1"], output_fields=["id"])
        sql, params = conn.calls[-1]
        self.assertIn('"_partition" IN (%s)', sql)
        self.assertEqual(params, ("p1",))

    def test_drop_collection_field_sql_and_protected_fields(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT"}, enable_partitions=True, enable_dynamic_field=True)
        client.drop_collection_field("items", "text")
        sql, params = conn.calls[-1]
        self.assertIn('ALTER TABLE "items" DROP COLUMN IF EXISTS "text"', sql)
        self.assertEqual(params, ())

        for field in ["id", "vector", "_partition", "$meta"]:
            with self.assertRaises(VastbaseValidationError):
                client.drop_collection_field("items", field)

    def test_table_index_stats_and_maintenance_sql(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        stats = client.table_stats("items")
        sql, params = conn.calls[-1]
        self.assertIn("pg_relation_size", sql)
        self.assertEqual(params, ("public.items", "public.items", "public.items"))
        self.assertEqual(stats["estimated_rows"], 2)

        indexes = client.index_stats("items")
        sql, params = conn.calls[-1]
        self.assertIn("FROM pg_stat_user_indexes", sql)
        self.assertEqual(params, ("items",))
        self.assertEqual(indexes[0]["index_name"], "items_vector_hnsw_idx")
        self.assertEqual(indexes[0]["idx_scan"], 3)

        client.analyze_table("items")
        sql, params = conn.calls[-1]
        self.assertEqual(sql, 'ANALYZE "items"')
        self.assertEqual(params, ())

        client.reindex_collection("items")
        sql, params = conn.calls[-1]
        self.assertEqual(sql, 'REINDEX TABLE "items"')
        self.assertEqual(params, ())

        client.compact_collection("items")
        sql, params = conn.calls[-1]
        self.assertEqual(sql, 'VACUUM (ANALYZE) "items"')
        self.assertEqual(params, ())

    def test_partition_helpers(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_partitions=True)
        self.assertTrue(client.has_partition("items", "p1"))
        self.assertFalse(client.has_partition("items", "missing"))

        stats = client.get_partition_stats("items", "p1")
        sql, params = conn.calls[-1]
        self.assertIn("COUNT(*)::bigint", sql)
        self.assertIn('"_partition" = %s', sql)
        self.assertEqual(params, ("p1",))
        self.assertEqual(stats["partition_name"], "p1")
        self.assertEqual(stats["num_entities"], 1)

        client.load_partitions("items", ["p1"])
        client.release_partitions("items", ["p1"])
        with self.assertRaises(VastbaseValidationError):
            client.load_partitions("items", ["missing"])

    def test_delete_accepts_milvus_partition_name(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_partitions=True)
        result = client.delete("items", partition_name="p1")
        sql, params = conn.calls[-1]
        self.assertIn('"_partition" IN (%s)', sql)
        self.assertEqual(params, ("p1",))
        self.assertEqual(result, {"delete_count": 1})

    def test_alias_table_round_trip_sql(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_alias("items", "alias_items")
        self.assertEqual(client.describe_alias("alias_items"), {"alias": "alias_items", "collection_name": "items"})
        client.query("alias_items", output_fields=["id"])
        sql, _ = conn.calls[-1]
        self.assertIn('FROM "items"', sql)

        aliases = client.list_aliases(collection_name="items")
        sql, params = conn.calls[-1]
        self.assertIn("WHERE collection_name = %s", sql)
        self.assertEqual(params, ("items",))
        self.assertEqual(aliases, ["alias_items"])
        self.assertEqual(
            client.list_aliases(collection_name="items", include_details=True),
            [{"alias": "alias_items", "collection_name": "items"}],
        )

    def test_database_api_accepts_pymilvus_db_name_keyword(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        client.create_database(db_name="app")
        sql, _ = conn.calls[-1]
        self.assertIn('CREATE SCHEMA IF NOT EXISTS "app"', sql)

        client.using_database(db_name="app")
        self.assertEqual(client.schema, "app")
        sql, _ = conn.calls[-1]
        self.assertIn('SET search_path TO "app", public', sql)

        client.drop_database(db_name="app")
        sql, _ = conn.calls[-1]
        self.assertIn('DROP SCHEMA IF EXISTS "app" CASCADE', sql)

    def test_get_preserves_input_id_order_and_hides_sort_key(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.get("items", ids=[1, 2], output_fields=["text"])
        sql, params = conn.calls[-1]
        self.assertIn('SELECT "id", "text" FROM "items"', sql)
        self.assertEqual(params, (1, 2))
        self.assertEqual(result, [{"text": "alpha"}, {"text": "beta"}])

    def test_bulk_insert_batches(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.bulk_insert("items", [{"id": 1, "vector": [1, 2, 3]}, {"id": 2, "vector": [4, 5, 6]}], batch_size=1)
        self.assertEqual(result, {"insert_count": 4, "ids": [1, 2, 1, 2], "primary_keys": [1, 2, 1, 2]})

    def test_copy_insert_uses_copy_protocol(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, extra_fields={"text": "TEXT", "enabled": "BOOLEAN"}, enable_dynamic_field=True)
        result = client.copy_insert(
            "items",
            [
                {"id": 1, "vector": [1, 2, 3], "text": "alpha", "enabled": True, "color": "red"},
                {"id": 2, "vector": [4, 5, 6], "text": None, "enabled": False},
            ],
        )
        sql, payload = conn.copy_calls[-1]
        self.assertIn('COPY "items" ("id", "vector", "text", "enabled", "$meta") FROM STDIN', sql)
        self.assertIn('1,"[1,2,3]",alpha,true,"{""color"":""red""}"', payload)
        self.assertIn('2,"[4,5,6]",\\N,false,{}', payload)
        self.assertEqual(result, {"insert_count": 2, "ids": [1, 2], "primary_keys": [1, 2]})

    def test_hybrid_search_accepts_milvus_ranker_shapes(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        requests = [
            AnnSearchRequest(data=[[1, 2, 3]], anns_field="vector", param={"params": {"ef": 20}}, limit=1, expr='text == "alpha"'),
            AnnSearchRequest(data=[[2, 3, 4]], anns_field="vector", limit=1),
        ]
        result = client.hybrid_search("items", requests, ranker=WeightedRanker(0.25, 0.75), output_fields=["text"])
        self.assertEqual(result[0][0]["id"], 1)
        self.assertIn(("SET hnsw_ef_search = %s", (20,)), conn.calls)

        rrf_result = client.hybrid_search("items", [requests[0]], ranker=RRFRanker(k=10), output_fields=["text"])
        self.assertAlmostEqual(rrf_result[0][0]["score"], 1 / 11)

    def test_hybrid_search_accepts_pymilvus_req_alias_and_positional_ranker(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        request = AnnSearchRequest(
            data=[[1, 2, 3]],
            anns_field="vector",
            param={"params": {"ef": 20}},
            limit=1,
            expr='text == "alpha"',
            expr_params={},
        )
        result = client.hybrid_search("items", reqs=[request], ranker=WeightedRanker(1.0, norm_score=True), output_fields=["text"])
        self.assertEqual(result[0][0]["id"], 1)

        result = client.hybrid_search("items", [request], RRFRanker(k=10), output_fields=["text"])
        self.assertAlmostEqual(result[0][0]["score"], 1 / 11)

    def test_search_applies_highlighter_compat_shape(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        result = client.search(
            "items",
            [[1, 2, 3]],
            output_fields=["text"],
            highlighter={"highlight_query": ["alpha"], "pre_tags": ["<em>"], "post_tags": ["</em>"]},
        )
        self.assertEqual(result[0][0]["entity"]["_highlights"]["text"], "<em>alpha</em>")

    def test_timeout_maps_to_statement_timeout(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None, timeout=2)
        self.assertEqual(conn.calls[0], ("SET statement_timeout = %s", (2000,)))

        client.query("items", timeout=1)
        self.assertIn(("SET statement_timeout = %s", (1000,)), conn.calls)

    def test_hybrid_search_rejects_unknown_ranker(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        with self.assertRaises(VastbaseFeatureError):
            client.hybrid_search("items", [{"data": [[1, 2, 3]]}], ranker=object())

    def test_client_function_registry(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        fn = client.create_function(
            Function(
                name="openai_embed",
                function_type=FunctionType.TEXTEMBEDDING,
                input_field_names=["text"],
                output_field_names=["vector"],
                params={"provider": "openai", "model_name": "text-embedding-3-small"},
            )
        )
        self.assertEqual(client.list_functions(), [fn])
        client.drop_function("openai_embed")
        self.assertEqual(client.list_functions(), [])

    def test_hybrid_search_accepts_request_partition_name(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        client.create_collection("items", 3, enable_partitions=True)
        client.hybrid_search("items", [{"data": [[1, 2, 3]], "partition_name": "p1"}])
        sql, params = conn.calls[-1]
        self.assertIn('"_partition" IN (%s)', sql)
        self.assertEqual(params, ("[1,2,3]", "p1", "[1,2,3]", 10))

    def test_vb_version_is_cached_and_checked(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        version = client.get_vb_version()
        self.assertTrue(version["has_new_vector_types"])
        self.assertTrue(client.check_vb_version((3, 0, 9, 1)))
        self.assertFalse(client.check_vb_version((3, 0, 9, 2)))
        client.get_vb_version()
        self.assertEqual(sum(1 for sql, _ in conn.calls if "SELECT vb_version()" in sql), 1)

    def test_new_vector_types_require_supported_vastbase_version(self):
        conn = FakeConnection()
        conn.vb_version = "version:V3.0 (Build 8)\npatch:1"
        client = VastbaseG100Client(connection=conn, schema=None)
        schema = client.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("embedding", DataType.FLOAT16_VECTOR, dim=4)

        with self.assertRaises(VastbaseFeatureError):
            client.create_collection("half_items", schema=schema)

    def test_native_halfvector_create_insert_search_and_index(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        schema = client.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("embedding", DataType.FLOAT16_VECTOR, dim=4)

        client.create_collection("half_items", schema=schema)
        sql, _ = conn.calls[-1]
        self.assertIn('"embedding" halfvector(4) NOT NULL', sql)

        client.insert("half_items", [{"id": 1, "embedding": [1, 2, 3, 4]}], vector_field_name="embedding")
        sql, params = conn.calls[-1]
        self.assertIn("%s::halfvector", sql)
        self.assertEqual(params[1], "[1,2,3,4]")

        client.search("half_items", data=[[1, 2, 3, 4]], anns_field="embedding", dimension=4)
        sql, params = conn.calls[-1]
        self.assertIn("%s::halfvector", sql)
        self.assertEqual(params[0], "[1,2,3,4]")

        client.create_index("half_items", field_name="embedding", index_type="HNSW", metric_type="COSINE")
        sql, _ = conn.calls[-1]
        self.assertIn("halfvector_cosine_ops", sql)

    def test_native_sparsevector_create_insert_and_index(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)
        schema = client.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

        client.create_collection("sparse_items", schema=schema, vector_field_name="sparse")
        sql, _ = conn.calls[-1]
        self.assertIn('"sparse" sparsevector NOT NULL', sql)

        client.insert(
            "sparse_items",
            [{"id": 1, "sparse": {"indices": [0, 3], "values": [1, 2], "dim": 5}}],
            vector_field_name="sparse",
        )
        sql, params = conn.calls[-1]
        self.assertIn("%s::sparsevector", sql)
        self.assertEqual(params[1], "{0:1, 3:2}/5")

        client.create_index("sparse_items", field_name="sparse", index_type="HNSW", metric_type="IP")
        sql, _ = conn.calls[-1]
        self.assertIn("sparsevector_ip_ops", sql)

    def test_native_highlight_and_buffer_inspection(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        self.assertEqual(client.bm25_search_highlight("alpha fox", "fox"), "alpha <b>fox</b>")
        self.assertEqual(
            client.bm25_search_highlight(None, "fox", collection_name="items", field_name="text"),
            ["alpha <b>fox</b>"],
        )
        self.assertEqual(client.vectorbuffer_inspect(7), [{"buffer_id": 7, "table_name": "items", "status": "ready"}])
        self.assertEqual(client.bulkbuffer_inspect(), [{"buffer_id": 8, "table_name": "items", "size_bytes": 1024}])

    def test_user_role_and_privilege_sql(self):
        conn = FakeConnection()
        client = VastbaseG100Client(connection=conn, schema=None)

        client.create_user("reader", password="secret")
        sql, params = conn.calls[-1]
        self.assertIn('CREATE USER "reader" WITH PASSWORD %s', sql)
        self.assertEqual(params, ("secret",))

        client.reset_password(user="reader", new_password="updated")
        sql, params = conn.calls[-1]
        self.assertIn('ALTER USER "reader" WITH PASSWORD %s', sql)
        self.assertEqual(params, ("updated",))

        client.create_role("app_role")
        client.grant_role("app_role", "reader")
        sql, _ = conn.calls[-1]
        self.assertEqual(sql, 'GRANT "app_role" TO "reader"')

        client.grant_privilege("app_role", "COLLECTION", "SELECT", "items")
        sql, _ = conn.calls[-1]
        self.assertEqual(sql, 'GRANT SELECT ON TABLE "items" TO "app_role"')

        client.revoke("SELECT", "COLLECTION", "items", "app_role")
        sql, _ = conn.calls[-1]
        self.assertEqual(sql, 'REVOKE SELECT ON TABLE "items" FROM "app_role"')

        self.assertEqual(client.list_users(), ["reader", "writer"])
        self.assertEqual(client.list_roles(), ["app_role"])

    def test_p2_sparse_is_supported_and_binary_vectors_are_explicitly_unsupported(self):
        self.assertEqual(FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR, dim=3).sql_type(), "sparsevector")
        with self.assertRaises(VastbaseFeatureError):
            FieldSchema("binary", DataType.BINARY_VECTOR, dim=8).sql_type()
        with self.assertRaises(VastbaseFeatureError):
            FieldSchema("bfloat", DataType.BFLOAT16_VECTOR, dim=8).sql_type()


class MilvusCompatClientTest(unittest.TestCase):
    def test_milvus_client_inherits_supported_io_shapes(self):
        conn = FakeConnection()
        client = MilvusClient(connection=conn, schema=None)

        insert_result = client.insert(
            "items",
            [{"id": 1, "vector": [1, 2, 3], "text": "alpha"}],
        )
        search_result = client.search(
            "items",
            data=[[1, 2, 3]],
            output_fields=["text"],
            filter='text == "alpha"',
        )

        self.assertIsInstance(client, VastbaseG100Client)
        self.assertEqual(insert_result, {"insert_count": 2, "ids": [1, 2], "primary_keys": [1, 2]})
        self.assertEqual(search_result, [[{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}]])

    def test_async_milvus_client_wraps_supported_methods(self):
        async def run_case():
            conn = FakeConnection()
            client = AsyncMilvusClient(connection=conn, schema=None)
            insert_result = await client.insert("items", [{"id": 1, "vector": [1, 2, 3], "text": "alpha"}])
            search_result = await client.search("items", data=[[1, 2, 3]], output_fields=["text"])
            await client.close()
            return insert_result, search_result

        insert_result, search_result = asyncio.run(run_case())
        self.assertEqual(insert_result, {"insert_count": 2, "ids": [1, 2], "primary_keys": [1, 2]})
        self.assertEqual(search_result, [[{"id": 1, "distance": 0.1, "entity": {"text": "alpha"}}]])

    def test_milvus_client_accepts_milvus_connection_keywords(self):
        class CaptureMilvusClient(MilvusClient):
            def _connect(self, **params):
                self.connect_params = params
                return FakeConnection()

        client = CaptureMilvusClient(
            uri="http://127.0.0.1:15432",
            token="alice:secret",
            db_name="appdb",
            schema=None,
            register_vector=False,
        )

        self.assertIsNone(client.connect_params["uri"])
        self.assertEqual(client.connect_params["host"], "127.0.0.1")
        self.assertEqual(client.connect_params["port"], 15432)
        self.assertEqual(client.connect_params["database"], "appdb")
        self.assertEqual(client.connect_params["user"], "alice")
        self.assertEqual(client.connect_params["password"], "secret")


if __name__ == "__main__":
    unittest.main()
