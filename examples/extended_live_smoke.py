import os

from vastbase_g100 import VastbaseG100Client, WeightedRanker


def main():
    password = os.environ.get("VASTBASE_PASSWORD")
    connect_args = {
        "host": os.environ.get("VASTBASE_HOST", "/tmp"),
        "port": int(os.environ.get("VASTBASE_PORT", "15432")),
        "database": os.environ.get("VASTBASE_DATABASE", "postgres"),
        "user": os.environ.get("VASTBASE_USER", "your_user"),
        "schema": os.environ.get("VASTBASE_SCHEMA", "zhishiku"),
    }
    if password:
        connect_args["password"] = password

    schema_name = "vb_extended_smoke_schema"
    collection = "vb_extended_smoke"
    alias = "vb_extended_smoke_alias"

    client = VastbaseG100Client(**connect_args)
    try:
        client.create_database(schema_name)
        client.use_database(schema_name)
        client.create_collection(
            collection,
            dimension=3,
            extra_fields={
                "text": "TEXT",
                "category": "TEXT",
                "score": "INTEGER",
                "vector_b": "floatvector(3)",
            },
            enable_partitions=True,
            overwrite=True,
        )
        client.create_partition(collection, "p1")
        assert client.has_partition(collection, "p1")

        client.insert(
            collection,
            [
                {"id": 1, "vector": [1, 0, 0], "vector_b": [0, 1, 0], "text": "alpha fox document", "category": "animal", "score": 10},
                {"id": 2, "vector": [0, 1, 0], "vector_b": [1, 0, 0], "text": "beta dog note", "category": "animal", "score": 20},
            ],
            partition_name="p1",
        )
        client.insert(
            collection,
            [{"id": 3, "vector": [2, 0, 0], "vector_b": [0, 2, 0], "text": "gamma fox reference", "category": "animal", "score": 30}],
        )

        client.create_index(
            collection,
            field_name="vector",
            index_type="GRAPH_INDEX",
            metric_type="COSINE",
            params={"m": 8, "ef_construction": 32},
        )
        client.create_index(
            collection,
            field_name="text",
            index_type="FULLTEXT",
            params={"algorithms": "BM25"},
        )
        client.create_scalar_index(collection, "category")

        text_hits = client.text_search(
            collection,
            "fox",
            field_name="text",
            output_fields=["text", "category"],
            limit=3,
            highlight_fields=["text"],
        )
        assert text_hits and any("fox" in hit["entity"]["text"] for hit in text_hits)
        assert "_highlights" in text_hits[0]["entity"]

        hybrid_hits = client.hybrid_text_search(
            collection,
            data=[1, 0, 0],
            query_text="fox",
            text_field_name="text",
            output_fields=["text", "category"],
            limit=2,
            candidate_limit=3,
            ranker=WeightedRanker(0.7, 0.3),
        )
        assert hybrid_hits and hybrid_hits[0]

        mixed_hits = client.hybrid_search(
            collection,
            [
                {"data": [[1, 0, 0]], "anns_field": "vector", "limit": 3},
                {"query_text": "fox", "field_name": "text", "limit": 3, "highlight_fields": ["text"]},
            ],
            output_fields=["text", "category"],
            limit=2,
        )
        assert mixed_hits and mixed_hits[0]

        json_stats = client.get_partition_stats(collection, "p1")
        assert json_stats["num_entities"] == 2
        assert client.list_partitions(collection)

        client.create_alias(collection, alias)
        assert client.describe_alias(alias)["collection_name"] == collection
        assert client.query(alias, output_fields=["id"], limit=1)

        stats = client.get_collection_stats(collection)
        assert stats["num_entities"] == 3
        assert client.list_indexes(collection)

        client.analyze_table(collection)
        client.reindex_collection(collection)
        client.compact_collection(collection)

        client.drop_alias(alias)
        client.drop_collection(collection)
        client.drop_database(schema_name)
        print("Extended live smoke passed")
    finally:
        client.close()


if __name__ == "__main__":
    main()
