from __future__ import annotations

import os

from vastbase_g100 import DataType, FieldSchema, VastbaseFeatureError, VastbaseG100Client


def main() -> None:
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

    client = VastbaseG100Client(**connect_args)
    collection = os.environ.get("VASTBASE_TEST_COLLECTION", "vb_sdk_p1p2_live")
    alias = os.environ.get("VASTBASE_TEST_ALIAS", "vb_p1_alias")

    try:
        client.drop_alias(alias)
    except Exception:
        pass
    client.drop_collection(collection, if_exists=True)

    client.create_collection(
        collection,
        dimension=3,
        extra_fields={"text": "TEXT", "score": "INTEGER", "vector_b": "floatvector(3)"},
        enable_dynamic_field=True,
        enable_partitions=True,
    )
    client.create_partition(collection, "p1")
    client.create_partition(collection, "p2")
    print("created_collection")
    print(
        client.bulk_insert(
            collection,
            [
                {"id": 1, "vector": [1, 0, 0], "vector_b": [0, 1, 0], "text": "alpha", "score": 10, "color": "red"},
                {"id": 2, "vector": [0, 1, 0], "vector_b": [1, 0, 0], "text": "beta", "score": 20, "color": "blue"},
            ],
            batch_size=1,
            partition_name="p1",
        )
    )
    print(
        client.insert(
            collection,
            {
                "id": 3,
                "vector": [2, 0, 0],
                "vector_b": [0, 2, 0],
                "text": "gamma",
                "score": 30,
                "$meta": {"color": "red", "shape": "round"},
            },
            partition_name="p2",
        )
    )
    print("partitions", client.list_partitions(collection))
    print(
        "dynamic_query",
        client.query(collection, filter='color == "red" and score >= 10', output_fields=["id", "text", "color"], limit=10),
    )
    print("meta_query", client.query(collection, filter='$meta.shape == "round"', output_fields=["id", "$meta.shape"], limit=10))
    print("partition_query", client.query(collection, partition_names=["p1"], output_fields=["id", "text"], limit=10))

    client.create_alias(collection, alias)
    print("alias_desc", client.describe_alias(alias))
    print("alias_query", client.query(alias, output_fields=["id", "text"], limit=2))
    print(
        "hybrid",
        client.hybrid_search(
            collection,
            [
                {"vector": [1, 0, 0], "anns_field": "vector", "metric_type": "COSINE", "weight": 1.0, "limit": 3},
                {"vector": [0, 1, 0], "anns_field": "vector_b", "metric_type": "COSINE", "weight": 0.5, "limit": 3},
            ],
            output_fields=["text"],
            limit=2,
        ),
    )
    print("load_state", client.get_load_state(collection), client.get_loading_progress(collection))
    try:
        FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR, dim=3).sql_type()
    except VastbaseFeatureError as exc:
        print("sparse_error", str(exc))
    print("drop_partition", client.drop_partition(collection, "p1"))
    print("after_drop_partition", client.query(collection, output_fields=["id", "text"], limit=10))

    client.drop_alias(alias)
    client.drop_collection(collection)
    client.close()


if __name__ == "__main__":
    main()
