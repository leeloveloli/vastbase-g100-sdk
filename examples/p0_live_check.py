from __future__ import annotations

import os

from vastbase_g100 import VastbaseG100Client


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
    collection = os.environ.get("VASTBASE_TEST_COLLECTION", "vb_sdk_p0_live")
    client.drop_collection(collection, if_exists=True)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 64},
    )
    client.create_collection(
        collection,
        dimension=3,
        extra_fields={"text": "TEXT", "category": "TEXT", "score": "INTEGER"},
        index_params=index_params,
    )
    print("created_with_index_params")
    print(
        client.insert(
            collection,
            [
                {"id": 1, "vector": [1, 0, 0], "text": "alpha", "category": "a", "score": 10},
                {"id": 2, "vector": [0, 1, 0], "text": "beta", "category": "b", "score": 20},
                {"id": 3, "vector": [2, 0, 0], "text": "gamma", "category": "a", "score": 30},
            ],
        )
    )
    print(
        "query_filter",
        client.query(collection, filter='category == "a" and score >= 10', output_fields=["id", "text"], limit=10),
    )
    print(
        "search_filter",
        client.search(collection, [[1, 0, 0]], metric_type="COSINE", filter='category in ["a"]', output_fields=["text"], limit=3),
    )
    print("ip_order", client.search(collection, [[1, 0, 0]], metric_type="IP", output_fields=["text"], limit=3))
    print("delete_filter", client.delete(collection, filter='text like "b%"'))
    print("get_after_delete", client.get(collection, [1, 2, 3], output_fields=["id", "text"]))

    client.drop_collection(collection, if_exists=True)
    client.close()


if __name__ == "__main__":
    main()
