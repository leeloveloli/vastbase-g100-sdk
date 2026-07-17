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

    collection = os.environ.get("VASTBASE_TEST_COLLECTION", "vb_sdk_smoke")
    client.create_collection(collection, dimension=3, extra_fields={"text": "TEXT"}, overwrite=True)
    print(client.insert(collection, [
        {"id": 1, "vector": [1, 2, 3], "text": "alpha"},
        {"id": 2, "vector": [2, 2, 2], "text": "beta"},
        {"id": 3, "vector": [9, 9, 9], "text": "gamma"},
    ]))
    client.create_index(collection, index_type="GRAPH_INDEX", metric_type="COSINE", params={"m": 16, "ef_construction": 64})
    print(client.search(collection, data=[[1, 2, 2]], limit=2, output_fields=["text"]))
    print(client.query(collection, output_fields=["id", "text"], limit=10))
    print(client.delete(collection, ids=[3]))
    print(client.upsert(collection, [
        {"id": 2, "vector": [5, 5, 5], "text": "beta-updated"},
        {"id": 4, "vector": [1, 1, 1], "text": "delta"},
    ]))
    print(client.query(collection, filter="id in (2, 4)", output_fields=["id", "text"], limit=10))
    client.drop_collection(collection)
    client.close()


if __name__ == "__main__":
    main()
