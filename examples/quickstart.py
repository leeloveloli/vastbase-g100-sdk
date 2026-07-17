from vastbase_g100 import VastbaseG100Client


def main() -> None:
    client = VastbaseG100Client(
        host="127.0.0.1",
        port=15432,
        database="postgres",
        user="your_user",
        password="change-me",
        schema="zhishiku",
    )
    client.create_collection("vb_sdk_items", dimension=3, extra_fields={"text": "TEXT"}, overwrite=True)
    client.insert(
        "vb_sdk_items",
        [
            {"id": 1, "vector": [1, 2, 3], "text": "first"},
            {"id": 2, "vector": [4, 5, 6], "text": "second"},
        ],
    )
    client.create_index("vb_sdk_items", index_type="GRAPH_INDEX", metric_type="COSINE")
    print(client.search("vb_sdk_items", data=[[1, 2, 2]], limit=2, output_fields=["text"]))
    client.close()


if __name__ == "__main__":
    main()
