import os
import sys
import time
from concurrent import futures
import grpc
from pymilvus import MilvusClient, DataType
from pymilvus.grpc_gen import milvus_pb2_grpc

from vastbase_g100.proxy import MilvusServiceServicer

def start_proxy(db_params, port=19530):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=5))
    servicer = MilvusServiceServicer(db_params)
    milvus_pb2_grpc.add_MilvusServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    print(f"Proxy server started on 127.0.0.1:{port}")
    return server

def main():
    # 1. Prepare db parameters from environment
    password = os.environ.get("VASTBASE_PASSWORD")
    db_params = {
        "host": os.environ.get("VASTBASE_HOST", "/tmp"),
        "port": int(os.environ.get("VASTBASE_PORT", "15432")),
        "dbname": os.environ.get("VASTBASE_DATABASE", "postgres"),
        "user": os.environ.get("VASTBASE_USER", "your_user"),
        "schema": os.environ.get("VASTBASE_SCHEMA", "zhishiku"),
    }
    if password:
        db_params["password"] = password

    # 2. Start proxy server
    proxy_port = 19530
    server = start_proxy(db_params, proxy_port)

    # Allow server to fully spin up
    time.sleep(1)

    try:
        # 3. Create MilvusClient
        print("Connecting to Proxy via MilvusClient...")
        client = MilvusClient(uri=f"http://127.0.0.1:{proxy_port}")

        collection_name = "proxy_smoke_test"

        # 4. Drop collection if exists
        if client.has_collection(collection_name):
            print(f"Dropping existing collection {collection_name}...")
            client.drop_collection(collection_name)

        # 5. Create collection
        print(f"Creating collection {collection_name}...")
        # Milvus schema definition
        schema = client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
            description="Proxy smoke test collection"
        )
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=3)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=100)

        # Create collection through client
        client.create_collection(
            collection_name=collection_name,
            schema=schema
        )

        # 6. Verify proxy control-plane compatibility
        partition_name = "p_extra"
        print(f"Creating logical partition {partition_name}...")
        client.create_partition(collection_name=collection_name, partition_name=partition_name)
        assert client.has_partition(collection_name=collection_name, partition_name=partition_name)

        alias_name = f"{collection_name}_alias"
        print(f"Creating alias {alias_name}...")
        client.create_alias(collection_name=collection_name, alias=alias_name)
        alias_desc = client.describe_alias(alias=alias_name)
        assert alias_desc.get("collection_name") == collection_name or alias_desc.get("collection") == collection_name

        # 7. Insert data
        print("Inserting data...")
        data = [
            {"id": 1, "vector": [1.0, 2.0, 3.0], "text": "alpha"},
            {"id": 2, "vector": [2.0, 2.0, 2.0], "text": "beta"},
            {"id": 3, "vector": [9.0, 9.0, 9.0], "text": "gamma"},
        ]
        res = client.insert(collection_name=collection_name, data=data)
        print("Insert result:", res)
        assert res["insert_count"] == 3

        # 8. Create Index
        print("Creating index...")
        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_name="vector_idx",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 64}
        )
        client.create_index(
            collection_name=collection_name,
            index_params=index_params
        )

        # 9. Query data
        print("Querying all data...")
        query_res = client.query(
            collection_name=collection_name,
            filter="",
            output_fields=["id", "text"]
        )
        print("Query results:", query_res)
        assert len(query_res) == 3

        # 10. Search data
        print("Searching data...")
        search_res = client.search(
            collection_name=collection_name,
            data=[[1.0, 2.0, 2.0]],
            anns_field="vector",
            limit=2,
            output_fields=["text"]
        )
        print("Search results:")
        for hits in search_res:
            for hit in hits:
                print(f"Hit: id={hit['id']}, distance={hit['distance']}, entity={hit['entity']}")
        
        assert len(search_res) == 1
        assert len(search_res[0]) == 2

        # 11. Upsert data (update beta, add delta)
        print("Upserting data...")
        upsert_data = [
            {"id": 2, "vector": [5.0, 5.0, 5.0], "text": "beta-updated"},
            {"id": 4, "vector": [1.0, 1.0, 1.0], "text": "delta"},
        ]
        res = client.upsert(collection_name=collection_name, data=upsert_data)
        print("Upsert result:", res)

        # Query to verify update
        query_res = client.query(
            collection_name=collection_name,
            filter="id in [2, 4]",
            output_fields=["id", "text"]
        )
        print("Query after upsert:", query_res)
        assert len(query_res) == 2
        # Check values
        texts = {r["id"]: r["text"] for r in query_res}
        assert texts[2] == "beta-updated"
        assert texts[4] == "delta"

        # 12. Delete data
        print("Deleting data with id 3...")
        client.delete(collection_name=collection_name, filter="id == 3")

        # Verify deletion
        query_res = client.query(
            collection_name=collection_name,
            filter="id == 3",
            output_fields=["id"]
        )
        print("Query after delete:", query_res)
        assert len(query_res) == 0

        # 13. Drop alias and collection
        print("Dropping alias...")
        client.drop_alias(alias=alias_name)

        print("Dropping collection...")
        client.drop_collection(collection_name)

        print("\nAll integration tests passed successfully via MilvusClient and Proxy!")

    finally:
        print("Stopping proxy server...")
        server.stop(0)

if __name__ == "__main__":
    main()
