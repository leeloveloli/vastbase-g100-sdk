import argparse
import json
import logging
import struct
import sys
import time
from concurrent import futures
from typing import Any, Dict, List, Mapping, Optional, Sequence

import grpc
from pymilvus.grpc_gen import common_pb2, milvus_pb2, milvus_pb2_grpc, schema_pb2

from vastbase_g100.client import VastbaseG100Client
from vastbase_g100.errors import VastbaseFeatureError, VastbaseValidationError
from vastbase_g100.schema import DataType as SDKDataType

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("vastbase_g100_proxy")


def success_status() -> common_pb2.Status:
    return common_pb2.Status(error_code=0, reason="")


def error_status(code: int, reason: str) -> common_pb2.Status:
    return common_pb2.Status(error_code=code, reason=reason)


class MilvusServiceServicer(milvus_pb2_grpc.MilvusServiceServicer):
    def __init__(self, db_params: Dict[str, Any]) -> None:
        self.db_params = db_params
        # Connect to Vastbase G100
        self.client = VastbaseG100Client(**db_params)
        self._resource_groups = {"__default_resource_group"}
        logger.info("Successfully connected to Vastbase G100 database.")

    def _get_primary_key_name(self, table_name: str) -> Optional[str]:
        schema = self.client.schema or "public"
        try:
            cur = self.client.execute("""
                SELECT a.attname
                FROM pg_index i
                JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
                JOIN pg_class c ON i.indrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE n.nspname = %s AND c.relname = %s AND i.indisprimary
            """, (schema, table_name))
            row = cur.fetchone()
            if row:
                return str(row[0])
        except Exception as e:
            logger.warning(f"Failed to query primary key for table {table_name}: {e}")
        return None

    def _is_auto_id(self, table_name: str, pk_name: str) -> bool:
        schema = self.client.schema or "public"
        try:
            cur = self.client.execute("""
                SELECT column_default 
                FROM information_schema.columns 
                WHERE table_schema = %s AND table_name = %s AND column_name = %s
            """, (schema, table_name, pk_name))
            row = cur.fetchone()
            if row and row[0] and "nextval" in str(row[0]):
                return True
        except Exception as e:
            logger.warning(f"Failed to check auto_id for table {table_name}.{pk_name}: {e}")
        return False

    def _get_vector_dimension(self, table_name: str, column_name: str) -> Optional[int]:
        schema = self.client.schema or "public"
        try:
            cur = self.client.execute("""
                SELECT a.atttypmod 
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE n.nspname = %s AND c.relname = %s AND a.attname = %s
            """, (schema, table_name, column_name))
            row = cur.fetchone()
            if row and row[0] > 0:
                return int(row[0])
        except Exception as e:
            logger.warning(f"Failed to query dimension for {table_name}.{column_name}: {e}")
        return None

    def _get_collection_schema_types(self, collection_name: str) -> Dict[str, int]:
        try:
            desc = self.client.describe_collection(collection_name)
            pg_to_milvus = {
                "bool": 1,
                "boolean": 1,
                "int4": 4,
                "integer": 4,
                "int8": 5,
                "bigint": 5,
                "float4": 10,
                "real": 10,
                "float8": 11,
                "double precision": 11,
                "text": 21,
                "varchar": 21,
                "jsonb": 23,
                "floatvector": 101,
            }
            types = {}
            for f in desc.get("fields", []):
                if f["name"] in {"_partition", "$meta"}:
                    continue
                types[f["name"]] = pg_to_milvus.get(f["udt_name"], 21)
            return types
        except Exception as e:
            logger.warning(f"Failed to get schema types for {collection_name}: {e}")
            return {}

    def Connect(self, request: milvus_pb2.ConnectRequest, context: Any) -> milvus_pb2.ConnectResponse:
        logger.info("Connect")
        server_info = common_pb2.ServerInfo(
            build_tags="vastbase-g100-proxy",
            build_time="2026-05-22",
            git_commit="",
            go_version="",
            deploy_mode="standalone"
        )
        return milvus_pb2.ConnectResponse(
            status=success_status(),
            server_info=server_info,
            identifier=123456
        )

    def CreateCollection(self, request: milvus_pb2.CreateCollectionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"CreateCollection: {request.collection_name}")
            schema = schema_pb2.CollectionSchema()
            schema.ParseFromString(request.schema)

            fields_list = []
            primary_field_name = "id"
            vector_field_name = "vector"
            dimension = None
            auto_id = False
            id_type = "BIGINT"

            # DataType Mapping from schema_pb2.DataType enum to SDK DataType names
            type_map = {
                1: SDKDataType.BOOL,
                2: SDKDataType.INT32,
                3: SDKDataType.INT32,
                4: SDKDataType.INT32,
                5: SDKDataType.INT64,
                10: SDKDataType.FLOAT,
                11: SDKDataType.DOUBLE,
                20: SDKDataType.STRING,
                21: SDKDataType.VARCHAR,
                23: SDKDataType.JSON,
                101: SDKDataType.FLOAT_VECTOR,
            }

            for f in schema.fields:
                dtype = type_map.get(f.data_type)
                if not dtype:
                    if f.data_type == 100:
                        raise VastbaseFeatureError("BinaryVector is not supported by Vastbase G100")
                    elif f.data_type == 104:
                        raise VastbaseFeatureError("SparseFloatVector is not supported by Vastbase G100")
                    dtype = SDKDataType.VARCHAR

                dim = None
                for kv in f.type_params:
                    if kv.key == "dim":
                        dim = int(kv.value)

                if f.is_primary_key:
                    primary_field_name = f.name
                    auto_id = f.autoID or schema.autoID
                    id_type = "BIGINT" if dtype == SDKDataType.INT64 else "TEXT"

                if dtype == SDKDataType.FLOAT_VECTOR:
                    vector_field_name = f.name
                    dimension = dim

                from vastbase_g100.schema import FieldSchema
                fields_list.append(FieldSchema(
                    name=f.name,
                    dtype=dtype,
                    is_primary=f.is_primary_key,
                    auto_id=f.autoID,
                    dim=dim,
                    nullable=not f.is_primary_key
                ))

            self.client.create_collection(
                collection_name=request.collection_name,
                dimension=dimension,
                primary_field_name=primary_field_name,
                vector_field_name=vector_field_name,
                auto_id=auto_id,
                id_type=id_type,
                schema=fields_list,
                enable_dynamic_field=schema.enable_dynamic_field,
                enable_partitions=True,
            )
            return success_status()
        except Exception as e:
            logger.error(f"Error in CreateCollection: {e}", exc_info=True)
            return error_status(1, str(e))

    def DropCollection(self, request: milvus_pb2.DropCollectionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"DropCollection: {request.collection_name}")
            self.client.drop_collection(request.collection_name, if_exists=True)
            return success_status()
        except Exception as e:
            logger.error(f"Error in DropCollection: {e}", exc_info=True)
            return error_status(1, str(e))

    def HasCollection(self, request: milvus_pb2.HasCollectionRequest, context: Any) -> milvus_pb2.BoolResponse:
        try:
            logger.info(f"HasCollection: {request.collection_name}")
            exists = self.client.has_collection(request.collection_name)
            return milvus_pb2.BoolResponse(status=success_status(), value=exists)
        except Exception as e:
            logger.error(f"Error in HasCollection: {e}", exc_info=True)
            return milvus_pb2.BoolResponse(status=error_status(1, str(e)), value=False)

    def DescribeCollection(self, request: milvus_pb2.DescribeCollectionRequest, context: Any) -> milvus_pb2.DescribeCollectionResponse:
        try:
            logger.info(f"DescribeCollection: {request.collection_name}")
            desc = self.client.describe_collection(request.collection_name)
            
            pk_name = self._get_primary_key_name(request.collection_name) or "id"
            auto_id = self._is_auto_id(request.collection_name, pk_name)

            proto_fields = []
            
            # Map database type string back to Milvus DataType
            pg_to_milvus = {
                "bool": 1,             # Bool
                "boolean": 1,
                "int4": 4,             # Int32
                "integer": 4,
                "int8": 5,             # Int64
                "bigint": 5,
                "float4": 10,          # Float
                "real": 10,
                "float8": 11,          # Double
                "double precision": 11,
                "text": 21,            # VarChar
                "varchar": 21,
                "jsonb": 23,           # JSON
                "floatvector": 101,    # FloatVector
            }

            for f in desc["fields"]:
                col_name = f["name"]
                if col_name in {"_partition", "$meta"}:
                    continue
                udt_name = f["udt_name"]
                nullable = f["nullable"]

                dtype_val = pg_to_milvus.get(udt_name, 21) # fallback to VarChar

                field_schema = schema_pb2.FieldSchema(
                    name=col_name,
                    data_type=dtype_val,
                    is_primary_key=(col_name == pk_name),
                    nullable=nullable,
                )

                if col_name == pk_name:
                    field_schema.autoID = auto_id

                if dtype_val == 101: # FloatVector
                    dim = self._get_vector_dimension(request.collection_name, col_name)
                    if dim:
                        field_schema.type_params.append(common_pb2.KeyValuePair(key="dim", value=str(dim)))

                proto_fields.append(field_schema)

            schema = schema_pb2.CollectionSchema(
                name=request.collection_name,
                description=desc.get("description", ""),
                autoID=auto_id,
                fields=proto_fields,
                enable_dynamic_field=bool(desc.get("properties", {}).get("enable_dynamic_field", False))
            )

            return milvus_pb2.DescribeCollectionResponse(
                status=success_status(),
                schema=schema,
                collectionID=1,
                virtual_channel_names=[f"{request.collection_name}_vchannel_0"],
                physical_channel_names=[f"{request.collection_name}_pchannel_0"],
                shards_num=1,
            )
        except Exception as e:
            logger.error(f"Error in DescribeCollection: {e}", exc_info=True)
            return milvus_pb2.DescribeCollectionResponse(status=error_status(1, str(e)))

    def ShowCollections(self, request: milvus_pb2.ShowCollectionsRequest, context: Any) -> milvus_pb2.ShowCollectionsResponse:
        try:
            logger.info("ShowCollections")
            cols = self.client.list_collections()
            return milvus_pb2.ShowCollectionsResponse(
                status=success_status(),
                collection_names=cols,
                collection_ids=[1] * len(cols),
                created_timestamps=[0] * len(cols),
                created_utc_timestamps=[0] * len(cols),
            )
        except Exception as e:
            logger.error(f"Error in ShowCollections: {e}", exc_info=True)
            return milvus_pb2.ShowCollectionsResponse(status=error_status(1, str(e)))

    def CreateDatabase(self, request: milvus_pb2.CreateDatabaseRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"CreateDatabase: {request.db_name}")
            self.client.create_database(request.db_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in CreateDatabase: {e}", exc_info=True)
            return error_status(1, str(e))

    def DropDatabase(self, request: milvus_pb2.DropDatabaseRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"DropDatabase: {request.db_name}")
            self.client.drop_database(request.db_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in DropDatabase: {e}", exc_info=True)
            return error_status(1, str(e))

    def ListDatabases(self, request: milvus_pb2.ListDatabasesRequest, context: Any) -> milvus_pb2.ListDatabasesResponse:
        try:
            logger.info("ListDatabases")
            names = self.client.list_databases()
            return milvus_pb2.ListDatabasesResponse(
                status=success_status(),
                db_names=names,
                created_timestamp=[0] * len(names),
                db_ids=list(range(1, len(names) + 1)),
            )
        except Exception as e:
            logger.error(f"Error in ListDatabases: {e}", exc_info=True)
            return milvus_pb2.ListDatabasesResponse(status=error_status(1, str(e)))

    def DescribeDatabase(self, request: milvus_pb2.DescribeDatabaseRequest, context: Any) -> milvus_pb2.DescribeDatabaseResponse:
        try:
            logger.info(f"DescribeDatabase: {request.db_name}")
            desc = self.client.describe_database(request.db_name)
            properties = [
                common_pb2.KeyValuePair(key=str(key), value=str(value))
                for key, value in desc.get("properties", {}).items()
            ]
            return milvus_pb2.DescribeDatabaseResponse(
                status=success_status(),
                db_name=desc["database_name"],
                dbID=1,
                created_timestamp=0,
                properties=properties,
            )
        except Exception as e:
            logger.error(f"Error in DescribeDatabase: {e}", exc_info=True)
            return milvus_pb2.DescribeDatabaseResponse(status=error_status(1, str(e)))

    def CreateAlias(self, request: milvus_pb2.CreateAliasRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"CreateAlias: {request.alias} -> {request.collection_name}")
            self.client.create_alias(request.collection_name, request.alias)
            return success_status()
        except Exception as e:
            logger.error(f"Error in CreateAlias: {e}", exc_info=True)
            return error_status(1, str(e))

    def AlterAlias(self, request: milvus_pb2.AlterAliasRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"AlterAlias: {request.alias} -> {request.collection_name}")
            self.client.alter_alias(request.collection_name, request.alias)
            return success_status()
        except Exception as e:
            logger.error(f"Error in AlterAlias: {e}", exc_info=True)
            return error_status(1, str(e))

    def DropAlias(self, request: milvus_pb2.DropAliasRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"DropAlias: {request.alias}")
            self.client.drop_alias(request.alias)
            return success_status()
        except Exception as e:
            logger.error(f"Error in DropAlias: {e}", exc_info=True)
            return error_status(1, str(e))

    def DescribeAlias(self, request: milvus_pb2.DescribeAliasRequest, context: Any) -> milvus_pb2.DescribeAliasResponse:
        try:
            logger.info(f"DescribeAlias: {request.alias}")
            desc = self.client.describe_alias(request.alias)
            return milvus_pb2.DescribeAliasResponse(
                status=success_status(),
                db_name=request.db_name,
                alias=desc["alias"],
                collection=desc["collection_name"],
            )
        except Exception as e:
            logger.error(f"Error in DescribeAlias: {e}", exc_info=True)
            return milvus_pb2.DescribeAliasResponse(status=error_status(1, str(e)))

    def ListAliases(self, request: milvus_pb2.ListAliasesRequest, context: Any) -> milvus_pb2.ListAliasesResponse:
        try:
            logger.info(f"ListAliases: {request.collection_name}")
            aliases = self.client.list_aliases(request.collection_name or None, include_details=True)
            names = [item["alias"] for item in aliases]
            collection_name = request.collection_name or (aliases[0]["collection_name"] if aliases else "")
            return milvus_pb2.ListAliasesResponse(
                status=success_status(),
                db_name=request.db_name,
                collection_name=collection_name,
                aliases=names,
            )
        except Exception as e:
            logger.error(f"Error in ListAliases: {e}", exc_info=True)
            return milvus_pb2.ListAliasesResponse(status=error_status(1, str(e)))

    def CreatePartition(self, request: milvus_pb2.CreatePartitionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"CreatePartition: {request.collection_name}.{request.partition_name}")
            self.client.create_partition(request.collection_name, request.partition_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in CreatePartition: {e}", exc_info=True)
            return error_status(1, str(e))

    def DropPartition(self, request: milvus_pb2.DropPartitionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"DropPartition: {request.collection_name}.{request.partition_name}")
            self.client.drop_partition(request.collection_name, request.partition_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in DropPartition: {e}", exc_info=True)
            return error_status(1, str(e))

    def HasPartition(self, request: milvus_pb2.HasPartitionRequest, context: Any) -> milvus_pb2.BoolResponse:
        try:
            logger.info(f"HasPartition: {request.collection_name}.{request.partition_name}")
            return milvus_pb2.BoolResponse(
                status=success_status(),
                value=self.client.has_partition(request.collection_name, request.partition_name),
            )
        except Exception as e:
            logger.error(f"Error in HasPartition: {e}", exc_info=True)
            return milvus_pb2.BoolResponse(status=error_status(1, str(e)), value=False)

    def ShowPartitions(self, request: milvus_pb2.ShowPartitionsRequest, context: Any) -> milvus_pb2.ShowPartitionsResponse:
        try:
            logger.info(f"ShowPartitions: {request.collection_name}")
            names = self.client.list_partitions(request.collection_name)
            if request.partition_names:
                requested = set(request.partition_names)
                names = [name for name in names if name in requested]
            return milvus_pb2.ShowPartitionsResponse(
                status=success_status(),
                partition_names=names,
                partitionIDs=list(range(1, len(names) + 1)),
                created_timestamps=[0] * len(names),
                created_utc_timestamps=[0] * len(names),
                inMemory_percentages=[100] * len(names),
            )
        except Exception as e:
            logger.error(f"Error in ShowPartitions: {e}", exc_info=True)
            return milvus_pb2.ShowPartitionsResponse(status=error_status(1, str(e)))

    def LoadCollection(self, request: milvus_pb2.LoadCollectionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"LoadCollection: {request.collection_name}")
            self.client.load_collection(request.collection_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in LoadCollection: {e}", exc_info=True)
            return error_status(1, str(e))

    def ReleaseCollection(self, request: milvus_pb2.ReleaseCollectionRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"ReleaseCollection: {request.collection_name}")
            self.client.release_collection(request.collection_name)
            return success_status()
        except Exception as e:
            logger.error(f"Error in ReleaseCollection: {e}", exc_info=True)
            return error_status(1, str(e))

    def LoadPartitions(self, request: milvus_pb2.LoadPartitionsRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"LoadPartitions: {request.collection_name} {list(request.partition_names)}")
            self.client.load_partitions(request.collection_name, list(request.partition_names))
            return success_status()
        except Exception as e:
            logger.error(f"Error in LoadPartitions: {e}", exc_info=True)
            return error_status(1, str(e))

    def ReleasePartitions(self, request: milvus_pb2.ReleasePartitionsRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"ReleasePartitions: {request.collection_name} {list(request.partition_names)}")
            self.client.release_partitions(request.collection_name, list(request.partition_names))
            return success_status()
        except Exception as e:
            logger.error(f"Error in ReleasePartitions: {e}", exc_info=True)
            return error_status(1, str(e))

    def GetLoadState(self, request: milvus_pb2.GetLoadStateRequest, context: Any) -> milvus_pb2.GetLoadStateResponse:
        logger.info(f"GetLoadState: {request.collection_name} (Stub)")
        # 3 is LoadStateLoaded
        return milvus_pb2.GetLoadStateResponse(status=success_status(), state=3)

    def GetLoadingProgress(self, request: milvus_pb2.GetLoadingProgressRequest, context: Any) -> milvus_pb2.GetLoadingProgressResponse:
        logger.info(f"GetLoadingProgress: {request.collection_name} (Stub)")
        return milvus_pb2.GetLoadingProgressResponse(status=success_status(), progress=100, refresh_progress=100)

    def AllocTimestamp(self, request: milvus_pb2.AllocTimestampRequest, context: Any) -> milvus_pb2.AllocTimestampResponse:
        logger.info("AllocTimestamp (Stub)")
        return milvus_pb2.AllocTimestampResponse(status=success_status(), timestamp=int(time.time() * 1000) << 18)

    def GetFlushState(self, request: milvus_pb2.GetFlushStateRequest, context: Any) -> milvus_pb2.GetFlushStateResponse:
        logger.info("GetFlushState (Stub)")
        return milvus_pb2.GetFlushStateResponse(status=success_status(), flushed=True)

    def CreateIndex(self, request: milvus_pb2.CreateIndexRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"CreateIndex: {request.collection_name} on {request.field_name}")
            metric_type = "COSINE"
            index_type = "HNSW"
            params = {}

            for kv in request.extra_params:
                if kv.key == "metric_type":
                    metric_type = kv.value
                elif kv.key == "index_type":
                    index_type = kv.value
                elif kv.key == "params":
                    try:
                        params = json.loads(kv.value)
                    except Exception:
                        pass

            self.client.create_index(
                collection_name=request.collection_name,
                field_name=request.field_name,
                index_name=request.index_name or None,
                index_type=index_type,
                metric_type=metric_type,
                params=params,
            )
            return success_status()
        except Exception as e:
            logger.error(f"Error in CreateIndex: {e}", exc_info=True)
            return error_status(1, str(e))

    def DropIndex(self, request: milvus_pb2.DropIndexRequest, context: Any) -> common_pb2.Status:
        try:
            logger.info(f"DropIndex: {request.collection_name} {request.index_name}")
            self.client.drop_index(
                collection_name=request.collection_name,
                index_name=request.index_name or None,
                field_name=request.field_name,
            )
            return success_status()
        except Exception as e:
            logger.error(f"Error in DropIndex: {e}", exc_info=True)
            return error_status(1, str(e))

    def DescribeIndex(self, request: milvus_pb2.DescribeIndexRequest, context: Any) -> milvus_pb2.DescribeIndexResponse:
        try:
            logger.info(f"DescribeIndex: {request.collection_name} {request.index_name}")
            indexes = self.client.list_indexes(request.collection_name)
            index_infos = []
            
            for idx_name in indexes:
                if request.index_name and idx_name != request.index_name:
                    continue
                try:
                    desc = self.client.describe_index(request.collection_name, idx_name)
                    # Create an IndexDescription
                    info = milvus_pb2.IndexDescription(
                        index_name=idx_name,
                        field_name=request.field_name or "vector",
                        state=3,  # Finished
                    )
                    index_infos.append(info)
                except Exception:
                    pass

            return milvus_pb2.DescribeIndexResponse(
                status=success_status(),
                index_descriptions=index_infos
            )
        except Exception as e:
            logger.error(f"Error in DescribeIndex: {e}", exc_info=True)
            return milvus_pb2.DescribeIndexResponse(status=error_status(1, str(e)))

    def GetIndexState(self, request: milvus_pb2.GetIndexStateRequest, context: Any) -> milvus_pb2.GetIndexStateResponse:
        logger.info(f"GetIndexState: {request.collection_name} {request.index_name} (Stub)")
        return milvus_pb2.GetIndexStateResponse(status=success_status(), state=3)

    def GetIndexBuildProgress(self, request: milvus_pb2.GetIndexBuildProgressRequest, context: Any) -> milvus_pb2.GetIndexBuildProgressResponse:
        try:
            logger.info(f"GetIndexBuildProgress: {request.collection_name} {request.index_name}")
            stats = self.client.get_collection_stats(request.collection_name)
            total_rows = int(stats.get("row_count") or stats.get("num_entities") or 0)
            return milvus_pb2.GetIndexBuildProgressResponse(
                status=success_status(),
                indexed_rows=total_rows,
                total_rows=total_rows,
            )
        except Exception as e:
            logger.warning(f"Falling back to zero index build progress for {request.collection_name}: {e}")
            return milvus_pb2.GetIndexBuildProgressResponse(status=success_status(), indexed_rows=0, total_rows=0)

    def GetCollectionStatistics(self, request: milvus_pb2.GetCollectionStatisticsRequest, context: Any) -> milvus_pb2.GetCollectionStatisticsResponse:
        try:
            logger.info(f"GetCollectionStatistics: {request.collection_name}")
            stats = self.client.get_collection_stats(request.collection_name)
            pairs = [
                common_pb2.KeyValuePair(key=str(key), value=str(value))
                for key, value in stats.items()
                if key != "collection_name" and value is not None
            ]
            return milvus_pb2.GetCollectionStatisticsResponse(status=success_status(), stats=pairs)
        except Exception as e:
            logger.error(f"Error in GetCollectionStatistics: {e}", exc_info=True)
            return milvus_pb2.GetCollectionStatisticsResponse(status=error_status(1, str(e)))

    def GetPartitionStatistics(self, request: milvus_pb2.GetPartitionStatisticsRequest, context: Any) -> milvus_pb2.GetPartitionStatisticsResponse:
        try:
            logger.info(f"GetPartitionStatistics: {request.collection_name}.{request.partition_name}")
            stats = self.client.get_partition_stats(request.collection_name, request.partition_name)
            pairs = [
                common_pb2.KeyValuePair(key=str(key), value=str(value))
                for key, value in stats.items()
                if value is not None
            ]
            return milvus_pb2.GetPartitionStatisticsResponse(status=success_status(), stats=pairs)
        except Exception as e:
            logger.error(f"Error in GetPartitionStatistics: {e}", exc_info=True)
            return milvus_pb2.GetPartitionStatisticsResponse(status=error_status(1, str(e)))

    def GetIndexStatistics(self, request: milvus_pb2.GetIndexStatisticsRequest, context: Any) -> milvus_pb2.GetIndexStatisticsResponse:
        try:
            logger.info(f"GetIndexStatistics: {request.collection_name} {request.index_name}")
            indexes = self.client.list_indexes(request.collection_name)
            descriptions = []
            for idx_name in indexes:
                if request.index_name and idx_name != request.index_name:
                    continue
                descriptions.append(
                    milvus_pb2.IndexDescription(
                        index_name=idx_name,
                        field_name="vector",
                        state=3,
                    )
                )
            return milvus_pb2.GetIndexStatisticsResponse(status=success_status(), index_descriptions=descriptions)
        except Exception as e:
            logger.error(f"Error in GetIndexStatistics: {e}", exc_info=True)
            return milvus_pb2.GetIndexStatisticsResponse(status=error_status(1, str(e)))

    def ManualCompaction(self, request: milvus_pb2.ManualCompactionRequest, context: Any) -> milvus_pb2.ManualCompactionResponse:
        try:
            logger.info(f"ManualCompaction: {request.collection_name}")
            if request.collection_name:
                self.client.compact_collection(request.collection_name)
            return milvus_pb2.ManualCompactionResponse(status=success_status(), compactionID=int(time.time() * 1000), compactionPlanCount=1)
        except Exception as e:
            logger.error(f"Error in ManualCompaction: {e}", exc_info=True)
            return milvus_pb2.ManualCompactionResponse(status=error_status(1, str(e)))

    def GetCompactionState(self, request: milvus_pb2.GetCompactionStateRequest, context: Any) -> milvus_pb2.GetCompactionStateResponse:
        logger.info("GetCompactionState (Vastbase maintenance completed)")
        return milvus_pb2.GetCompactionStateResponse(
            status=success_status(),
            state=common_pb2.Completed,
            completedPlanNo=1,
        )

    def CreateResourceGroup(self, request: milvus_pb2.CreateResourceGroupRequest, context: Any) -> common_pb2.Status:
        logger.info(f"CreateResourceGroup: {request.resource_group} (compat metadata)")
        self._resource_group_set().add(request.resource_group)
        return success_status()

    def DropResourceGroup(self, request: milvus_pb2.DropResourceGroupRequest, context: Any) -> common_pb2.Status:
        logger.info(f"DropResourceGroup: {request.resource_group} (compat metadata)")
        if request.resource_group != "__default_resource_group":
            self._resource_group_set().discard(request.resource_group)
        return success_status()

    def ListResourceGroups(self, request: milvus_pb2.ListResourceGroupsRequest, context: Any) -> milvus_pb2.ListResourceGroupsResponse:
        logger.info("ListResourceGroups (compat metadata)")
        return milvus_pb2.ListResourceGroupsResponse(
            status=success_status(),
            resource_groups=sorted(self._resource_group_set()),
        )

    def DescribeResourceGroup(self, request: milvus_pb2.DescribeResourceGroupRequest, context: Any) -> milvus_pb2.DescribeResourceGroupResponse:
        logger.info(f"DescribeResourceGroup: {request.resource_group} (compat metadata)")
        name = request.resource_group or "__default_resource_group"
        self._resource_group_set().add(name)
        return milvus_pb2.DescribeResourceGroupResponse(
            status=success_status(),
            resource_group=milvus_pb2.ResourceGroup(
                name=name,
                capacity=0,
                num_available_node=0,
            ),
        )

    def UpdateResourceGroups(self, request: milvus_pb2.UpdateResourceGroupsRequest, context: Any) -> common_pb2.Status:
        logger.info("UpdateResourceGroups (compat metadata)")
        for entry in request.resource_groups:
            self._resource_group_set().add(entry.key)
        return success_status()

    def _resource_group_set(self) -> set[str]:
        if not hasattr(self, "_resource_groups"):
            self._resource_groups = {"__default_resource_group"}
        return self._resource_groups

    def _pivot_columnar_to_rows(self, fields_data: Sequence[schema_pb2.FieldData], num_rows: int) -> List[Dict[str, Any]]:
        rows = [{} for _ in range(num_rows)]
        for fd in fields_data:
            name = fd.field_name
            dtype = fd.type
            has_valid_data = len(fd.valid_data) > 0

            vals = []
            if fd.HasField("scalars"):
                s = fd.scalars
                if s.HasField("bool_data"):
                    vals = list(s.bool_data.data)
                elif s.HasField("int_data"):
                    vals = list(s.int_data.data)
                elif s.HasField("long_data"):
                    vals = list(s.long_data.data)
                elif s.HasField("float_data"):
                    vals = list(s.float_data.data)
                elif s.HasField("double_data"):
                    vals = list(s.double_data.data)
                elif s.HasField("string_data"):
                    vals = list(s.string_data.data)
                elif s.HasField("json_data"):
                    vals = [json.loads(x) for x in s.json_data.data]
            elif fd.HasField("vectors"):
                v = fd.vectors
                if v.HasField("float_vector"):
                    dim = v.dim
                    float_data = list(v.float_vector.data)
                    vals = [float_data[i * dim : (i + 1) * dim] for i in range(num_rows)]

            for i in range(num_rows):
                if has_valid_data and not fd.valid_data[i]:
                    rows[i][name] = None
                else:
                    if i < len(vals):
                        rows[i][name] = vals[i]
                    else:
                        rows[i][name] = None
        return rows

    def Insert(self, request: milvus_pb2.InsertRequest, context: Any) -> milvus_pb2.MutationResult:
        try:
            logger.info(f"Insert: {request.collection_name}, rows={request.num_rows}")
            rows = self._pivot_columnar_to_rows(request.fields_data, request.num_rows)
            res = self.client.insert(
                collection_name=request.collection_name,
                data=rows,
                partition_name=request.partition_name or None,
            )
            
            # Map result keys
            ids = res.get("ids", [])
            primary_keys = schema_pb2.IDs()
            if ids:
                if isinstance(ids[0], int):
                    primary_keys.int_id.data.extend(ids)
                else:
                    primary_keys.str_id.data.extend([str(x) for x in ids])

            return milvus_pb2.MutationResult(
                status=success_status(),
                insert_cnt=res.get("insert_count", len(ids)),
                IDs=primary_keys,
                succ_index=list(range(len(ids))),
            )
        except Exception as e:
            logger.error(f"Error in Insert: {e}", exc_info=True)
            return milvus_pb2.MutationResult(status=error_status(1, str(e)))

    def Upsert(self, request: milvus_pb2.UpsertRequest, context: Any) -> milvus_pb2.MutationResult:
        try:
            logger.info(f"Upsert: {request.collection_name}, rows={request.num_rows}")
            rows = self._pivot_columnar_to_rows(request.fields_data, request.num_rows)
            res = self.client.upsert(
                collection_name=request.collection_name,
                data=rows,
                partition_name=request.partition_name or None,
            )
            
            ids = res.get("ids", [])
            primary_keys = schema_pb2.IDs()
            if ids:
                if isinstance(ids[0], int):
                    primary_keys.int_id.data.extend(ids)
                else:
                    primary_keys.str_id.data.extend([str(x) for x in ids])

            return milvus_pb2.MutationResult(
                status=success_status(),
                upsert_cnt=res.get("upsert_count", len(ids)),
                IDs=primary_keys,
                succ_index=list(range(len(ids))),
            )
        except Exception as e:
            logger.error(f"Error in Upsert: {e}", exc_info=True)
            return milvus_pb2.MutationResult(status=error_status(1, str(e)))

    def Delete(self, request: milvus_pb2.DeleteRequest, context: Any) -> milvus_pb2.MutationResult:
        try:
            logger.info(f"Delete: {request.collection_name}, expr={request.expr}")
            res = self.client.delete(
                collection_name=request.collection_name,
                filter=request.expr or None,
                partition_name=request.partition_name or None,
            )
            
            ids = res.get("ids", [])
            primary_keys = schema_pb2.IDs()
            if ids:
                if isinstance(ids[0], int):
                    primary_keys.int_id.data.extend(ids)
                else:
                    primary_keys.str_id.data.extend([str(x) for x in ids])

            return milvus_pb2.MutationResult(
                status=success_status(),
                delete_cnt=res.get("delete_count", len(ids)),
                IDs=primary_keys,
            )
        except Exception as e:
            logger.error(f"Error in Delete: {e}", exc_info=True)
            return milvus_pb2.MutationResult(status=error_status(1, str(e)))

    def _build_field_data(
        self,
        field_name: str,
        values: List[Any],
        forced_type: Optional[int] = None,
        forced_dim: Optional[int] = None,
    ) -> schema_pb2.FieldData:
        fd = schema_pb2.FieldData(field_name=field_name)
        
        # Infer type
        if forced_type is not None:
            dtype = forced_type
        else:
            dtype = 21 # VarChar default
            if values:
                first_val = next((v for v in values if v is not None), None)
                if first_val is not None:
                    if isinstance(first_val, bool):
                        dtype = 1
                    elif isinstance(first_val, int):
                        dtype = 5
                    elif isinstance(first_val, float):
                        dtype = 11
                    elif isinstance(first_val, (dict, list)):
                        dtype = 23
                    elif isinstance(first_val, str):
                        dtype = 21

        fd.type = dtype

        has_nones = any(v is None for v in values)
        if has_nones:
            fd.valid_data.extend([v is not None for v in values])

        if dtype == 101:
            vectors = []
            for value in values:
                if value is None:
                    vectors.append(None)
                    continue
                if hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, (str, bytes, bytearray)):
                    raise VastbaseValidationError(f"vector field {field_name!r} must contain vector values")
                try:
                    vectors.append([float(x) for x in value])
                except TypeError as exc:
                    raise VastbaseValidationError(f"vector field {field_name!r} must contain vector values") from exc

            first_vector = next((v for v in vectors if v is not None), None)
            dim = forced_dim or (len(first_vector) if first_vector is not None else 1)
            fd.vectors.dim = int(dim)
            for vector in vectors:
                if vector is None:
                    fd.vectors.float_vector.data.extend([0.0] * int(dim))
                    continue
                if len(vector) != int(dim):
                    raise VastbaseValidationError(f"vector field {field_name!r} has inconsistent dimensions")
                fd.vectors.float_vector.data.extend(vector)
            return fd

        clean_values = []
        for v in values:
            if v is not None:
                clean_values.append(v)
            else:
                if dtype == 1:
                    clean_values.append(False)
                elif dtype in {2, 3, 4, 5}:
                    clean_values.append(0)
                elif dtype in {10, 11}:
                    clean_values.append(0.0)
                elif dtype == 23:
                    clean_values.append({})
                else:
                    clean_values.append("")

        if dtype == 1:
            fd.scalars.bool_data.data.extend(clean_values)
        elif dtype in {2, 3, 4}:
            fd.scalars.int_data.data.extend(clean_values)
        elif dtype == 5:
            fd.scalars.long_data.data.extend(clean_values)
        elif dtype == 10:
            fd.scalars.float_data.data.extend(clean_values)
        elif dtype == 11:
            fd.scalars.double_data.data.extend(clean_values)
        elif dtype in {20, 21}:
            fd.scalars.string_data.data.extend(clean_values)
        elif dtype == 23:
            fd.scalars.json_data.data.extend([json.dumps(v, ensure_ascii=False) for v in clean_values])

        return fd

    def _decode_search_request(self, request: milvus_pb2.SearchRequest) -> tuple[list[list[float]], str, int, str, dict[str, Any]]:
        placeholder_group = common_pb2.PlaceholderGroup()
        placeholder_group.ParseFromString(request.placeholder_group)

        query_vectors = []
        for ph in placeholder_group.placeholders:
            for val_bytes in ph.values:
                dim = len(val_bytes) // 4
                query_vectors.append(list(struct.unpack(f"{dim}f", val_bytes)))

        anns_field = "vector"
        limit = 10
        metric_type = "COSINE"
        search_params: dict[str, Any] = {}
        for kv in request.search_params:
            if kv.key == "anns_field":
                anns_field = kv.value
            elif kv.key in {"topk", "limit"}:
                limit = int(kv.value)
            elif kv.key == "metric_type":
                metric_type = kv.value
            elif kv.key == "params":
                try:
                    inner = json.loads(kv.value)
                    if isinstance(inner, dict):
                        search_params.update(inner)
                except Exception:
                    pass
            else:
                search_params[kv.key] = kv.value
        return query_vectors, anns_field, limit, metric_type, search_params

    def Search(self, request: milvus_pb2.SearchRequest, context: Any) -> milvus_pb2.SearchResults:
        try:
            logger.info(f"Search: {request.collection_name}")
            query_vectors, anns_field, limit, metric_type, search_params = self._decode_search_request(request)

            res = self.client.search(
                collection_name=request.collection_name,
                data=query_vectors,
                anns_field=anns_field,
                limit=limit,
                output_fields=request.output_fields,
                filter=request.dsl or None,
                metric_type=metric_type,
                search_params=search_params,
                partition_names=request.partition_names,
            )

            # Build SearchResultData
            nq = len(query_vectors)
            scores = []
            ids = []
            topks = []

            # Pivot SDK structure to flat Milvus arrays
            for query_res in res:
                topks.append(len(query_res))
                for hit in query_res:
                    scores.append(hit["distance"])
                    ids.append(hit["id"])

            primary_keys = schema_pb2.IDs()
            if ids:
                if isinstance(ids[0], int):
                    primary_keys.int_id.data.extend(ids)
                else:
                    primary_keys.str_id.data.extend([str(x) for x in ids])

            # Prepare output fields_data
            output_fields_data = []
            out_fields = list(request.output_fields)
            if out_fields and "*" not in out_fields:
                schema_types = self._get_collection_schema_types(request.collection_name)
                for f_name in out_fields:
                    # Flatten the outputs for this field
                    flat_vals = []
                    for query_res in res:
                        for hit in query_res:
                            flat_vals.append(hit["entity"].get(f_name))
                    dtype = schema_types.get(f_name)
                    dim = self._get_vector_dimension(request.collection_name, f_name) if dtype == 101 else None
                    output_fields_data.append(self._build_field_data(f_name, flat_vals, forced_type=dtype, forced_dim=dim))

            res_data = schema_pb2.SearchResultData(
                num_queries=nq,
                top_k=limit,
                scores=scores,
                ids=primary_keys,
                topks=topks,
                fields_data=output_fields_data,
            )

            return milvus_pb2.SearchResults(
                status=success_status(),
                results=res_data,
            )
        except Exception as e:
            logger.error(f"Error in Search: {e}", exc_info=True)
            return milvus_pb2.SearchResults(status=error_status(1, str(e)))

    def HybridSearch(self, request: milvus_pb2.HybridSearchRequest, context: Any) -> milvus_pb2.SearchResults:
        try:
            logger.info(f"HybridSearch: {request.collection_name}")
            hybrid_requests = []
            request_limit = 10
            for search_request in request.requests:
                query_vectors, anns_field, limit, metric_type, search_params = self._decode_search_request(search_request)
                request_limit = max(request_limit, limit)
                hybrid_requests.append(
                    {
                        "data": query_vectors,
                        "anns_field": anns_field,
                        "metric_type": metric_type,
                        "limit": limit,
                        "expr": search_request.dsl or None,
                        "search_params": search_params,
                        "partition_names": list(search_request.partition_names or request.partition_names),
                    }
                )

            ranker: Any = "rrf"
            ranker_payload: dict[str, Any] = {}
            for kv in request.rank_params:
                if kv.key in {"k", "rrf_k"}:
                    ranker_payload["mode"] = "rrf"
                    ranker_payload["rrf_k"] = int(kv.value)
                elif kv.key == "weights":
                    ranker_payload["mode"] = "weighted"
                    ranker_payload["weights"] = json.loads(kv.value)
                elif kv.key == "params":
                    try:
                        params = json.loads(kv.value)
                        if isinstance(params, dict):
                            ranker_payload.update(params)
                    except Exception:
                        pass
            if ranker_payload:
                ranker = ranker_payload

            res = self.client.hybrid_search(
                request.collection_name,
                hybrid_requests,
                limit=request_limit,
                output_fields=request.output_fields,
                ranker=ranker,
            )

            hits = res[0] if res else []
            ids = [hit["id"] for hit in hits]
            scores = [float(hit.get("score", hit.get("distance", 0.0))) for hit in hits]
            primary_keys = schema_pb2.IDs()
            if ids:
                if isinstance(ids[0], int):
                    primary_keys.int_id.data.extend(ids)
                else:
                    primary_keys.str_id.data.extend([str(x) for x in ids])

            output_fields_data = []
            out_fields = list(request.output_fields)
            if out_fields and "*" not in out_fields:
                schema_types = self._get_collection_schema_types(request.collection_name)
                for f_name in out_fields:
                    flat_vals = [hit.get("entity", {}).get(f_name) for hit in hits]
                    dtype = schema_types.get(f_name)
                    dim = self._get_vector_dimension(request.collection_name, f_name) if dtype == 101 else None
                    output_fields_data.append(self._build_field_data(f_name, flat_vals, forced_type=dtype, forced_dim=dim))

            return milvus_pb2.SearchResults(
                status=success_status(),
                results=schema_pb2.SearchResultData(
                    num_queries=1,
                    top_k=request_limit,
                    scores=scores,
                    ids=primary_keys,
                    topks=[len(hits)],
                    fields_data=output_fields_data,
                ),
            )
        except Exception as e:
            logger.error(f"Error in HybridSearch: {e}", exc_info=True)
            return milvus_pb2.SearchResults(status=error_status(1, str(e)))

    def Query(self, request: milvus_pb2.QueryRequest, context: Any) -> milvus_pb2.QueryResults:
        try:
            logger.info(f"Query: {request.collection_name}")
            limit = None
            offset = None

            for kv in request.query_params:
                if kv.key == "limit":
                    limit = int(kv.value)
                elif kv.key == "offset":
                    offset = int(kv.value)

            res = self.client.query(
                collection_name=request.collection_name,
                filter=request.expr or None,
                output_fields=request.output_fields,
                limit=limit,
                offset=offset,
                partition_names=request.partition_names,
            )

            schema_types = self._get_collection_schema_types(request.collection_name)

            out_fields = list(request.output_fields)
            if not out_fields or "*" in out_fields:
                if res:
                    keys = set()
                    for row in res:
                        keys.update(row.keys())
                    out_fields = list(keys)
                else:
                    out_fields = list(schema_types.keys())

            fields_data = []
            for f_name in out_fields:
                vals = [row.get(f_name) for row in res] if res else []
                dtype = schema_types.get(f_name)
                dim = self._get_vector_dimension(request.collection_name, f_name) if dtype == 101 else None
                fields_data.append(self._build_field_data(f_name, vals, forced_type=dtype, forced_dim=dim))

            return milvus_pb2.QueryResults(
                status=success_status(),
                fields_data=fields_data,
            )
        except Exception as e:
            logger.error(f"Error in Query: {e}", exc_info=True)
            return milvus_pb2.QueryResults(status=error_status(1, str(e)))

    def Flush(self, request: milvus_pb2.FlushRequest, context: Any) -> milvus_pb2.FlushResponse:
        logger.info("Flush (Stub)")
        return milvus_pb2.FlushResponse(status=success_status())

    def CheckHealth(self, request: milvus_pb2.CheckHealthRequest, context: Any) -> milvus_pb2.CheckHealthResponse:
        return milvus_pb2.CheckHealthResponse(status=success_status(), is_healthy=True)

    def GetVersion(self, request: milvus_pb2.GetVersionRequest, context: Any) -> milvus_pb2.GetVersionResponse:
        return milvus_pb2.GetVersionResponse(status=success_status(), version="v2.4.0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Milvus-to-Vastbase gRPC Proxy Middleware")
    parser.add_argument("--host", default="0.0.0.0", help="Binding host address")
    parser.add_argument("--port", type=int, default=19530, help="Proxy binding port")
    parser.add_argument("--db-host", default="127.0.0.1", help="Target Vastbase G100 host")
    parser.add_argument("--db-port", type=int, default=15432, help="Target Vastbase G100 port")
    parser.add_argument("--db-name", default="postgres", help="Target Vastbase G100 database name")
    parser.add_argument("--db-user", default="vastbase", help="Target Vastbase G100 user")
    parser.add_argument("--db-password", default="", help="Target Vastbase G100 password")
    parser.add_argument("--db-schema", default="public", help="Target Vastbase G100 schema name")
    args = parser.parse_args()

    db_params = {
        "host": args.db_host,
        "port": args.db_port,
        "dbname": args.db_name,
        "user": args.db_user,
        "password": args.db_password,
        "schema": args.db_schema,
    }

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    servicer = MilvusServiceServicer(db_params)
    milvus_pb2_grpc.add_MilvusServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"{args.host}:{args.port}")
    server.start()
    logger.info(f"Milvus-to-Vastbase proxy server listening on {args.host}:{args.port}")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down proxy server...")
        server.stop(0)


if __name__ == "__main__":
    main()
