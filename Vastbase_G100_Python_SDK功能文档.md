# Vastbase G100 Python SDK 功能文档

## 1. 文档目标

本文面向从 Milvus 迁移到 Vastbase G100 的 Python 应用开发者. SDK 提供 Milvus 风格的同步 API 和 `AsyncMilvusClient` awaitable 外观, 底层使用 Vastbase G100 的向量类型, 向量距离操作符, SQL 表, schema, JSONB 和索引能力.

核心目标:

- 保持常用业务输入输出形态: `insert`, `search`, `query`, `get`, `delete`, `upsert`, `hybrid_search`.
- 将机制一致的能力映射到 Vastbase SQL.
- 对底层机制不同的 Milvus 专有功能明确报错, 不伪装等价.

当前功能列表与 Milvus 对比:

| 功能域 | Milvus 原生能力 | 本 SDK / Proxy 当前状态 | 对比结论 |
| --- | --- | --- | --- |
| 接入层 | PyMilvus `MilvusClient`, `AsyncMilvusClient`, Milvus gRPC server | 支持 `MilvusClient` facade, `AsyncMilvusClient` awaitable 外观; 支持 `vastbase-g100-proxy` Milvus gRPC 入口 | 常见 LangChain/Dify/MilvusClient 接入可改连接到 Vastbase |
| Schema | 多标量字段, JSON, dynamic field, vector field | 支持标量列, JSONB `"$meta"`, `FLOAT_VECTOR`, `FLOAT16_VECTOR`, `INT8_VECTOR`, `SPARSE_FLOAT_VECTOR` 到 Vastbase 原生类型映射 | 常规 RAG schema 可迁移; binary/bfloat16 不伪装 |
| CRUD | collection, insert, upsert, query, get, delete, iterator | 已支持同步主链路, bulk insert, COPY insert | 常规业务链路可替代 |
| 向量检索 | ANN search, range search, group by search | 支持 COSINE/L2/IP, range/radius, 基础 group by | 使用 Vastbase 距离操作符和 SQL 窗口函数实现 |
| 模型接口 | `pymilvus.model` embedding/reranker, `FunctionType.TEXTEMBEDDING/RERANK` | 支持客户端侧 OpenAI-compatible/TEI embedding 和 TEI/vLLM rerank wrapper | 可覆盖应用层模型对接; 不等价 Milvus 服务端 Function pipeline |
| 索引 | HNSW, IVF, DiskANN, 量化, sparse/fulltext 等 | 映射 `hnsw`, `graph_index`, `ivfflat`, `ivfpq`, `diskann`, `hybridann`, `fulltext` | Vastbase 已有索引可映射; Milvus sparse/binary 索引不伪装 |
| 全文/BM25 | Analyzer, BM25 Function, sparse field, Highlighter | 支持 `create_fulltext_index()`, `text_search()`, BM25 score, 应用层高亮 | 文本检索可实现; 不是 Milvus Function/Highlighter 等价 |
| Hybrid | dense/sparse 多路召回, ranker, reranker | 支持多 dense RRF/加权融合; 支持 dense + BM25 融合 | 常见 hybrid RAG 可用; 不等价 Milvus server-side ranker |
| Partition/Alias/Database | partition, alias, database 控制面 | 支持逻辑 `_partition`, alias 元数据, schema 级 database 映射 | 可满足客户端工作流; 不等价 Milvus segment/partition 内核 |
| 统计维护 | stats, load/release, flush, compact | 支持 stats, analyze, reindex, `compact_collection()`; load/release/flush 为 client-safe no-op | 维护能力映射 Vastbase SQL; 不伪装 Milvus segment 生命周期 |
| 明确边界 | ResourceGroup, Function, consistency, time travel 等 | 明确不支持或仅返回兼容元数据 | 防止把 Milvus 分布式内核语义误认为 Vastbase 等价能力 |

## 2. 安装与导入

开发安装:

```bash
pip install -e .
```

生产使用时按包发布方式安装即可. 默认依赖 `psycopg2-binary`. 如果环境安装了官方向量适配包, SDK 会尝试注册向量类型, 但不强制依赖.

常规入口:

```python
from vastbase_g100 import VastbaseG100Client
```

Milvus 迁移入口:

```python
from vastbase_g100 import MilvusClient
```

`MilvusClient` 继承 `VastbaseG100Client`, 主要用于保持应用侧类名和常用连接参数习惯.

## 3. 快速迁移方式

原 Milvus 代码通常类似:

```python
from pymilvus import MilvusClient

client = MilvusClient(
    uri="http://127.0.0.1:19530",
    token="user:password",
    db_name="default",
)
```

迁移到 Vastbase:

```python
from vastbase_g100 import MilvusClient

client = MilvusClient(
    uri="http://127.0.0.1:15432",
    token="user:password",
    db_name="postgres",
    schema="zhishiku",
)
```

业务调用保持 Milvus 风格:

```python
client.insert("items", [
    {"id": 1, "vector": [0.1, 0.2, 0.3], "text": "hello"}
])

hits = client.search(
    collection_name="items",
    data=[[0.1, 0.2, 0.3]],
    limit=5,
    output_fields=["text"],
    filter='text like "h%"',
)
```

返回结构:

```python
[
    [
        {"id": 1, "distance": 0.01, "entity": {"text": "hello"}}
    ]
]
```

## 4. 客户端连接

`VastbaseG100Client` 支持:

```python
client = VastbaseG100Client(
    host="127.0.0.1",
    port=15432,
    database="postgres",
    user="user",
    password="password",
    schema="zhishiku",
    autocommit=True,
    connect_timeout=10,
)
```

`MilvusClient` 额外支持:

- `token="user:password"`: 拆分为 `user` 和 `password`.
- `db_name="postgres"`: 映射到 Vastbase database.
- `uri="http://host:port"` 或 `tcp://host:port`: 解析出 `host` 和 `port`.

也可以传入已有连接:

```python
client = VastbaseG100Client(connection=conn, schema=None)
```

上下文管理:

```python
with VastbaseG100Client(...) as client:
    client.list_collections()
```

## 5. 数据模型映射

| SDK 概念 | Vastbase 映射 |
| --- | --- |
| collection | SQL table |
| primary key | `BIGINT`, `BIGSERIAL`, 或 `TEXT` 主键 |
| vector field | `floatvector(dim)` |
| scalar field | SQL 标量列 |
| dynamic field | `"$meta" JSONB` |
| partition | `_partition` 逻辑列 |
| alias | SDK 元数据表 `__vastbase_g100_aliases` |
| database | Vastbase/PostgreSQL schema |

向量维度范围由 SDK 校验为 `[1, 16384]`.

## 6. Schema 与字段类型

可直接用 `extra_fields`:

```python
client.create_collection(
    "items",
    dimension=3,
    extra_fields={"text": "TEXT", "price": "DOUBLE PRECISION"},
)
```

也可用 Milvus 风格 schema:

```python
from vastbase_g100 import CollectionSchema, DataType

schema = CollectionSchema(enable_dynamic_field=True)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=3)
schema.add_field("text", DataType.VARCHAR)

client.create_collection("items", schema=schema)
```

支持的 `DataType`:

| DataType | SQL 映射 |
| --- | --- |
| `INT64` | `BIGINT` |
| `INT32` | `INTEGER` |
| `VARCHAR`, `STRING` | `TEXT` |
| `JSON` | `JSONB` |
| `FLOAT` | `REAL` |
| `DOUBLE` | `DOUBLE PRECISION` |
| `BOOL` | `BOOLEAN` |
| `FLOAT_VECTOR` | `floatvector(dim)` |
| `FLOAT16_VECTOR`, `HALF_VECTOR` | `halfvector(dim)`, 需要 Vastbase V3.0 Build 9 Patch 1+ |
| `INT8_VECTOR` | `int8vector(dim)`, 需要 Vastbase V3.0 Build 9 Patch 1+ |
| `SPARSE_FLOAT_VECTOR` | `sparsevector`, 需要 Vastbase V3.0 Build 9 Patch 1+ |

`BINARY_VECTOR` 和 `BFLOAT16_VECTOR` 当前明确不支持.

## 7. Collection 管理

创建 collection:

```python
client.create_collection(
    collection_name="items",
    dimension=768,
    primary_field_name="id",
    vector_field_name="vector",
    metric_type="COSINE",
    auto_id=False,
    id_type="BIGINT",
    extra_fields={"text": "TEXT"},
    overwrite=True,
)
```

常用方法:

| 方法 | 作用 |
| --- | --- |
| `create_collection()` | 创建向量表 |
| `list_collections()` | 列出当前 schema 下的 collection |
| `has_collection()` | 判断 collection 是否存在 |
| `describe_collection()` | 查看字段和 properties |
| `rename_collection()` | 重命名表 |
| `truncate_collection()` | 清空表数据 |
| `drop_collection()` | 删除表和相关 SDK 元数据 |
| `add_collection_field()` | 新增标量列 |
| `drop_collection_field()` | 删除标量列 |

受保护字段不能删除: 主键列, 向量列, 动态字段列, 分区列.

## 8. 索引能力

向量索引:

```python
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 64},
)

client.create_collection(
    "items",
    dimension=768,
    index_params=index_params,
)
```

或单独创建:

```python
client.create_index(
    "items",
    field_name="vector",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 64},
)
```

支持映射:

| index_type | Vastbase 索引 |
| --- | --- |
| `HNSW` | `hnsw` |
| `GRAPH_INDEX` | `graph_index` |
| `IVF_FLAT`, `IVFFLAT` | `ivfflat` |
| `IVF_PQ`, `IVFPQ` | `ivfpq` |
| `DISKANN` | `diskann` |
| `HYBRIDANN` | `hybridann` |
| `FULLTEXT`, `BM25` | `fulltext` |

常用索引参数映射:

| 索引 | 支持参数 |
| --- | --- |
| `HNSW`, `GRAPH_INDEX` | `M`/`m`, `efConstruction`/`ef_construction`, `parallel_workers` |
| `IVF_FLAT` | `nlist`/`ivf_nlist`, `parallel_workers` |
| `IVF_PQ` | `nlist`/`ivf_nlist`, `numSubQuantizers`/`num_subquantizers`, `nbits`, `by_residual`, `parallel_workers` |
| `DISKANN` | `occlusion_factor`, `enable_quantization`, `enable_subgraph`, `parallel_workers`, `m`, `ef_construction` |
| `HYBRIDANN` | `m`, `ef_construction`, `parallel_workers`, `fillfactor`, `vec_index_magnitudes`, `graph_magnitude_threshold` |
| `FULLTEXT`, `BM25` | `dicts`, `algorithms`, `coefficients`, `parallel_workers` |

距离映射:

| metric_type | 操作符 |
| --- | --- |
| `COSINE` | `<=>` |
| `L2`, `EUCLIDEAN` | `<->` |
| `IP` | `<#>` |

索引管理:

```python
client.list_indexes("items")
client.describe_index("items", "items_vector_hnsw_idx")
client.drop_index("items", field_name="vector", index_type="HNSW")
```

全文索引:

```python
client.create_fulltext_index(
    "items",
    field_name="text",
    params={"algorithms": "BM25", "coefficients": "b=0.75:k=1.2"},
)

client.create_index(
    "items",
    field_name="text",
    index_type="FULLTEXT",
    params={"algorithms": "BM25"},
)
```

说明: `FULLTEXT`/`BM25` 会映射到 Vastbase `fulltext` 索引, 不是 Milvus Function schema 或 sparse vector field.

标量索引:

```python
client.create_scalar_index(
    "items",
    "tenant_id",
    method="btree",
    unique=False,
    filter='tenant_id == "t1"',
)
```

支持 `btree`, `hash`, `gin`, `gist`, `brin`.

## 9. 写入与更新

插入:

```python
result = client.insert("items", [
    {"id": 1, "vector": [1, 2, 3], "text": "first"},
    {"id": 2, "vector": [4, 5, 6], "text": "second"},
])
```

返回:

```python
{"insert_count": 2, "ids": [1, 2], "primary_keys": [1, 2]}
```

Upsert:

```python
client.upsert("items", [
    {"id": 1, "vector": [1, 2, 3], "text": "updated"}
])
```

局部更新:

```python
client.upsert("items", [
    {"id": 1, "text": "only text changed"}
], partial_update=True)
```

批量写入:

```python
client.bulk_insert("items", rows, batch_size=1000)
```

COPY 导入:

```python
client.copy_insert("items", rows)
```

`copy_insert()` 使用 psycopg2 `copy_expert()` 和 Vastbase COPY 协议, 适合大批量导入. 如果使用自增主键且输入行没有主键, 返回的 `ids` 只包含输入中显式提供的主键.

客户端侧 embedding 写入:

```python
from vastbase_g100.model.dense import TEIEmbeddingFunction

embed = TEIEmbeddingFunction("http://localhost:8080")

client.insert(
    "items",
    [{"id": 1, "text": "Vastbase vector search"}],
    embedding_function=embed,
    embedding_field_name="text",
)
```

说明: `embedding_function` 需要实现 `encode_documents()` 和 `encode_queries()`. SDK 会在写入时为缺失的向量字段生成向量, 在 `search(data=["..."])` 时为文本查询生成查询向量.

## 10. 向量搜索

基本搜索:

```python
hits = client.search(
    "items",
    data=[[1, 2, 3]],
    limit=10,
    output_fields=["text"],
    filter='text like "f%"',
    metric_type="COSINE",
)
```

返回:

```python
[
    [
        {"id": 1, "distance": 0.0377, "entity": {"text": "first"}}
    ]
]
```

文本 query 自动 embedding:

```python
embed = TEIEmbeddingFunction("http://localhost:8080")

hits = client.search(
    "items",
    data=["vector database"],
    embedding_function=embed,
    output_fields=["text"],
)
```

指定向量字段:

```python
client.search("items", data=[[1, 2, 3]], anns_field="title_vector")
```

范围搜索:

```python
client.search(
    "items",
    data=[[1, 2, 3]],
    metric_type="L2",
    search_params={"params": {"radius": 1.0, "range_filter": 0.2}},
)
```

规则:

- `L2`: 生成 `range_filter <= distance < radius`.
- `COSINE`: 将 Milvus score 边界转换为 Vastbase `<=>` 距离边界.
- `IP`: 将 Milvus score 边界转换为 Vastbase `<#>` 距离边界.

分组搜索:

```python
client.search(
    "items",
    data=[[1, 2, 3]],
    group_by_field="doc_id",
    group_size=2,
    limit=10,
)
```

SDK 使用 SQL 窗口函数按字段分组取 Top hits.

迭代搜索:

```python
it = client.search_iterator(
    "items",
    data=[1, 2, 3],
    batch_size=100,
    limit=1000,
    output_fields=["text"],
)

while True:
    batch = it.next()
    if not batch:
        break
```

`search_iterator()` 当前只支持单个查询向量.

全文检索与 BM25:

```python
hits = client.text_search(
    "items",
    "fast fox",
    field_name="text",
    output_fields=["text"],
    limit=5,
    highlight_fields=["text"],
)
```

返回结构:

```python
[
    {
        "id": 1,
        "score": 3.42,
        "entity": {
            "text": "fast fox jumps",
            "_highlights": {"text": "fast <mark>fox</mark> jumps"},
        },
    }
]
```

多字段全文检索:

```python
client.text_search(
    "items",
    "fast fox",
    field_names=["title", "text"],
    output_fields=["title", "text"],
    boost=1.2,
    minimum_should_match="50%",
)
```

说明: `text_search()` 使用 Vastbase `@~@` 和 `bm25_score()`; `highlight_fields` 是应用层文本高亮, 不是 Milvus Highlighter 服务端等价实现.

## 11. 标量查询, get 和 delete

查询:

```python
rows = client.query(
    "items",
    filter='text like "f%" and price >= 10',
    output_fields=["id", "text", "price"],
    limit=20,
    offset=0,
)
```

统计:

```python
client.query("items", output_fields=["count(*)"])
```

全字段:

```python
client.query("items", output_fields=["*"])
```

按主键获取:

```python
client.get("items", ids=[2, 1], output_fields=["text"])
```

返回顺序按输入 `ids` 保持.

删除:

```python
client.delete("items", ids=[1, 2])
client.delete("items", filter='tenant_id == "t1"')
```

删除必须提供 `ids`, `filter`, `partition_name` 或 `partition_names` 中至少一个条件.

查询迭代器:

```python
it = client.query_iterator(
    "items",
    batch_size=500,
    limit=5000,
    filter='tenant_id == "t1"',
    output_fields=["id", "text"],
)
```

## 12. Filter 表达式

filter 使用 Milvus Boolean Expression 子集, 编译为参数化 SQL.

支持:

- 比较: `==`, `=`, `!=`, `<>`, `>`, `>=`, `<`, `<=`.
- 逻辑: `and`, `or`, `not`.
- 集合: `in`, `not in`.
- 模糊匹配: `like`, `not like`.
- literal: string, int, float, true, false, null.
- 基础算术: `+`, `-`, `*`, `/`, `%`.
- 括号表达式.
- 动态字段路径: `color == "red"`, `$meta.profile.age >= 18`.

示例:

```python
client.query("items", filter='price * 0.8 >= 100 and status in ["paid", "done"]')
client.search("items", data=[[1, 2, 3]], filter='$meta.profile.age >= 18')
```

不支持:

- 任意 SQL 片段.
- 子查询.
- SQL 函数调用.

## 13. 动态字段与 JSONB

创建时启用:

```python
client.create_collection(
    "items",
    dimension=3,
    extra_fields={"text": "TEXT"},
    enable_dynamic_field=True,
)
```

未声明字段会进入 `"$meta"`:

```python
client.insert("items", [
    {"id": 1, "vector": [1, 2, 3], "text": "a", "color": "red"}
])
```

动态字段查询:

```python
client.query("items", filter='color == "red"', output_fields=["id", "color"])
client.query("items", filter='$meta.profile.tier == "gold"')
```

JSONB GIN 索引:

```python
client.create_jsonb_index("items")
```

JSON contains 查询:

```python
client.query_json_contains(
    "items",
    {"profile": {"tier": "gold"}},
    output_fields=["id", "text"],
)
```

## 14. 逻辑分区

创建 collection 时启用:

```python
client.create_collection(
    "items",
    dimension=3,
    enable_partitions=True,
)
```

创建和列出 partition:

```python
client.create_partition("items", "p1")
client.list_partitions("items")
client.has_partition("items", "p1")
```

写入指定 partition:

```python
client.insert("items", [{"id": 1, "vector": [1, 2, 3]}], partition_name="p1")
```

查询指定 partition:

```python
client.search("items", data=[[1, 2, 3]], partition_name="p1")
client.query("items", partition_names=["p1"])
client.get("items", ids=[1], partition_name="p1")
client.delete("items", partition_name="p1")
```

统计和删除:

```python
client.get_partition_stats("items", "p1")
client.drop_partition("items", "p1")
```

说明: partition 是 `_partition` 逻辑列, 不是 Milvus 物理 segment/partition 机制.

## 15. Alias

创建 alias:

```python
client.create_alias("items", "items_prod")
```

使用 alias 查询:

```python
client.search("items_prod", data=[[1, 2, 3]])
```

管理 alias:

```python
client.describe_alias("items_prod")
client.list_aliases()
client.list_aliases(collection_name="items")
client.alter_alias("items_v2", "items_prod")
client.drop_alias("items_prod")
client.load_aliases()
```

Alias 存储在 SDK 元数据表中.

## 16. Hybrid Search

支持 Milvus 风格 `AnnSearchRequest`, `RRFRanker`, `WeightedRanker`.

```python
from vastbase_g100 import AnnSearchRequest, RRFRanker, WeightedRanker

requests = [
    AnnSearchRequest(
        data=[[1, 2, 3]],
        anns_field="title_vector",
        param={"params": {"ef": 50}},
        limit=20,
        expr='type == "article"',
    ),
    AnnSearchRequest(
        data=[[4, 5, 6]],
        anns_field="body_vector",
        limit=20,
    ),
]

hits = client.hybrid_search(
    "items",
    requests,
    ranker=WeightedRanker(0.3, 0.7),
    limit=10,
    output_fields=["text"],
)
```

默认使用 RRF 合并:

```python
client.hybrid_search("items", requests, ranker=RRFRanker(k=60))
```

Dense + BM25 融合:

```python
hits = client.hybrid_text_search(
    "items",
    data=[0.1, 0.2, 0.3],
    query_text="fast fox",
    text_field_name="text",
    output_fields=["text"],
    vector_weight=0.7,
    text_weight=0.3,
    limit=10,
    highlight_fields=["text"],
)
```

也可以在 `hybrid_search()` 里混入文本请求:

```python
hits = client.hybrid_search(
    "items",
    [
        AnnSearchRequest(data=[[0.1, 0.2, 0.3]], anns_field="vector", limit=20),
        {"query_text": "fast fox", "field_name": "text", "limit": 20},
    ],
    ranker=RRFRanker(k=60),
    limit=10,
    output_fields=["text"],
)
```

说明: 当前是客户端侧 RRF 或加权 RRF 合并. `hybrid_text_search()` 的 BM25 候选来自 Vastbase fulltext/BM25, 不等同于 Milvus 服务端 Function/Model ranker/reranker.

检索后 rerank:

```python
from vastbase_g100.model.reranker import TEIRerankFunction

rerank = TEIRerankFunction("http://localhost:8081")

hits = client.search(
    "items",
    data=[[0.1, 0.2, 0.3]],
    output_fields=["text"],
    query_texts=["vector database"],
    rerank_function=rerank,
    rerank_field_name="text",
)
```

`rerank_function` 需要实现 `__call__(query, documents, top_k)`, 返回包含 `index`, `score`, `text` 的结果. SDK 会保留原始 `distance`, 并增加 `score` / `rerank_score`.

## 17. Database 与 Schema

本 SDK 将 Milvus database 概念映射为 Vastbase/PostgreSQL schema.

```python
client.create_database("app")
client.use_database("app")
client.using_database("app")
client.list_databases()
client.describe_database("app")
client.drop_database("app")
```

`use_database()` 会创建 schema 并执行 `SET search_path`.

## 18. Properties

Collection properties 存入 SDK 元数据表:

```python
client.alter_collection_properties("items", {"owner": "search-app"})
client.describe_collection("items")["properties"]
client.drop_collection_properties("items", ["owner"])
client.drop_collection_properties("items")
```

Properties 用于 SDK 层元信息, 不改变 Vastbase 原生表结构.

## 19. 统计与维护

Collection 统计:

```python
client.get_collection_stats("items")
```

返回行数, `num_entities`, 表总大小和索引大小.

表统计:

```python
client.table_stats("items")
```

索引统计:

```python
client.index_stats("items")
```

维护:

```python
client.analyze_table("items")
client.reindex_collection("items")
client.compact_collection("items")
client.compact_collection("items", analyze=False)
```

这些是 Vastbase SQL 维护能力. `compact_collection()` 映射 `VACUUM (ANALYZE)` 或 `VACUUM`, 不伪装为 Milvus segment compaction 或 compaction state.

## 20. Load 与 Release

```python
client.load_collection("items")
client.release_collection("items")
client.get_load_state("items")
client.get_loading_progress("items")
client.load_partitions("items", ["p1"])
client.release_partitions("items", ["p1"])
```

Vastbase 不需要 Milvus 式加载集合到 QueryNode. 因此 collection 级 load/release 是存在性检查或 no-op, `get_load_state()` 返回 `{"state": "Loaded"}`, `get_loading_progress()` 返回 `{"loading_progress": 100}`.

## 21. 角色管理

SDK 提供简单 SQL role 映射:

```python
client.create_role("search_reader")
client.grant_role("search_reader", "app_user")
client.revoke_role("search_reader", "app_user")
client.drop_role("search_reader")
```

这些方法直接映射 Vastbase/PostgreSQL role 语义.

## 22. Milvus gRPC 兼容 Proxy

Proxy 用于让官方 `pymilvus.MilvusClient` 或 Dify/LangChain 这类 Milvus gRPC 客户端连接 Vastbase.

启动:

```bash
vastbase-g100-proxy \
    --host 0.0.0.0 \
    --port 19530 \
    --db-host 127.0.0.1 \
    --db-port 15432 \
    --db-name postgres \
    --db-user vastbase \
    --db-password "" \
    --db-schema zhishiku
```

Proxy 当前覆盖:

| 功能域 | 已支持控制面 |
| --- | --- |
| Collection | `CreateCollection`, `DropCollection`, `DescribeCollection`, `HasCollection`, `ShowCollections`, `RenameCollection` |
| Data | `Insert`, `Upsert`, `Delete`, `Query`, `Get`, `Search`, `HybridSearch` |
| Index | `CreateIndex`, `DropIndex`, `DescribeIndex`, `GetIndexState`, `GetIndexBuildProgress`, `GetIndexStatistics` |
| Partition | `CreatePartition`, `DropPartition`, `HasPartition`, `ShowPartitions`, `LoadPartitions`, `ReleasePartitions`, `GetPartitionStatistics` |
| Alias | `CreateAlias`, `AlterAlias`, `DropAlias`, `DescribeAlias`, `ListAliases` |
| Database | `CreateDatabase`, `DropDatabase`, `ListDatabases`, `DescribeDatabase` |
| Stats/Maintenance | `GetCollectionStatistics`, `Flush`, `GetFlushState`, `ManualCompaction`, `GetCompactionState` |
| ResourceGroup | 返回兼容元数据, 不做 QueryNode 调度 |

说明: Proxy 目标是保证常见 Milvus 客户端工作流可连通 Vastbase. `Flush`/`Load`/`ResourceGroup` 等 Milvus 内核生命周期能力只提供兼容响应或 SQL 映射, 不承诺 Milvus 分布式语义.

## 23. 异常类型

| 异常 | 含义 |
| --- | --- |
| `VastbaseError` | SDK 基础异常 |
| `VastbaseValidationError` | 参数或表达式不合法 |
| `VastbaseFeatureError` | 当前能力不支持或底层机制不等价 |

建议应用侧区分 `VastbaseValidationError` 和 `VastbaseFeatureError`, 便于把“参数错误”和“功能边界”反馈给用户.

## 24. 明确不支持的 Milvus 机制

以下能力不会伪装为等价实现:

- Milvus 服务端 Function pipeline, BM25 Function, Function Ranker 内核等价语义. 本 SDK 的 `Function`, `embedding_function` 和 `rerank_function` 是客户端侧接口; `text_search()` 是 Vastbase fulltext/BM25 SQL wrapper, 不是 Milvus Function.
- Milvus Highlighter. 本 SDK 的 `highlight_fields` 是应用层文本高亮.
- ResourceGroup, Replica, transfer node, transfer replica.
- Flush, compact, compaction state 的 Milvus segment 语义.
- Snapshot, backup 的 Milvus 工具体系.
- External collection, FileResource 的 Milvus 外部数据源语义.
- Consistency level, timestamp, ignore growing 的 Milvus 分布式一致性参数.
- Binary vector 与 BFloat16 vector, 在缺少官方完整实现或实库验证前继续明确报错.
- Milvus `AsyncMilvusClient` 仅提供 awaitable 外观, 仍复用同步 SQL client 执行路径, 不等价独立 async 驱动.

官方 Vastbase 原生扩展已补入: `get_vb_version()`, `check_vb_version()`, `bm25_search_highlight()`, `vectorbuffer_inspect()`, `bulkbuffer_inspect()`. 这些方法以 Vastbase 能力为准, 不替换 Milvus 主契约.

## 25. 推荐迁移检查清单

1. 将 `from pymilvus import MilvusClient` 改为 `from vastbase_g100 import MilvusClient`.
2. 将 Milvus `uri` 改为 Vastbase 连接地址, 将 `db_name` 映射到 Vastbase database, 按需指定 `schema`.
3. 保持业务侧 row 格式: `{"id": ..., "vector": [...], "field": ...}`.
4. 先迁移同步常用路径: `create_collection`, `insert`, `search`, `query`, `get`, `delete`, `upsert`.
5. 对动态字段启用 `enable_dynamic_field=True`, 未声明字段会写入 `"$meta"`.
6. 对 partition 启用 `enable_partitions=True`, 并接受逻辑 `_partition` 模型.
7. 对全文检索使用 `create_fulltext_index()` 和 `text_search()`, 不按 Milvus Function schema 迁移.
8. 对 hybrid 使用 `hybrid_search()` 或 `hybrid_text_search()`, ranker 只按 SDK 客户端侧融合语义理解.
9. 对维护操作使用 `analyze_table()`, `reindex_collection()`, `compact_collection()`, 不按 Milvus segment 生命周期迁移.
10. 遇到 Function, Highlighter, ResourceGroup, flush/compact 等 Milvus 专有机制时, 按应用层或 Vastbase 原生方案重新设计.

## 26. 验证命令

离线单测:

```bash
python -m unittest discover -s tests
```

语法检查:

```powershell
python -c "import pathlib; files=['src/vastbase_g100/client.py','src/vastbase_g100/filters.py','src/vastbase_g100/rankers.py','src/vastbase_g100/schema.py','src/vastbase_g100/sql.py','src/vastbase_g100/milvus_compat.py','src/vastbase_g100/proxy.py']; [compile(pathlib.Path(p).read_text(encoding='utf-8'), p, 'exec') for p in files]; print('syntax ok')"
```

Proxy smoke:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_USER=your_user PYTHONPATH=src python3 examples/proxy_smoke_test.py"
```

扩展 live smoke:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_USER=your_user PYTHONPATH=src python3 examples/extended_live_smoke.py"
```

本机 Vastbase live check 见 `README.md` 的 P0, proxy 和扩展 live check 命令.
