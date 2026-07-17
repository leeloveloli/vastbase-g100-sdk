# Vastbase G100 Python SDK

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)

**Author:** [lee](https://github.com/leeloveloli)

面向 Vastbase G100 向量检索的自研 Python SDK（作者：lee）。整体实现由本人独立完成：从连接层、SQL 映射、Milvus 风格 API、hybrid 检索、gRPC proxy 到 MCP server 均为本仓库原创代码。开发过程中参考了公开的 Vastbase 官方 SDK（Gitee `dbalyy_dbalyy/pyvastbase2`）与 PyMilvus 文档做能力对比与 API 形态借鉴，**并非官方 SDK 的 fork 或整包拷贝**；仓库内 `guanfang/` 仅为官方公开文档摘录，用于对照调研。

本 SDK 提供接近 PyMilvus `MilvusClient` 的使用体验，同时把请求映射到 Vastbase/PostgreSQL SQL、`floatvector`、向量距离操作符、向量索引、JSONB 动态字段和全文检索能力。

设计目标是让常见 Milvus 应用可以低成本迁移到 Vastbase G100：

- 保持 Milvus 常用 API 形态：`create_collection`、`insert`、`upsert`、`search`、`query`、`get`、`delete`、`hybrid_search`。
- 提供 Vastbase 原生能力封装：`floatvector` / `halfvector` / `int8vector` / `sparsevector`、`graph_index`、`hnsw`、`fulltext`、`bm25_score()`、`COPY` 导入。
- 明确标注兼容边界：不把 Milvus 独有的 segment、server-side Function pipeline、ResourceGroup 调度伪装成 Vastbase 等价能力。

## 特性一览

| 能力 | 说明 |
| --- | --- |
| Milvus 风格 Client | `VastbaseG100Client` / `MilvusClient` / `AsyncMilvusClient` |
| 向量检索 | COSINE / L2 / IP，HNSW / graph_index / IVF 等索引映射 |
| 混合检索 | 多路向量 + BM25，客户端 RRF / 加权融合 |
| gRPC Proxy | 兼容部分 Milvus gRPC 协议面，转发到 Vastbase |
| MCP Server | 以 stdio 暴露集合/写入/检索工具，接入 AI 客户端 |
| 明确边界 | 不伪装 segment、服务端 Function pipeline、ResourceGroup 调度 |

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [连接方式](#连接方式)
- [核心用例](#核心用例)
- [Embedding 与 Rerank 用例](#embedding-与-rerank-用例)
- [Milvus 兼容入口](#milvus-兼容入口)
- [Milvus gRPC Proxy](#milvus-grpc-proxy)
- [MCP Server](#mcp-server)
- [API 速查](#api-速查)
- [Vastbase 映射关系](#vastbase-映射关系)
- [能力边界](#能力边界)
- [开发与验证](#开发与验证)
- [许可证](#许可证)

## 安装

本仓库要求 Python 3.9+。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

基础依赖来自 `pyproject.toml`：

- `psycopg2-binary`: 连接 Vastbase/PostgreSQL 协议。
- `grpcio`: 启动 Milvus gRPC proxy。
- `pymilvus`: proxy smoke test 和协议类型复用。

可选向量依赖：

```powershell
pip install -e .[vector]
```

SDK 默认会把 Python list 编码成 `"[1,2,3]"::floatvector`，因此不强制依赖 `pyvector-vastbase`。

## 快速开始

下面示例完成建表、批量插入、建索引、向量检索、条件查询、更新和删除。

```python
from vastbase_g100 import VastbaseG100Client

client = VastbaseG100Client(
    host="127.0.0.1",
    port=15432,
    database="postgres",
    user="your_user",
    password="your-password",
    schema="zhishiku",
)

client.create_collection(
    collection_name="docs",
    dimension=3,
    metric_type="COSINE",
    extra_fields={"text": "TEXT", "source": "TEXT"},
    overwrite=True,
)

client.insert(
    "docs",
    [
        {"id": 1, "vector": [1, 2, 3], "text": "Vastbase vector search", "source": "guide"},
        {"id": 2, "vector": [4, 5, 6], "text": "Milvus style API", "source": "guide"},
        {"id": 3, "vector": [2, 2, 2], "text": "Hybrid search example", "source": "demo"},
    ],
)

client.create_index(
    "docs",
    field_name="vector",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 64},
)

hits = client.search(
    "docs",
    data=[[1, 2, 2]],
    limit=2,
    output_fields=["text", "source"],
    filter='source == "guide"',
    search_params={"params": {"ef": 64}},
)
print(hits)

rows = client.query("docs", filter="id in (1, 2)", output_fields=["id", "text"])
print(rows)

client.upsert("docs", [{"id": 2, "vector": [5, 5, 5], "text": "updated", "source": "guide"}])
client.delete("docs", ids=[3])
client.close()
```

`search()` 返回结构保持 Milvus 风格，是按查询向量分组的二维列表：

```python
[
    [
        {"id": 1, "distance": 0.0377, "entity": {"text": "Vastbase vector search", "source": "guide"}},
        {"id": 2, "distance": 0.0254, "entity": {"text": "Milvus style API", "source": "guide"}},
    ]
]
```

## 连接方式

### 1. 直连 VastbaseG100Client

```python
from vastbase_g100 import VastbaseG100Client

client = VastbaseG100Client(
    host="/tmp",
    port=15432,
    database="postgres",
    user="your_user",
    schema="zhishiku",
)
```

`host="/tmp"` 适合本机 Unix socket 场景；TCP 连接使用 `host="127.0.0.1"` 并按需传 `password`。

### 2. 使用 URI

```python
client = VastbaseG100Client.from_uri(
    "postgresql://your_user:your-password@127.0.0.1:15432/postgres",
    schema="zhishiku",
)
```

### 3. 使用 MilvusClient 兼容外观

```python
from vastbase_g100 import MilvusClient

client = MilvusClient(
    uri="http://127.0.0.1:15432",
    token="your_user:your-password",
    db_name="postgres",
    schema="zhishiku",
)
```

`MilvusClient` 会解析 `uri` 的 host/port，并把 `token="user:password"` 映射到 Vastbase 连接参数。底层连接仍然走 Vastbase/PostgreSQL 协议，不是 HTTP。

## 核心用例

### 用例 1：创建集合和索引

```python
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    index_type="GRAPH_INDEX",
    metric_type="COSINE",
    params={"m": 16, "ef_construction": 64},
)

client.create_collection(
    collection_name="articles",
    dimension=3,
    primary_field_name="id",
    vector_field_name="vector",
    metric_type="COSINE",
    extra_fields={
        "title": "TEXT",
        "body": "TEXT",
        "category": "TEXT",
        "created_at": "TIMESTAMP",
    },
    index_params=index_params,
    overwrite=True,
)
```

也可以用 schema 对象定义字段，更接近 PyMilvus 写法：

```python
from vastbase_g100 import DataType

schema = client.create_schema(enable_dynamic_field=True)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("title", DataType.VARCHAR)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=3)

client.create_collection("articles_schema", schema=schema, overwrite=True)
```

### 用例 2：单条和多条插入

`insert()` 同时支持单个 dict 和 list[dict]。

```python
client.insert(
    "articles",
    {"id": 1, "vector": [0.1, 0.2, 0.3], "title": "first", "category": "guide"},
)

result = client.insert(
    "articles",
    [
        {"id": 2, "vector": [0.2, 0.3, 0.4], "title": "second", "category": "guide"},
        {"id": 3, "vector": [0.5, 0.6, 0.7], "title": "third", "category": "demo"},
    ],
)
print(result)
```

返回：

```python
{"insert_count": 2, "ids": [2, 3], "primary_keys": [2, 3]}
```

### 用例 3：批量导入

小到中等批量可以用 `bulk_insert()`，它会按 `batch_size` 分片调用 `insert()`。

```python
rows = [
    {"id": i, "vector": [float(i), 0.0, 1.0], "title": f"doc-{i}", "category": "bulk"}
    for i in range(1000)
]

client.bulk_insert("articles", rows, batch_size=200)
```

大批量导入优先使用 `copy_insert()`，走 Vastbase/PostgreSQL `COPY FROM STDIN` 协议。

```python
client.copy_insert("articles", rows)
```

`copy_insert()` 适合一次性灌入较大数据集；需要当前连接 cursor 支持 `copy_expert()`。

### 用例 4：更新和局部更新

`upsert()` 映射为 `INSERT ... ON CONFLICT DO UPDATE`。

```python
client.upsert(
    "articles",
    [
        {"id": 2, "vector": [0.9, 0.9, 0.9], "title": "second updated", "category": "guide"},
        {"id": 4, "vector": [0.1, 0.1, 0.1], "title": "new row", "category": "new"},
    ],
)
```

局部更新可以不传向量字段：

```python
client.upsert(
    "articles",
    [{"id": 2, "title": "title only updated"}],
    partial_update=True,
)
```

### 用例 5：向量检索

```python
hits = client.search(
    collection_name="articles",
    data=[[0.1, 0.2, 0.3]],
    anns_field="vector",
    metric_type="COSINE",
    limit=5,
    output_fields=["title", "category"],
)
```

多查询向量会返回多组结果：

```python
hits = client.search(
    "articles",
    data=[
        [0.1, 0.2, 0.3],
        [0.8, 0.8, 0.8],
    ],
    limit=3,
    output_fields=["title"],
)
```

### 用例 6：范围检索

`radius` / `range_filter` 使用 Milvus 参数形态，SDK 会映射到底层距离条件。

```python
hits = client.search(
    "articles",
    data=[[0.1, 0.2, 0.3]],
    metric_type="L2",
    search_params={"params": {"radius": 1.0, "range_filter": 0.2}},
    output_fields=["title"],
)
```

### 用例 7：标量过滤

`filter` 支持 Milvus Boolean Expression 子集，编译为参数化 SQL。

```python
hits = client.search(
    "articles",
    data=[[0.1, 0.2, 0.3]],
    filter='category == "guide" and id in (1, 2, 3)',
    output_fields=["title", "category"],
)

rows = client.query(
    "articles",
    filter='title like "sec%" or category == "demo"',
    output_fields=["id", "title", "category"],
    limit=20,
)
```

支持的表达式包括：

- 比较：`==`、`=`、`!=`、`<>`、`>`、`>=`、`<`、`<=`
- 逻辑：`and`、`or`、`not`
- 集合：`in`、`not in`
- 模糊：`like`、`not like`
- 常量：字符串、整数、浮点数、布尔值、`null`
- 文本扩展：`TEXT_MATCH(field, "query")`、`PHRASE_MATCH(field, "phrase")`

### 用例 8：查询、按 id 获取和删除

```python
rows = client.query(
    "articles",
    filter='category == "guide"',
    output_fields=["id", "title"],
    limit=10,
    offset=0,
)

items = client.get("articles", ids=[3, 1], output_fields=["title", "category"])

deleted = client.delete("articles", ids=[4])
deleted_by_filter = client.delete("articles", filter='category == "expired"')
```

`get()` 会尽量按输入 ids 顺序返回。

### 用例 9：动态字段

开启 `enable_dynamic_field=True` 后，未声明字段会写入默认 `"$meta" JSONB` 列。

```python
client.create_collection(
    "events",
    dimension=3,
    extra_fields={"title": "TEXT"},
    enable_dynamic_field=True,
    overwrite=True,
)

client.insert(
    "events",
    [
        {
            "id": 1,
            "vector": [1, 0, 0],
            "title": "launch",
            "color": "red",
            "profile": {"age": 18},
        }
    ],
)

rows = client.query(
    "events",
    filter='$meta.color == "red" and $meta.profile.age >= 18',
    output_fields=["id", "title", "color", "profile"],
)
```

可以为动态字段创建 JSONB GIN 索引：

```python
client.create_jsonb_index("events", field_name="$meta")
rows = client.query_json_contains("events", {"color": "red"}, output_fields=["id", "title"])
```

### 用例 10：逻辑分区

分区用隐藏 `_partition` 列模拟，不是 Milvus 物理 partition/segment。

```python
client.create_collection(
    "partitioned_docs",
    dimension=3,
    extra_fields={"text": "TEXT"},
    enable_partitions=True,
    overwrite=True,
)

client.create_partition("partitioned_docs", "tenant_a")
client.insert(
    "partitioned_docs",
    [{"id": 1, "vector": [1, 0, 0], "text": "tenant a doc"}],
    partition_name="tenant_a",
)

hits = client.search(
    "partitioned_docs",
    data=[[1, 0, 0]],
    partition_names=["tenant_a"],
    output_fields=["text"],
)

print(client.list_partitions("partitioned_docs"))
print(client.get_partition_stats("partitioned_docs", "tenant_a"))
```

### 用例 11：别名

```python
client.create_alias("articles", "articles_live")

hits = client.search(
    "articles_live",
    data=[[0.1, 0.2, 0.3]],
    output_fields=["title"],
)

print(client.describe_alias("articles_live"))
client.drop_alias("articles_live")
```

### 用例 12：database/schema 管理

Vastbase 的 database 兼容入口映射到 schema。

```python
client.create_database(db_name="app_vectors")
client.use_database(db_name="app_vectors")

print(client.list_databases())
print(client.describe_database(db_name="app_vectors"))

client.drop_database(db_name="app_vectors", if_exists=True)
```

### 用例 13：全文检索和 BM25

Vastbase 原生全文检索映射为 `fulltext` 索引、`@~@` 查询和 `bm25_score()`。

```python
client.create_collection(
    "kb",
    dimension=3,
    extra_fields={"text": "TEXT", "category": "TEXT"},
    overwrite=True,
)

client.insert(
    "kb",
    [
        {"id": 1, "vector": [1, 0, 0], "text": "alpha fox document", "category": "animal"},
        {"id": 2, "vector": [0, 1, 0], "text": "beta dog note", "category": "animal"},
    ],
)

client.create_fulltext_index(
    "kb",
    field_name="text",
    params={"algorithms": "BM25"},
)

hits = client.text_search(
    "kb",
    "fox",
    field_name="text",
    output_fields=["text", "category"],
    highlight_fields=["text"],
    limit=5,
)
```

调用 Vastbase 原生高亮函数：

```python
highlighted = client.bm25_search_highlight("alpha fox document", "fox")
```

### 用例 14：向量 + BM25 混合检索

```python
from vastbase_g100 import WeightedRanker

hits = client.hybrid_text_search(
    "kb",
    data=[1, 0, 0],
    query_text="fox",
    text_field_name="text",
    output_fields=["text", "category"],
    limit=5,
    candidate_limit=20,
    ranker=WeightedRanker(0.7, 0.3),
)
```

`hybrid_text_search()` 会分别执行向量检索和全文检索，然后在客户端做 RRF / 加权融合。

### 用例 15：多路向量混合检索

适合一个集合中有多个向量字段，或者需要多路召回再融合的场景。

```python
from vastbase_g100 import AnnSearchRequest, RRFRanker, WeightedRanker

client.create_collection(
    "multi_vector_docs",
    dimension=3,
    extra_fields={
        "text": "TEXT",
        "title_vector": "floatvector(3)",
    },
    overwrite=True,
)

client.insert(
    "multi_vector_docs",
    [
        {
            "id": 1,
            "vector": [1, 0, 0],
            "title_vector": [0, 1, 0],
            "text": "first",
        }
    ],
)

hits = client.hybrid_search(
    "multi_vector_docs",
    [
        AnnSearchRequest(data=[[1, 0, 0]], anns_field="vector", limit=10),
        AnnSearchRequest(data=[[0, 1, 0]], anns_field="title_vector", limit=10),
    ],
    ranker=RRFRanker(k=60),
    limit=5,
    output_fields=["text"],
)

weighted_hits = client.hybrid_search(
    "multi_vector_docs",
    [
        {"data": [[1, 0, 0]], "anns_field": "vector", "limit": 10},
        {"data": [[0, 1, 0]], "anns_field": "title_vector", "limit": 10},
    ],
    ranker=WeightedRanker(0.8, 0.2),
    limit=5,
    output_fields=["text"],
)
```

`hybrid_search()` 也可以混入全文请求：

```python
hits = client.hybrid_search(
    "kb",
    [
        {"data": [[1, 0, 0]], "anns_field": "vector", "limit": 10},
        {"query_text": "fox", "field_name": "text", "limit": 10, "highlight_fields": ["text"]},
    ],
    output_fields=["text", "category"],
    limit=5,
)
```

### 用例 16：迭代器分页

```python
iterator = client.query_iterator(
    "articles",
    filter='category == "guide"',
    output_fields=["id", "title"],
    batch_size=100,
    limit=1000,
)

while True:
    batch = iterator.next()
    if not batch:
        break
    print(batch)
iterator.close()
```

向量检索迭代器只支持单个查询向量：

```python
iterator = client.search_iterator(
    "articles",
    data=[0.1, 0.2, 0.3],
    output_fields=["title"],
    batch_size=100,
    limit=1000,
)
```

### 用例 17：统计和维护

```python
print(client.get_collection_stats("articles"))
print(client.table_stats("articles"))
print(client.index_stats("articles"))
print(client.list_indexes("articles"))
print(client.describe_index("articles", "articles_vector_hnsw_idx"))

client.analyze_table("articles")
client.reindex_collection("articles")
client.compact_collection("articles")
```

`compact_collection()` 映射为 `VACUUM (ANALYZE)`，不是 Milvus segment compaction。

### 用例 18：用户、角色和权限

```python
client.create_user(user="reader", password="secret")
client.create_role("app_reader")
client.grant_role("app_reader", "reader")

client.grant_privilege(
    role_name="app_reader",
    object_type="COLLECTION",
    privilege="SELECT",
    object_name="articles",
)

print(client.list_users())
print(client.list_roles())

client.revoke_privilege("app_reader", "COLLECTION", "SELECT", "articles")
client.revoke_role("app_reader", "reader")
client.drop_role("app_reader")
client.drop_user(user="reader")
```

## Embedding 与 Rerank 用例

SDK 提供客户端侧 embedding / rerank 封装。它覆盖应用层常见模型调用，不等同于 Milvus 服务端 Function pipeline。

### 用例 1：OpenAI-compatible embedding 写入

```python
import os
from vastbase_g100.model.dense import OpenAIEmbeddingFunction

embed = OpenAIEmbeddingFunction(
    model_name="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.openai.com/v1",
)

client.create_collection(
    "embedding_docs",
    dimension=1536,
    extra_fields={"text": "TEXT", "source": "TEXT"},
    overwrite=True,
)

client.insert(
    "embedding_docs",
    [
        {"id": 1, "text": "Vastbase supports vector search", "source": "doc-a"},
        {"id": 2, "text": "Milvus style APIs are convenient", "source": "doc-b"},
    ],
    embedding_function=embed,
    embedding_field_name="text",
)
```

当写入行没有 `vector` 字段时，SDK 会读取 `embedding_field_name` 指定的文本字段，调用 `encode_documents()`，再把生成的向量写入 `vector`。

### 用例 2：TEI embedding

```python
from vastbase_g100.model.dense import TEIEmbeddingFunction

embed = TEIEmbeddingFunction(
    "http://localhost:8080",
    model_name="text-embeddings-inference",
)

client.insert(
    "embedding_docs",
    [{"id": 3, "text": "TEI serves local embedding models", "source": "doc-c"}],
    embedding_function=embed,
    embedding_field_name="text",
)
```

### 用例 3：文本查询自动向量化

```python
hits = client.search(
    "embedding_docs",
    data=["vector database sdk"],
    embedding_function=embed,
    limit=5,
    output_fields=["text", "source"],
)
```

如果业务已经自己生成向量，继续传 `data=[[...]]` 即可，不需要传 `embedding_function`。

### 用例 4：检索后 rerank

```python
from vastbase_g100.model.reranker import TEIRerankFunction, VLLMRerankFunction

tei_rerank = TEIRerankFunction("http://localhost:8081")

hits = client.search(
    "embedding_docs",
    data=["vector database sdk"],
    embedding_function=embed,
    output_fields=["text", "source"],
    query_texts=["vector database sdk"],
    rerank_function=tei_rerank,
    rerank_field_name="text",
    rerank_top_k=3,
)

vllm_rerank = VLLMRerankFunction(
    "http://localhost:8000",
    model_name="BAAI/bge-reranker-base",
)
```

Rerank 后命中会保留 `distance`，并新增 `score` 和 `rerank_score`。

### 用例 5：Milvus 风格 Function 配置

```python
import os
from vastbase_g100 import DataType, Function, FunctionType

schema = client.create_schema(enable_dynamic_field=True)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("text", DataType.VARCHAR)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1536)
schema.add_function(
    Function(
        name="openai_embedding",
        function_type=FunctionType.TEXTEMBEDDING,
        input_field_names=["text"],
        output_field_names=["vector"],
        params={
            "provider": "openai",
            "model_name": "text-embedding-3-small",
            "api_key": os.getenv("OPENAI_API_KEY"),
        },
    )
)

client.create_collection("function_docs", schema=schema, overwrite=True)
client.insert("function_docs", [{"id": 1, "text": "auto embedded"}])
hits = client.search("function_docs", data=["auto embedded"], output_fields=["text"])
```

`Function` 配置保存在当前 SDK client 的内存元数据中。新建 client 后需要重新传 `embedding_function`，或重新注册 schema/function。

## Milvus 兼容入口

### 同步 MilvusClient

```python
from vastbase_g100 import MilvusClient

client = MilvusClient(
    uri="http://127.0.0.1:15432",
    token="your_user:your-password",
    db_name="postgres",
    schema="zhishiku",
)

client.insert("docs", [{"id": 1, "vector": [1, 2, 3], "text": "first"}])
hits = client.search("docs", data=[[1, 2, 3]], output_fields=["text"])
```

迁移 PyMilvus 应用时，通常先替换 import 和连接信息：

```python
from vastbase_g100 import MilvusClient
```

已覆盖的常用调用形态包括：

- `prepare_index_params(field_name=...)`
- `IndexParams.add_index("vector", ...)`
- `create_index(collection_name, index_params)`
- `insert()` / `upsert()` / `search()` / `query()` / `get()` / `delete()`
- `hybrid_search(reqs=..., ranker=...)`
- 单个 id 入参
- `db_name=`
- `AnnSearchRequest`、`RRFRanker`、`WeightedRanker`

### 异步 AsyncMilvusClient

```python
from vastbase_g100 import AsyncMilvusClient

async with AsyncMilvusClient(
    uri="http://127.0.0.1:15432",
    token="your_user:your-password",
    db_name="postgres",
    schema="zhishiku",
) as client:
    await client.insert("docs", [{"id": 1, "vector": [1, 2, 3], "text": "first"}])
    hits = await client.search("docs", data=[[1, 2, 3]], output_fields=["text"])
```

`AsyncMilvusClient` 是同步 SQL client 的 awaitable 包装，会把调用放到 worker thread 中执行。

## Milvus gRPC Proxy

SDK 提供 Milvus gRPC 兼容中间件。它监听 Milvus 默认协议端口，把第三方客户端请求转换为 SDK 调用并转发给 Vastbase G100。

### 启动

```bash
vastbase-g100-proxy \
    --host 0.0.0.0 \
    --port 19530 \
    --db-host 127.0.0.1 \
    --db-port 15432 \
    --db-name postgres \
    --db-user your_user \
    --db-password "your-password" \
    --db-schema zhishiku
```

### 用 PyMilvus 连接 proxy

```python
from pymilvus import MilvusClient

client = MilvusClient(uri="http://127.0.0.1:19530", token="your_user:your-password")
client.create_collection("proxy_docs", dimension=3)
client.insert("proxy_docs", [{"id": 1, "vector": [1, 2, 3]}])
print(client.search("proxy_docs", data=[[1, 2, 3]], limit=1))
```

### Proxy 已覆盖的协议面

- 数据面：`CreateCollection`、`DropCollection`、`DescribeCollection`、`Insert`、`Upsert`、`Search`、`Query`、`Delete`、`CreateIndex`。
- database：`CreateDatabase`、`DropDatabase`、`ListDatabases`、`DescribeDatabase`。
- alias：`CreateAlias`、`AlterAlias`、`DropAlias`、`DescribeAlias`、`ListAliases`。
- partition：`CreatePartition`、`DropPartition`、`HasPartition`、`ShowPartitions`、`LoadPartitions`、`ReleasePartitions`、`GetPartitionStatistics`。
- index/statistics：`DescribeIndex`、`GetIndexState`、`GetIndexBuildProgress`、`GetIndexStatistics`、`GetCollectionStatistics`。
- maintenance：`Flush` / `GetFlushState` 为 client-safe no-op；`ManualCompaction` 映射 `compact_collection()`；`GetCompactionState` 返回完成态。
- resource group：提供兼容元数据响应，避免客户端探测失败；不做 Milvus QueryNode 资源调度。

## MCP Server

SDK 内置了一个 MCP server，默认通过 `stdio` 暴露常用 Vastbase G100 向量检索工具，适合接入 Claude Desktop、Codex、Cursor 等支持 MCP 的客户端。

安装 MCP 可选依赖：

```powershell
pip install -e .[mcp]
```

通过环境变量配置连接：

```powershell
$env:VASTBASE_HOST="127.0.0.1"
$env:VASTBASE_PORT="15432"
$env:VASTBASE_DATABASE="postgres"
$env:VASTBASE_USER="your_user"
$env:VASTBASE_PASSWORD="your-password"
$env:VASTBASE_SCHEMA="zhishiku"
vastbase-g100-mcp
```

也可以使用 URI：

```powershell
$env:VASTBASE_URI="postgresql://your_user:your-password@127.0.0.1:15432/postgres"
$env:VASTBASE_SCHEMA="zhishiku"
vastbase-g100-mcp
```

MCP client 配置示例：

```json
{
  "mcpServers": {
    "vastbase-g100": {
      "command": "vastbase-g100-mcp",
      "env": {
        "VASTBASE_HOST": "127.0.0.1",
        "VASTBASE_PORT": "15432",
        "VASTBASE_DATABASE": "postgres",
        "VASTBASE_USER": "your_user",
        "VASTBASE_PASSWORD": "your-password",
        "VASTBASE_SCHEMA": "zhishiku"
      }
    }
  }
}
```

主要 tools：

- 集合和索引：`vastbase_create_collection`、`vastbase_drop_collection`、`vastbase_list_collections`、`vastbase_describe_collection`、`vastbase_create_index`、`vastbase_list_indexes`。
- 写入和更新：`vastbase_insert`、`vastbase_bulk_insert`、`vastbase_upsert`、`vastbase_delete`。
- 检索和查询：`vastbase_search`、`vastbase_text_search`、`vastbase_hybrid_search`、`vastbase_hybrid_text_search`、`vastbase_query`、`vastbase_get`。
- 元数据：`vastbase_ping`、`vastbase_collection_stats`、`vastbase_get_vb_version`、`vastbase_check_vb_version`、alias 和 partition 相关工具。

MCP server 不暴露任意 SQL 执行工具，只封装 SDK 已支持的参数化 API。删除类工具仍会真实修改 Vastbase 数据，建议在 MCP client 侧对 destructive tools 做确认。

## API 速查

### 集合与 schema

| 方法 | 说明 |
| --- | --- |
| `create_collection()` | 创建集合，映射为 Vastbase 表 |
| `drop_collection()` | 删除集合 |
| `has_collection()` | 判断集合是否存在 |
| `list_collections()` | 列出集合 |
| `describe_collection()` | 查看字段和集合属性 |
| `create_schema()` | 创建 Milvus 风格 schema 对象 |
| `add_collection_field()` | 添加字段 |
| `drop_collection_field()` | 删除字段，保护主键/向量/动态字段/分区列 |

### 写入与读取

| 方法 | 说明 |
| --- | --- |
| `insert()` | 单条或多条插入，返回 `insert_count`、`ids`、`primary_keys` |
| `bulk_insert()` | 分批插入 |
| `copy_insert()` | COPY 协议高速导入 |
| `upsert()` | 插入或更新，支持 `partial_update=True` |
| `search()` | 向量检索 |
| `text_search()` | 全文 BM25 检索 |
| `hybrid_search()` | 多路向量/文本召回融合 |
| `hybrid_text_search()` | 向量 + BM25 融合 |
| `query()` | 标量条件查询 |
| `get()` | 按主键查询 |
| `delete()` | 按主键或 filter 删除 |
| `search_iterator()` | 向量检索分页迭代 |
| `query_iterator()` | 查询分页迭代 |

### 索引

| 方法 | 说明 |
| --- | --- |
| `prepare_index_params()` | 创建 Milvus 风格索引参数对象 |
| `create_index()` | 创建向量、标量或全文索引 |
| `create_fulltext_index()` | 创建 Vastbase fulltext 索引 |
| `create_scalar_index()` | 创建 btree/hash/gin/gist/brin 等标量索引 |
| `create_jsonb_index()` | 创建 JSONB GIN 索引 |
| `drop_index()` | 删除索引 |
| `list_indexes()` | 列出索引 |
| `describe_index()` | 查看索引信息 |

### 分区、别名、数据库

| 方法 | 说明 |
| --- | --- |
| `create_partition()` / `drop_partition()` / `list_partitions()` | 逻辑分区管理 |
| `has_partition()` / `get_partition_stats()` | 分区检查和统计 |
| `create_alias()` / `drop_alias()` / `describe_alias()` / `list_aliases()` | alias 管理 |
| `create_database()` / `drop_database()` / `use_database()` / `list_databases()` / `describe_database()` | schema 级 database 兼容入口 |

### 维护、诊断和权限

| 方法 | 说明 |
| --- | --- |
| `get_collection_stats()` / `table_stats()` / `index_stats()` | 统计信息 |
| `analyze_table()` / `reindex_collection()` / `compact_collection()` | 维护命令 |
| `get_load_state()` / `get_loading_progress()` | Milvus load 探测兼容 |
| `get_vb_version()` / `check_vb_version()` | Vastbase 版本检查 |
| `vectorbuffer_inspect()` / `bulkbuffer_inspect()` | Vastbase buffer inspection |
| `bm25_search_highlight()` | Vastbase BM25 高亮函数 |
| `create_user()` / `drop_user()` / `list_users()` | 用户管理 |
| `create_role()` / `drop_role()` / `list_roles()` | 角色管理 |
| `grant_role()` / `revoke_role()` | 角色授予/回收 |
| `grant_privilege()` / `revoke_privilege()` | 对象权限管理 |

## Vastbase 映射关系

### 向量类型

| Milvus DataType | Vastbase 类型 | 说明 |
| --- | --- | --- |
| `FLOAT_VECTOR` | `floatvector(dim)` | 默认 dense vector |
| `FLOAT16_VECTOR` | `halfvector(dim)` | 需要 Vastbase V3.0 Build 9 Patch 1+ |
| `INT8_VECTOR` | `int8vector(dim)` | 需要 Vastbase V3.0 Build 9 Patch 1+ |
| `SPARSE_FLOAT_VECTOR` | `sparsevector` | 需要 Vastbase V3.0 Build 9 Patch 1+ |
| `BINARY_VECTOR` | 不支持 | 显式抛 `VastbaseFeatureError` |
| `BFLOAT16_VECTOR` | 不支持 | 显式抛 `VastbaseFeatureError` |

### 距离度量

| Milvus metric | Vastbase 操作符 | 常用 opclass |
| --- | --- | --- |
| `COSINE` | `<=>` | `floatvector_cosine_ops` |
| `L2` / `EUCLIDEAN` | `<->` | `floatvector_l2_ops` |
| `IP` / `INNER_PRODUCT` | `<#>` | `floatvector_ip_ops` |

### 索引类型

| Milvus 风格参数 | Vastbase 索引 |
| --- | --- |
| `AUTOINDEX` | `graph_index` |
| `GRAPH_INDEX` | `graph_index` |
| `HNSW` | `hnsw` |
| `IVF_FLAT` / `IVFFLAT` | `ivfflat` |
| `IVF_PQ` / `IVFPQ` | `ivfpq` |
| `DISKANN` | `diskann` |
| `HYBRIDANN` | `hybridann` |
| `FULLTEXT` / `BM25` | `fulltext` |

### 常用索引参数别名

| Milvus 参数 | Vastbase 参数 |
| --- | --- |
| `M` | `m` |
| `efConstruction` | `ef_construction` |
| `nlist` / `lists` | `ivf_nlist` |
| `nprobe` / `probes` | `ivf_probes` |
| `ef` / `efSearch` | `hnsw_ef_search` |
| `search_list_size` | `diskann_search_list_size` |

## 能力边界

- `filter` 是 Milvus Boolean Expression 子集，会编译为参数化 SQL；不支持任意 SQL 片段、函数调用和子查询。
- 动态字段使用 `"$meta" JSONB` 模拟，适合应用层动态属性，不等同于 Milvus 内部动态字段存储。
- Partition 使用 `_partition` 逻辑列模拟，不等价 Milvus 物理 partition/segment。
- `load_collection()` / `release_collection()` 是 SDK 侧 no-op 探测兼容；proxy 层的 `Flush` / `GetFlushState` 也是 client-safe no-op。
- `compact_collection()` 映射为 `VACUUM (ANALYZE)`，不等价 Milvus segment compaction。
- `embedding_function`、`rerank_function`、`Function(FunctionType.TEXTEMBEDDING/RERANK)` 都是客户端侧执行，不是 Milvus 服务端 Function pipeline。
- `hybrid_search()` 和 `hybrid_text_search()` 在客户端侧做 RRF / 加权融合，不是 Milvus server-side ranker。
- `search_iterator()` 当前只支持单个查询向量；多个查询向量请用 `search()`。
- ResourceGroup proxy 只返回兼容元数据，不做 QueryNode 资源调度。
- `BINARY_VECTOR`、`BFLOAT16_VECTOR` 明确不支持。

## 开发与验证

### 离线测试

```powershell
python -m unittest discover -s tests
```

### 本机 Vastbase smoke test

通过环境变量指定连接参数：

```powershell
$env:VASTBASE_HOST="/tmp"
$env:VASTBASE_PORT="15432"
$env:VASTBASE_DATABASE="postgres"
$env:VASTBASE_USER="your_user"
$env:VASTBASE_SCHEMA="zhishiku"
python examples/smoke_test.py
```

如果使用 WSL 本机 Vastbase：

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/p0_live_check.py"
```

P1/P2 live check：

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/p1_p2_live_check.py"
```

扩展 live check 覆盖 BM25/fulltext、`text_search()`、`hybrid_text_search()`、文本请求混入 `hybrid_search()`、partition、alias、stats、`ANALYZE`、`REINDEX`、`VACUUM (ANALYZE)`：

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_USER=your_user PYTHONPATH=src python3 examples/extended_live_smoke.py"
```

Proxy smoke test：

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_USER=your_user PYTHONPATH=src python3 examples/proxy_smoke_test.py"
```

### 相关规格和资料

- `spec/api_surface.yaml`: SDK API 契约。
- `spec/milvus_io_contract.yaml`: Milvus 输入输出兼容契约。
- `spec/sql_fixtures.yaml`: SQL 生成断言。
- `spec/error_cases.yaml`: 错误边界。
- `spec/live_smoke_matrix.md`: live check 记录。
- `Vastbase_G100_Python_SDK功能文档.md`: 更细的功能说明。

## 作者与致谢

- **作者 / 版权**：lee（MIT License）
- **实现说明**：本仓库 `src/vastbase_g100/`、`tests/`、`examples/`、proxy 与 MCP 等为自研实现，不是官方 `pyvastbase` / `pyvastbase2` 源码再打包。
- **参考资料**（公开对比与 API 形态借鉴，非依赖上游源码树）：
  - Vastbase 官方公开 SDK 仓库：[dbalyy_dbalyy/pyvastbase2](https://gitee.com/dbalyy_dbalyy/pyvastbase2)（仅作能力对照与局部思路参考）
  - [PyMilvus / Milvus 官方文档](https://milvus.io/docs)
  - Vastbase G100 产品文档

仓库内 `guanfang/`、根目录若干「官方 vs 自研」对比 Markdown 属于调研与差异记录，方便读者理解边界；它们不构成「本 SDK 等于官方 SDK」的表述。

## 许可证

本项目采用 [MIT License](LICENSE)，Copyright (c) 2026 lee。
