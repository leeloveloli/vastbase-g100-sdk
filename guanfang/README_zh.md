# pyvastbase（官方公开文档摘录 · 仅供对照）

> 本目录内容来自 Vastbase 官方公开 SDK / 文档资料，用于与本仓库自研 SDK（作者：lee）做能力对比。  
> **本仓库主体代码不在本目录**；自研实现见仓库根目录 `src/vastbase_g100/`。  
> 参考仓库：https://gitee.com/dbalyy_dbalyy/pyvastbase2

Python SDK for Vastbase V3 — 对标 PyMilvus 接口风格，面向 Vastbase 向量引擎。支持 Vastbase 3.0.8+，对 3.0.9+ 新特性自动版本检测与功能门控。

## 安装

```bash
pip install pyvastbase
```

## 快速开始

```python
from pyvastbase import (
    connect, Collection, CollectionSchema, FieldSchema, DataType
)

# 连接 Vastbase
connect(
    host="your_host",
    port=5432,
    database="vastbase",
    user="your_user",
    password="your_password",
)

# 定义 schema
schema = CollectionSchema(
    name="my_vectors",
    fields=[
        FieldSchema(name="id", dtype=DataType.INT64, is_primary_key=True),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
    ]
)

# 创建并使用集合
col = Collection("my_vectors", schema=schema)
col.create()

# 插入数据
col.insert([
    {"id": 1, "embedding": [0.1] * 128, "text": "hello world"},
    {"id": 2, "embedding": [0.2] * 128, "text": "goodbye"},
])

# 向量搜索
results = col.search(
    data=[[0.15] * 128],
    anns_field="embedding",
    limit=5,
    expr="id < 100",
)
for result in results[0]:
    print(f"ID: {result.id}, Distance: {result.distance}")
```

## 支持的向量类型

| 类型 | DataType 常量 | SQL 类型 | 说明 | 最低版本 |
|------|-------------------|----------|-------------|-------------|
| floatvector | `DataType.FLOAT_VECTOR` | `floatvector(N)` | 4字节浮点向量 | 3.0.8 patch 3 |
| int8vector | `DataType.INT8_VECTOR` | `int8vector(N)` | 1字节有符号整型（节省约 3/4 存储） | 3.0.9+ |
| halfvector | `DataType.FLOAT16_VECTOR` | `halfvector(N)` | 2字节半精度浮点 fp16 | 3.0.9+ |
| sparsevector | `DataType.SPARSE_FLOAT_VECTOR` | `sparsevector` | 稀疏浮点向量（BGE-M3, SPLADE） | 3.0.9+ |

> **向后兼容别名**: `HALF_VECTOR` -> `FLOAT16_VECTOR`, `SPARSE_VECTOR` -> `SPARSE_FLOAT_VECTOR`。

```python
# int8vector — 紧凑型 1 字节整型向量
schema.add_field(FieldSchema("vec", DataType.INT8_VECTOR, dim=256))

# halfvector (fp16)
schema.add_field(FieldSchema("vec", DataType.FLOAT16_VECTOR, dim=512))

# sparsevector — 无需指定维度参数
schema.add_field(FieldSchema("vec", DataType.SPARSE_FLOAT_VECTOR))

# 稀疏向量使用 indices+values 字典格式插入
col.insert([{
    "id": 1,
    "vec": {"indices": [0, 5, 100], "values": [0.5, 0.8, 0.3]},
}])
```

## 版本检测与自动门控

SDK 通过 `SELECT vb_version()` 自动检测已连接的 Vastbase 版本，并对 3.0.9+ 特性进行功能门控。版本信息**按连接缓存**——仅查询一次，后续所有检查复用缓存结果。

### 双重校验：Build + Patch（来自 vb_version()）

Vastbase 通过 Build 号和 Patch 级别共同标识版本：

```
vb_version() 输出:
  version:V3.0 (Build 9)    -> build = 9
  patch:1                   -> patch_level = 1
```

功能门控**同时检查**两个条件：`build >= 9 AND patch_level >= 1`。

```python
from pyvastbase import get_vb_version, check_vb_version

ver = get_vb_version()
print(ver["major"])              # 3
print(ver["minor"])              # 0
print(ver["build"])              # 9  (来自 version:V3.0 (Build 9))
print(ver["patch_level"])        # 1  (来自 patch:1)
print(ver["has_sparsevector"])   # True (build>=9 AND patch_level>=1)
print(ver["has_int8vector"])     # True

# 手动版本检查 (major, minor, build, patch_level)
check_vb_version((3, 0, 9, 1))   # True — build 9 >= 9, patch 1 >= 1
check_vb_version((3, 0, 9, 2))   # False — patch 1 < 2
check_vb_version((3, 0, 8, 1))   # True — 服务器版本高于最低要求
```

所有 3.0.9+ 操作在执行前会**自动校验**服务器版本。若服务器版本过低，会返回具体的错误信息，明确指出哪个条件未满足。

## 索引管理

```python
from pyvastbase import IndexParams, IndexType

# Graph 索引 (HNSW)
params = IndexParams.graph_index(
    m=16,
    ef_construction=64,
    parallel_workers=4,
    auto_quantization=True,           # 3.0.9+: 达到 1 万行时自动启用 PQ/RabitQ
)
col.create_index(field_name="embedding", index_params=params)

# 全文索引，支持 BM25 同义词
ft_params = IndexParams.fulltext_index(
    dictionary="cn_tokenizer",
    algorithm="BM25",
    coefficients="b=0.75:k=1.2",
    synonyms={"search_terms": ["搜索", "检索", "查找"]},
)
col.create_index(field_name="content", index_params=ft_params)
```

## BM25 全文搜索

```python
from pyvastbase import bm25_search_highlight

# 直接模式——高亮单个文本的匹配结果
highlighted = bm25_search_highlight(
    "Vastbase is a vector database for AI",
    "vector database",
    start_sel="<b>",
    stop_sel="</b>",
)
# 结果: 'Vastbase is a <b>vector</b> <b>database</b> for AI'

# 表模式——高亮表中所有匹配行
results = bm25_search_highlight(
    query="向量",
    table_name="articles",
    text_column="content",
    dict_name="cn_tokenizer",
)
# 返回: ['<b>向量</b>数据库是AI应用的核心', ...]
```

## 混合搜索

将向量相似度与标量字段过滤结合，实现灵活的复合查询：

```python
results = col.hybrid_search(
    data=[0.1] * 128,
    filter={
        "$and": [
            {"price": {"$lte": 1000}},
            {"category": {"$in": ["electronics", "books"]}}
        ]
    },
    limit=20,
)

for result in results[0]:
    print(f"ID: {result.id}, Distance: {result.distance}")
    print(f"Price: {result.data.get('price')}")
```

## 缓冲区检查

```python
from pyvastbase import vectorbuffer_inspect, bulkbuffer_inspect

for buf in vectorbuffer_inspect():
    print(buf["buffer_id"], buf["table_name"], buf["status"])

for buf in bulkbuffer_inspect():
    print(buf["table_name"], buf["size"])
```

## MutationResult

所有变更操作返回 `MutationResultWrapper`，同时支持向后兼容的列表访问和完整的 `MutationResult` 接口：

```python
result = col.insert([{"id": 1, "embedding": [0.1] * 128, "text": "hello"}])

# 向后兼容（ID 列表）
list(result)                # [1]
len(result)                 # 1

# MutationResult 接口
result.insert_count         # 1
result.primary_keys         # [1]
result.upsert_count         # 0
result.delete_count         # 0

# 删除
result = col.delete(expr="id >= 100")
result.delete_count         # 5
```

## 用户与权限管理

```python
from pyvastbase import create_user, drop_user, list_users, grant, revoke

create_user(user="reader", password="securepass")
grant(privilege="SELECT", object_type="COLLECTION", object_name="my_vectors", user="reader")
revoke(privilege="SELECT", object_type="COLLECTION", object_name="my_vectors", user="reader")
drop_user(user="reader")
```

## 数据库管理

```python
from pyvastbase import create_database, drop_database, list_databases

create_database(database="newdb")
print(list_databases())    # ['postgres', 'milvus', 'newdb']
drop_database(database="newdb")
```

## 集合生命周期

```python
from pyvastbase import (
    list_collections, has_collection, describe_collection,
    create_collection, drop_collection, rename_collection,
    load_collection, release_collection,
)

create_collection(name="temp", fields=[
    {"name": "id", "dtype": DataType.INT64, "is_primary_key": True},
    {"name": "vec", "dtype": DataType.FLOAT_VECTOR, "dim": 256},
])

print(has_collection("temp"))      # True
info = describe_collection("temp") # 获取 schema 详情
print(info["row_count"], info["columns"])

load_collection("temp")
release_collection("temp")
drop_collection("temp")
```

## 分页搜索

```python
# 批量迭代大量搜索结果
for batch in col.search_iterator(
    data=[0.1] * 128,
    limit=1000,
    batch_size=100,
):
    for result in batch:
        process(result)

# 批量查询迭代
for batch in col.query(batch_size=100):
    for record in batch:
        process(record)
```

## 异常处理

```python
from pyvastbase import (
    ConnectionError, CollectionNotExistsError, VectorDimensionError,
    DataError, SchemaError
)

try:
    col = Collection("my_vectors")
    col.search(data=[[0.1] * 128], limit=5)
except CollectionNotExistsError:
    print("集合不存在")
except VectorDimensionError as e:
    print(f"维度不匹配: 期望 {e.expected}, 实际 {e.actual}")
except ConnectionError:
    print("数据库连接失败")
```

## API 参考

完整 API 参考见: [docs/api-reference.md](docs/api-reference.md)（英文）| [docs/api-reference_zh.md](docs/api-reference_zh.md)（简体中文）

| 模块 | 说明 |
|--------|-------------|
| [Connection](docs/api-reference_zh.md#connection) | connect, get_connection, get_vb_version, check_vb_version, health_check |
| [Schema](docs/api-reference_zh.md#schema) | DataType, FieldSchema, CollectionSchema, create_collection_schema |
| [Collection](docs/api-reference_zh.md#collection) | insert, delete, upsert, search, hybrid_search, query, get, 索引管理 |
| [Index](docs/api-reference_zh.md#index) | IndexType, DistanceType, IndexParams, IndexBuilder, QuantizerType |
| [Search](docs/api-reference_zh.md#search) | SearchParams, SearchResult, SearchQueryBuilder, FulltextSearchBuilder |
| [Utility](docs/api-reference_zh.md#utility) | 服务器信息, 用户/数据库管理, flush/compact, 3.0.9+ 新特性 |
| [ORM](docs/api-reference_zh.md#orm) | Entity, Model, Field, VectorField |
| [Exceptions](docs/api-reference_zh.md#exceptions) | VastbaseException 继承层次 |
| [Async API](docs/api-reference_zh.md#async-api) | AsyncCollection, AsyncConnections |
| [MutationResult](docs/api-reference_zh.md#mutationresult) | MutationResult, MutationResultWrapper |

## 快速 API 参考

### 连接

```python
connect(host, port, database, user, password, alias="default", pool_size=10)
get_connection(alias="default")
remove_connection(alias)
close_all()
list_connections()
health_check()
get_server_version()
get_vb_version()                           # 查询 vb_version()，按连接缓存
check_vb_version((3, 0, 9, 1))             # 检查 (major, minor, build, patch_level)
```

### Schema

```python
FieldSchema(name, dtype, dim=None, is_primary_key=False,
            max_length=None, description="", default_value=None)
CollectionSchema(name, fields, description="", auto_id=False)
create_collection_schema(name="my_coll", dim=128, metric_type=DistanceType.L2)
```

### 数据类型

```python
# 标量类型
DataType.BOOL, .INT16, .INT32, .INT64, .FLOAT, .DOUBLE,
DataType.VARCHAR, .TEXT, .TIMESTAMP, .DATE, .JSON, .UUID,

# 向量类型（对标 pymilvus 规范名称）
DataType.FLOAT_VECTOR          # 所有版本
DataType.INT8_VECTOR           # 3.0.9+
DataType.FLOAT16_VECTOR        # 3.0.9+
DataType.SPARSE_FLOAT_VECTOR   # 3.0.9+

# 辅助方法
DataType.is_vector_type(dtype)
DataType.is_sparse_type(dtype)
DataType.is_dimensionless_type(dtype)
```

### Collection

```python
col = Collection(name, schema=None, using="default")
col.create()
col.drop()
col.exists()
col.truncate()
col.insert(data, normalize_vectors=False)          # -> MutationResultWrapper
col.batch_insert(data, batch_size=100)
col.delete(expr="id > 10") | delete(pks=[1, 2, 3])
col.upsert(data)
col.search(data, anns_field, param, limit, expr, output_fields)
col.hybrid_search(data, anns_field, param, limit, filter, output_fields)
col.query(expr="id < 100", limit=10, offset=0, batch_size=None)
col.get(ids=[1, 2, 3])
col.num_entities / col.is_empty
col.create_index(field_name, index_params)
col.drop_index(field_name)
col.has_index(field_name=None)
col.list_indexes()
```

### 索引与搜索常量

```python
IndexType.GRAPH_INDEX, .HYBRID_ANN, .HNSW, .IVFFLAT, .IVFPQ, .FULLTEXT
DistanceType.L2, .COSINE, .IP
QuantizerType.NONE, .PQ, .RABITQ
SearchType.VECTOR, .HYBRID, .FULLTEXT, .RANGE, .KNN
```

### ORM

```python
from pyvastbase.orm import Entity, Model, Field, VectorField

@Model(collection="documents")
class Document(Entity):
    id = Field(primary_key=True, auto_increment=True)
    title = StringField(max_length=255)
    content = TextField()
    embedding = VectorField(dim=128)

# 从 Entity 生成 schema
schema = Document.to_schema()

# 便捷字段工厂
StringField, TextField, IntField, FloatField, BoolField, DateField, TimestampField
```

### 模块配置

```python
configure(timeout=30.0, pool_size=10, max_overflow=10)
get_config()  # -> {"default_connection": "default", "timeout": 30.0, ...}
```

## 架构

```
pyvastbase/
├── core/                  # 核心类型与抽象
│   ├── constants.py       # IndexType, DistanceType, 版本常量, 算子映射
│   ├── connections.py     # ConnectionConfig, VastbaseConnection (含版本缓存)
│   ├── exceptions.py      # 19 个异常类
│   ├── mutation_result.py # MutationResult, MutationResultWrapper
│   └── schema.py          # FieldSchema, CollectionSchema, DataType
├── collection.py          # Collection 类，完整的 CRUD、搜索、索引操作
├── utility.py             # 50+ 工具函数：用户/数据库/权限, flush/compact, 3.0.9+特性
├── index/
│   └── index_builder.py   # IndexParams (7 种索引类型), IndexBuilder, 工厂方法
├── search/
│   └── search_builder.py  # SearchParams, SearchQueryBuilder, FulltextSearchBuilder
├── utils/                 # SQL 生成, 向量/距离/过滤/结果工具
├── orm/                   # Entity/Model ORM 层 (Django 风格装饰器)
├── async_impl/            # AsyncCollection 等异步对应实现
├── tests/                 # 741+ 测试覆盖所有模块
└── docs/
    ├── api-reference.md   # 完整 API 参考（英文）
    └── api-reference_zh.md # 完整 API 参考（简体中文）
```

## 环境要求

- Python >= 3.9
- psycopg2-binary >= 2.9.9
- Vastbase >= 3.0.8（新向量类型和特性需要 3.0.9+）

## License

MIT
