# PyVastbase API 参考

Python SDK for Vastbase V3 — 对标 PyMilvus 接口风格的 Vastbase 向量引擎 Python SDK。

- **包名**: `pyvastbase`
- **版本**: 0.1.1
- **Python**: >= 3.9
- **Vastbase**: >= 3.0.8（新向量类型和特性需要 3.0.9+）

## 模块

| 模块 | 说明 |
|--------|-------------|
| [Connection](#connection) | 数据库连接管理 |
| [Schema](#schema) | DataType, FieldSchema, CollectionSchema |
| [Collection](#collection) | 集合 CRUD、搜索、查询、索引管理 |
| [Index](#index) | IndexParams, IndexBuilder, IndexType, DistanceType |
| [Search](#search) | SearchParams, SearchResult, SearchQueryBuilder, FulltextSearchBuilder |
| [Utility](#utility) | 服务器信息、用户/数据库/权限管理、3.0.9+ 新特性 |
| [ORM](#orm) | Entity, Model, Field, VectorField, validators |
| [Exceptions](#exceptions) | 异常继承层次 |
| [Async API](#async-api) | AsyncCollection, AsyncConnections |
| [MutationResult](#mutationresult) | MutationResult, MutationResultWrapper |
| [Iterators](#iterators) | SearchIterator, QueryIterator |

---

## Connection

数据库连接管理函数。

### connect()

连接到 Vastbase 数据库。

```python
connect(
    host: str = "localhost",
    port: int = 5432,
    database: str = "postgres",
    user: str = "postgres",
    password: str = "",
    alias: str = "default",
    pool_size: int = 10,
    max_overflow: int = 10,
    timeout: float = 30.0,
) -> VastbaseConnection
```

**参数:**
- `host` (str) — 数据库主机地址。默认值 `"localhost"`。
- `port` (int) — 数据库端口。默认值 `5432`。
- `database` (str) — 数据库名称。默认值 `"postgres"`。
- `user` (str) — 数据库用户。默认值 `"postgres"`。
- `password` (str) — 用户密码。默认值 `""`。
- `alias` (str) — 连接别名，用于后续获取。默认值 `"default"`。
- `pool_size` (int) — 连接池大小。默认值 `10`。
- `max_overflow` (int) — 最大溢出连接数。默认值 `10`。
- `timeout` (float) — 连接超时秒数。默认值 `30.0`。

**返回类型:** `VastbaseConnection`

**返回值:** 以给定的别名注册的 `VastbaseConnection` 对象。

**示例:**
```python
from pyvastbase import connect

conn = connect(
    host="localhost",
    port=5432,
    database="vastbase",
    user="your_user",
    password="your_password",
)
```

### get_connection()

通过别名获取连接。

```python
get_connection(alias: str = "default") -> VastbaseConnection
```

**参数:**
- `alias` (str) — 连接别名。默认值 `"default"`。

**返回类型:** `VastbaseConnection`

### remove_connection()

移除一个连接。

```python
remove_connection(alias: str = "default") -> None
```

**参数:**
- `alias` (str) — 要移除的连接别名。默认值 `"default"`。

### close_all()

关闭所有已注册的连接。

```python
close_all() -> None
```

### list_connections()

列出所有已注册的连接别名。

```python
list_connections() -> List[str]
```

**返回类型:** `List[str]`

### health_check()

对数据库连接执行健康检查。

```python
health_check(alias: str = "default", timeout: float = 5.0) -> Dict[str, Any]
```

**参数:**
- `alias` (str) — 连接别名。
- `timeout` (float) — 检查超时秒数。

**返回类型:** `Dict[str, Any]`

**返回值:** 包含 `status`、`alias`、`latency_ms`、`connected` 字段的字典。

### get_server_version()

获取数据库服务器版本信息。

```python
get_server_version(alias: str = "default") -> Dict[str, Any]
```

**返回类型:** `Dict[str, Any]`

**返回值:** 包含 `full`、`server`、`major`、`minor`、`patch` 字段的字典。

### get_server_status()

获取数据库服务器连接状态。

```python
get_server_status(alias: str = "default") -> Dict[str, Any]
```

**返回类型:** `Dict[str, Any]`

**返回值:** 包含 `connected`、`alias`、`host`、`port`、`database` 字段的字典。

### get_vb_version()

使用 `vb_version()` 函数获取 Vastbase 版本。结果**按连接缓存**——仅一次查询，后续所有检查复用缓存。

```python
get_vb_version(alias: str = "default") -> Dict[str, Any]
```

**返回类型:** `Dict[str, Any]`

**返回值:** 包含版本字段和便捷特征标志的字典：

```python
{
    "major": 3,
    "minor": 0,
    "build": 9,              # 来自 version:V3.0 (Build 9)
    "patch_level": 1,        # 来自 patch:1
    "full": "Vastbase G100 3.0.9 Patch 1",
    "has_sparsevector": True,
    "has_int8vector": True,
    "has_halfvector": True,
    "has_auto_quantization": True,
    "has_bm25_highlight": True,
}
```

### check_vb_version()

检查已连接的 Vastbase 服务器是否满足最低版本要求。

```python
check_vb_version(
    required: Tuple[int, int, int, int] = (3, 0, 9, 1),
    alias: str = "default",
) -> bool
```

**参数:**
- `required` (Tuple[int, int, int, int]) — 所需版本，格式为 `(major, minor, build, patch_level)`。
- `alias` (str) — 连接别名。

**返回类型:** `bool`

**返回值:** 若服务器版本 >= 所需版本则返回 `True`。

**Vastbase 版本格式:**
```
vb_version() 输出:
  version:V3.0 (Build 9)    -> build = 9
  patch:1                   -> patch_level = 1
```

功能门控**同时检查**两个条件：`build >= required_build AND patch_level >= required_patch`。

---

## Schema

定义集合 schema 的类和函数。

### DataType

所有支持的数据类型。

```python
class DataType:
    # 标量类型
    BOOL = "boolean"          # 布尔值
    INT16 = "smallint"        # 16位整数
    INT32 = "integer"         # 32位整数
    INT64 = "bigint"          # 64位整数
    FLOAT = "real"            # 32位浮点数
    DOUBLE = "double precision"  # 64位浮点数
    VARCHAR = "varchar"       # 变长字符串
    TEXT = "text"             # 文本
    TIMESTAMP = "timestamp"   # 时间戳
    DATE = "date"             # 日期
    JSON = "jsonb"            # JSON 二进制
    UUID = "uuid"             # UUID

    # 向量类型（对标 pymilvus 规范名称）
    FLOAT_VECTOR = "floatvector"           # 4字节浮点向量（所有版本）
    BINARY_VECTOR = "binaryvector"         # 二进制向量
    FLOAT16_VECTOR = "halfvector"          # 2字节半精度 fp16（3.0.9+）
    INT8_VECTOR = "int8vector"             # 1字节有符号整型（3.0.9+）
    SPARSE_FLOAT_VECTOR = "sparsevector"   # 稀疏浮点 / BGE-M3（3.0.9+）

    # 向后兼容别名
    HALF_VECTOR = FLOAT16_VECTOR           # 已弃用别名
    SPARSE_VECTOR = SPARSE_FLOAT_VECTOR    # 已弃用别名

    # 类方法
    @classmethod is_vector_type(dtype: str) -> bool        # 判断是否为向量类型
    @classmethod is_sparse_type(dtype: str) -> bool        # 判断是否为稀疏类型
    @classmethod is_dimensionless_type(dtype: str) -> bool  # 判断是否为无维度类型
    @classmethod get_vector_type_dim_format(dtype: str) -> str  # 获取向量类型维度格式化方式
```

### FieldSchema

单个字段/列的 schema 定义。

```python
@dataclass
class FieldSchema:
    name: str                                 # 字段名称
    dtype: str                                # 数据类型
    description: str = ""                     # 描述
    is_primary_key: bool = False              # 是否为主键
    max_length: Optional[int] = None          # 最大长度
    dim: Optional[int] = None                 # 向量维度
    index_type: Optional[IndexType] = None    # 索引类型
    metric_type: Optional[DistanceType] = None  # 距离度量类型
    params: Optional[Dict[str, Any]] = None   # 参数
    default_value: Any = None                 # 默认值
    nullable: bool = True                     # 是否可为空
    auto_increment: bool = False              # 是否自增
```

**方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `to_sql_type()` | `str` | 转换为 SQL 列类型（如 `floatvector(128)`） |
| `to_sql_definition()` | `str` | 生成完整的 SQL 列定义 |
| `is_vector_field()` | `bool` | 判断是否为向量字段 |
| `is_primary()` | `bool` | 判断是否为主键字段 |

**示例:**
```python
from pyvastbase import FieldSchema, DataType, DistanceType

# 标量字段
id_field = FieldSchema(name="id", dtype=DataType.INT64, is_primary_key=True)

# 浮点向量字段
vec_field = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128)

# int8 向量（3.0.9+）
i8_field = FieldSchema(name="compact_vec", dtype=DataType.INT8_VECTOR, dim=256)

# 稀疏向量（3.0.9+）
sp_field = FieldSchema(name="sparse_vec", dtype=DataType.SPARSE_FLOAT_VECTOR)
```

### CollectionSchema

集合（表）的 schema 定义。

```python
class CollectionSchema:
    def __init__(
        self,
        name: str,                             # 集合名称
        description: str = "",                 # 描述
        fields: Optional[List[FieldSchema]] = None,  # 字段定义列表
        auto_id: bool = False,                 # 自动生成主键
        enable_dynamic_fields: bool = False,   # 允许动态字段
    )
```

**属性:**

| 属性 | 类型 | 说明 |
|----------|------|-------------|
| `name` | `str` | 集合名称 |
| `description` | `str` | 集合描述 |
| `fields` | `List[FieldSchema]` | 字段定义 |
| `auto_id` | `bool` | 是否自动生成主键 |
| `enable_dynamic_fields` | `bool` | 是否允许额外 schema 字段 |
| `vector_field_names` | `List[str]` | 向量字段名称列表 |
| `primary_field` | `Optional[FieldSchema]` | 主键字段 |
| `field_names` | `List[str]` | 所有字段名称列表 |

**方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `add_field(field)` | `CollectionSchema` | 添加字段（可链式调用） |
| `add_vector_field(name, dim, ...)` | `CollectionSchema` | 添加向量字段 |
| `add_scalar_field(name, dtype, ...)` | `CollectionSchema` | 添加标量字段 |
| `get_field(name)` | `Optional[FieldSchema]` | 按名称获取字段 |
| `get_vector_fields()` | `Dict[str, FieldSchema]` | 获取所有向量字段 |
| `get_primary_field()` | `Optional[FieldSchema]` | 获取主键字段 |
| `to_sql(if_not_exists=False)` | `str` | 生成 CREATE TABLE SQL |
| `verify_vector_dimensions(vectors)` | `None` | 验证向量维度匹配 |

**示例:**
```python
from pyvastbase import CollectionSchema, FieldSchema, DataType

fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary_key=True),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=128),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
]
schema = CollectionSchema(name="my_vectors", fields=fields)
```

### create_collection_schema()

便捷函数，用于创建简单的集合 schema。

```python
create_collection_schema(
    name: str,
    vector_field: str = "embedding",
    dimension: int = 128,
    id_field: str = "id",
    description: str = "",
    metric_type: DistanceType = DistanceType.L2,
    index_type: IndexType = IndexType.GRAPH_INDEX,
) -> CollectionSchema
```

**返回值:** 带有一个自增 ID 字段和一个向量字段的 `CollectionSchema`。

---

## Collection

操作 Vastbase 集合（表）的主类。

### Collection

```python
class Collection:
    def __init__(
        self,
        name: str,                              # 集合名称
        schema: Optional[CollectionSchema] = None,  # Schema（从数据库懒加载）
        using: str = "default",                 # 连接别名
        timeout: Optional[float] = None,        # 操作超时
    )
```

**属性:**

| 属性 | 类型 | 说明 |
|----------|------|-------------|
| `name` | `str` | 集合名称 |
| `schema` | `CollectionSchema` | 集合 schema（从 DB 懒加载） |
| `description` | `str` | 集合描述 |
| `num_entities` | `int` | 集合中的实体数量 |
| `is_empty` | `bool` | 若集合为空则为 True |
| `index_params` | `Dict[str, Any]` | 当前索引参数 |

**DDL 操作:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `create(timeout=None)` | `None` | 创建集合表 |
| `drop(timeout=None)` | `None` | 删除集合表 |
| `exists()` | `bool` | 检查集合是否存在 |
| `truncate(timeout=None)` | `None` | 截断（清空）集合 |
| `refresh_collection(timeout=None)` | `None` | 执行 ANALYZE 更新统计信息 |
| `has_collection_revision(revision=None)` | `bool \| Dict` | 检查/获取集合版本信息 |

**索引操作:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `create_index(field_name, index_params)` | `None` | 在字段上创建索引 |
| `drop_index(field_name)` | `None` | 删除字段上的索引 |
| `has_index(field_name=None)` | `bool` | 检查索引是否存在 |
| `list_indexes()` | `List[str]` | 列出所有索引名称 |
| `get_index(field_name=None)` | `Dict[str, Any]` | 获取索引信息 |

**数据操作:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `insert(data, timeout=None, normalize_vectors=False)` | `MutationResultWrapper` | 插入实体 |
| `batch_insert(data, batch_size=100, ...)` | `MutationResultWrapper` | 分批插入 |
| `delete(expr=None, pks=None, timeout=None)` | `MutationResultWrapper` | 删除实体 |
| `upsert(data, timeout=None)` | `MutationResultWrapper` | 冲突时插入或更新 |
| `query(expr, output_fields, limit, offset, ...)` | `List[Dict] \| QueryIterator` | 查询实体 |
| `get(ids, output_fields, timeout)` | `List[Dict[str, Any]]` | 按主键获取实体 |
| `get_entity_by_id(ids, output_fields, timeout)` | `List[Dict[str, Any]]` | `get()` 的别名 |

**搜索操作:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `search(data, anns_field, param, limit, expr, ...)` | `SearchResults` | 向量相似度搜索 |
| `hybrid_search(data, anns_field, param, limit, filter, ...)` | `SearchResults` | 向量 + 标量过滤搜索 |
| `search_iterator(data, anns_field, param, limit, expr, ...)` | `SearchIterator` | 分页搜索迭代器 |

### Collection.insert()

向集合插入数据。

```python
collection.insert(
    data: Union[List[Dict[str, Any]], Dict[str, Any]],
    timeout: Optional[float] = None,
    normalize_vectors: bool = False,
) -> MutationResultWrapper
```

**参数:**
- `data` (List[Dict] | Dict) — 要插入的记录。每个字典将字段名称映射到值。
- `timeout` (float | None) — 操作超时秒数。
- `normalize_vectors` (bool) — 是否在插入前对向量字段进行 L2 归一化。

**返回类型:** `MutationResultWrapper`

**返回值:** 一个同时支持列表式访问（`list(result)`）和 `MutationResult` 属性（`result.insert_count`、`result.primary_keys`）的包装器。

**示例:**
```python
result = collection.insert([
    {"id": 1, "embedding": [0.1] * 128, "text": "hello world"},
    {"id": 2, "embedding": [0.2] * 128, "text": "goodbye"},
])

# 列表访问（向后兼容）
print(list(result))          # [1, 2]

# MutationResult 方式访问
print(result.insert_count)   # 2
print(result.primary_keys)   # [1, 2]
```

### Collection.insert() — 稀疏向量

对于 `DataType.SPARSE_FLOAT_VECTOR`，使用字典格式：

```python
collection.insert([{
    "id": 1,
    "sparse_vec": {
        "indices": [0, 5, 100],
        "values": [0.5, 0.8, 0.3],
    }
}])
```

### Collection.delete()

从集合中删除实体。

```python
collection.delete(
    expr: Optional[str] = None,
    pks: Optional[List[Any]] = None,
    timeout: Optional[float] = None,
) -> MutationResultWrapper
```

**参数:**
- `expr` (str | None) — 过滤表达式（SQL WHERE 子句）。
- `pks` (List[Any] | None) — 要删除的主键值列表。
- `timeout` (float | None) — 操作超时秒数。

**注意:** `expr` 和 `pks` 互斥，不能同时使用。

**返回类型:** `MutationResultWrapper`

**示例:**
```python
# 按表达式删除
collection.delete(expr="id >= 95")

# 按主键删除
collection.delete(pks=[1, 2, 3])
```

### Collection.upsert()

Upsert 数据（冲突时插入或更新）。

```python
collection.upsert(
    data: Union[List[Dict[str, Any]], Dict[str, Any]],
    timeout: Optional[float] = None,
) -> MutationResultWrapper
```

**参数:**
- `data` (List[Dict] | Dict) — 要 upsert 的数据。对象被深拷贝，原始对象不会被修改。
- `timeout` (float | None) — 操作超时秒数。

**返回类型:** `MutationResultWrapper`

**返回值:** 带有 `upsert_count` 和 `primary_keys` 属性的包装器。

**实现:** 使用 `INSERT ... ON CONFLICT (pk) DO UPDATE SET ...`。

### Collection.search()

向量相似度搜索。

```python
collection.search(
    data: Union[List[float], List[List[float]]],
    anns_field: Optional[str] = None,
    param: Optional[Dict[str, Any]] = None,
    limit: int = 10,
    expr: Optional[str] = None,
    output_fields: Optional[List[str]] = None,
    timeout: Optional[float] = None,
    normalize_vectors: bool = False,
) -> SearchResults
```

**参数:**
- `data` (List[float] | List[List[float]]) — 查询向量。
- `anns_field` (str | None) — 要搜索的向量字段名称。若为 None 则自动检测。
- `param` (Dict | None) — 搜索参数（`ef`、`metric_type`）。
- `limit` (int) — 要返回的结果数量。默认值 `10`。
- `expr` (str | None) — 过滤表达式（SQL WHERE 子句）。
- `output_fields` (List[str] | None) — 要在结果中返回的字段。
- `timeout` (float | None) — 操作超时秒数。
- `normalize_vectors` (bool) — 是否在搜索前归一化查询向量。

**返回类型:** `SearchResults`

**返回值:** 包含匹配结果及距离的 `SearchResults` 对象。

**示例:**
```python
results = collection.search(
    data=[[0.15] * 128],
    anns_field="embedding",
    limit=5,
    expr="id < 100",
    output_fields=["id", "text"],
)

# 访问结果
for result in results[0]:
    print(f"ID: {result.id}, Distance: {result.distance}")
    print(f"Data: {result.data}")
```

### Collection.hybrid_search()

混合搜索，将向量相似度与标量字段过滤结合。

```python
collection.hybrid_search(
    data: Union[List[float], List[List[float]]],
    anns_field: Optional[str] = None,
    param: Optional[Dict[str, Any]] = None,
    limit: int = 10,
    filter: Optional[Union[Dict[str, Any], str]] = None,
    output_fields: Optional[List[str]] = None,
    timeout: Optional[float] = None,
    normalize_vectors: bool = False,
) -> SearchResults
```

**参数:**
- `filter` (Dict | str | None) — 过滤表达式。支持 MongoDB 风格的字典过滤器和原始 SQL。

**支持的过滤器运算符（字典模式）:**

| 运算符 | 说明 | 示例 |
|----------|-------------|---------|
| `$eq` | 等于 | `{"field": {"$eq": value}}` |
| `$ne` | 不等于 | `{"field": {"$ne": value}}` |
| `$gt` | 大于 | `{"field": {"$gt": value}}` |
| `$gte` | 大于等于 | `{"field": {"$gte": value}}` |
| `$lt` | 小于 | `{"field": {"$lt": value}}` |
| `$lte` | 小于等于 | `{"field": {"$lte": value}}` |
| `$in` | 在列表中 | `{"field": {"$in": [a, b]}}` |
| `$nin` | 不在列表中 | `{"field": {"$nin": [a, b]}}` |
| `$between` | 在范围内 | `{"field": {"$between": [a, b]}}` |
| `$like` | 模糊匹配 | `{"field": {"$like": "%pattern%"}}` |
| `$ilike` | 不区分大小写的模糊匹配 | `{"field": {"$ilike": "%pattern%"}}` |
| `$and` | 逻辑与 | `{"$and": [filter1, filter2]}` |
| `$or` | 逻辑或 | `{"$or": [filter1, filter2]}` |

**示例:**
```python
results = collection.hybrid_search(
    data=[0.1] * 128,
    filter={
        "$and": [
            {"price": {"$lte": 1000}},
            {"category": {"$in": ["electronics", "books"]}}
        ]
    },
    limit=20,
)
```

### Collection.query()

使用 SQL WHERE 子句查询实体。

```python
collection.query(
    expr: Optional[str] = None,
    output_fields: Optional[List[str]] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    timeout: Optional[float] = None,
    batch_size: Optional[int] = None,
) -> Union[List[Dict[str, Any]], QueryIterator]
```

**参数:**
- `expr` (str | None) — 过滤表达式（SQL WHERE 子句）。
- `output_fields` (List[str] | None) — 要返回的字段。
- `limit` (int | None) — 最大结果数。
- `offset` (int | None) — 分页偏移量。
- `timeout` (float | None) — 操作超时秒数。
- `batch_size` (int | None) — 若指定，则返回按批生成的 `QueryIterator`。

**返回类型:** `List[Dict[str, Any]]` 或 `QueryIterator`

### Collection.get()

按主键获取实体。

```python
collection.get(
    ids: Union[List[Any], Any],
    output_fields: Optional[List[str]] = None,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]
```

**参数:**
- `ids` (List[Any] | Any) — 主键值。
- `output_fields` (List[str] | None) — 要返回的字段。
- `timeout` (float | None) — 操作超时秒数。

**返回类型:** `List[Dict[str, Any]]`

### Collection.get_entity_by_id()

`get()` 的别名，用于 PyMilvus API 兼容性。

```python
collection.get_entity_by_id(
    ids: Union[List[Any], Any],
    output_fields: Optional[List[str]] = None,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]
```

### Collection.search_iterator()

为大量搜索结果创建分页搜索迭代器。

```python
collection.search_iterator(
    data: Union[List[float], List[List[float]]],
    anns_field: Optional[str] = None,
    param: Optional[Dict[str, Any]] = None,
    limit: int = 100,
    expr: Optional[str] = None,
    output_fields: Optional[List[str]] = None,
    timeout: Optional[float] = None,
    batch_size: int = 100,
    normalize_vectors: bool = False,
) -> SearchIterator
```

**示例:**
```python
for batch in collection.search_iterator(
    data=[0.1] * 128,
    limit=1000,
    batch_size=100,
):
    process(batch)
```

### Collection.create_index()

在字段上创建索引。

```python
collection.create_index(
    field_name: str,
    index_params: Optional[IndexParams] = None,
    timeout: Optional[float] = None,
) -> None
```

### Collection.drop_index()

删除字段上的索引。

```python
collection.drop_index(
    field_name: str,
    timeout: Optional[float] = None,
) -> None
```

---

## Index

### IndexType

```python
class IndexType(Enum):
    GRAPH_INDEX = "graph_index"   # 优化版 HNSW（推荐）
    HYBRID_ANN = "hybridann"      # 混合向量-标量索引
    HNSW = "hnsw"                 # 旧版 HNSW
    IVFFLAT = "ivfflat"           # IVF Flat 索引
    IVFPQ = "ivfpq"               # IVF 乘积量化
    DISKANN = "diskann"           # 基于磁盘的 ANN
    FULLTEXT = "fulltext"         # BM25 全文搜索索引
```

### DistanceType

```python
class DistanceType(Enum):
    L2 = "l2"            # 欧氏距离 (<->)
    COSINE = "cosine"    # 余弦距离 (<=>)
    IP = "ip"            # 内积 (<#>)

    # 每种向量类型的算子类（3.0.9+）
    L2_OPS = "floatvector_l2_ops"
    COSINE_OPS = "floatvector_cosine_ops"
    IP_OPS = "floatvector_ip_ops"
    INT8_L2_OPS = "int8vector_l2_ops"
    # ...（完整列表见下方 VECTOR_OPERATOR_MAPPING）
```

### VECTOR_OPERATOR_MAPPING（3.0.9+）

将 `(向量类型, 距离度量)` 映射到创建索引时使用的算子类：

```python
VECTOR_OPERATOR_MAPPING = {
    "floatvector": {"l2": "floatvector_l2_ops", "cosine": "floatvector_cosine_ops", "ip": "floatvector_ip_ops"},
    "int8vector": {"l2": "int8vector_l2_ops", "cosine": "int8vector_cosine_ops", "ip": "int8vector_ip_ops"},
    "halfvector": {"l2": "halfvector_l2_ops", "cosine": "halfvector_cosine_ops", "ip": "halfvector_ip_ops"},
    "sparsevector": {"ip": "sparsevector_ip_ops", "cosine": "sparsevector_cosine_ops"},
}
```

### QuantizerType

```python
class QuantizerType(Enum):
    NONE = "none"     # 不量化
    PQ = "pq"         # 乘积量化
    RABITQ = "rabitq" # RaBitQ 量化
```

### IndexParams

创建向量索引的参数。

```python
@dataclass
class IndexParams:
    # 基本
    index_type: IndexType = IndexType.GRAPH_INDEX   # 索引类型
    metric_type: DistanceType = DistanceType.L2     # 距离度量类型
    dimension: Optional[int] = None                 # 维度

    # Graph 索引 (HNSW)
    m: int = 16                          # 最大连接数 (4-64)
    ef_construction: int = 64            # 构建候选数 (4-512)
    parallel_workers: int = 0            # 并行构建线程数
    quantizer: QuantizerType = QuantizerType.NONE  # 量化方式

    # IVFFlat
    ivf_nlist: int = 100                 # 聚类数
    enable_toast: bool = True             # 是否启用 TOAST

    # IVFPQ
    num_subquantizers: int = 8           # 每个向量的子向量数
    nbits: int = 8                       # 每个子向量的位数
    by_residual: bool = True             # 是否使用残差

    # DiskANN
    occlusion_factor: float = 1.2        # 遮挡因子
    enable_quantization: bool = False    # 是否启用量化
    enable_subgraph: bool = False        # 是否启用子图

    # HybridANN
    fillfactor: int = 90                 # 填充因子

    # Fulltext
    dicts: str = "cn_tokenizer"          # 分词词典
    algorithms: str = "BM25"             # 算法
    coefficients: str = "b=0.75:k=1.2"   # BM25 系数

    # Vastbase 3.0.9+
    auto_quantization: bool = True         # 达到 1 万行时自动启用 PQ/RabitQ
    synonyms: Optional[Dict[str, List[str]]] = None  # 全文索引同义词字典
```

**工厂方法:**

```python
IndexParams.graph_index(m=16, ef_construction=64, parallel_workers=0, metric_type=L2, quantizer=NONE) -> IndexParams
IndexParams.hybrid_index(m=16, ef_construction=64, parallel_workers=0) -> IndexParams
IndexParams.fulltext_index(dictionary="cn_tokenizer", algorithm="BM25", coefficients="b=0.75:k=1.2") -> IndexParams
```

**方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `to_sql_params()` | `str` | 转换为 SQL 格式用于 CREATE INDEX |
| `to_dict()` | `Dict` | 转换为字典 |
| `from_dict(data)` | `IndexParams` | 从字典创建 |

**示例:**
```python
# 带 auto_quantization 的 Graph 索引（3.0.9+）
params = IndexParams.graph_index(
    m=16, ef_construction=64,
    parallel_workers=4,
    auto_quantization=True,
)
col.create_index(field_name="embedding", index_params=params)

# 带同义词的全文索引
ft_params = IndexParams.fulltext_index(
    dictionary="cn_tokenizer",
    algorithm="BM25",
    coefficients="b=0.75:k=1.2",
    synonyms={"search": ["搜索", "检索", "查找"]},
)
col.create_index(field_name="content", index_params=ft_params)
```

### IndexBuilder

用于构建索引 SQL 的流畅式构建器。

```python
class IndexBuilder(table_name: str):
    def set_index_name(name: str) -> IndexBuilder       # 设置索引名称
    def set_column(column: str) -> IndexBuilder           # 设置列
    def set_params(params: IndexParams) -> IndexBuilder   # 设置参数
    def graph_index(m=16, ef_construction=64, ...) -> IndexBuilder    # Graph 索引
    def hybrid_index(**kwargs) -> IndexBuilder            # 混合索引
    def fulltext_index(**kwargs) -> IndexBuilder          # 全文索引
    def if_not_exists(flag=True) -> IndexBuilder          # IF NOT EXISTS
    def concurrent(flag=True) -> IndexBuilder             # CONCURRENTLY
    def build() -> str  # 返回 SQL 字符串
```

### create_vector_index()

构建向量索引 SQL 语句。

```python
create_vector_index(
    index_name: str,
    table_name: str,
    column_name: str,
    index_type: IndexType = IndexType.GRAPH_INDEX,
    metric_type: DistanceType = DistanceType.L2,
) -> str
```

### create_fulltext_index()

构建全文搜索索引 SQL 语句。

```python
create_fulltext_index(
    index_name: str,
    table_name: str,
    column_name: str,
    algorithm: str = "BM25",
) -> str
```

---

## Search

### SearchType

```python
class SearchType(Enum):
    VECTOR = "vector"       # 纯向量相似度搜索
    HYBRID = "hybrid"       # 向量 + 标量过滤
    FULLTEXT = "fulltext"   # 全文搜索
    RANGE = "range"         # 范围搜索（距离阈值内）
    KNN = "knn"             # K 近邻搜索
```

### SearchParams

搜索操作参数。

```python
@dataclass
class SearchParams:
    anns_field: str = "embedding"          # 向量字段名称
    search_type: SearchType = SearchType.VECTOR  # 搜索类型
    metric_type: DistanceType = DistanceType.L2  # 距离度量类型
    top_k: int = 10                              # 返回结果数量 (k)
    radius: Optional[float] = None               # 范围搜索半径
    range_filter: Optional[float] = None         # 范围上界
    hnsw_ef_search: int = 100                    # HNSW 搜索参数
    ivf_probes: int = 1                          # IVF 探测数
    diskann_search_list_size: int = 100          # DiskANN 搜索列表大小
    diskann_num_cached_nodes: int = 128          # DiskANN 缓存节点数
    parallel_workers: int = 0                    # 并行搜索线程数
    vector_buffers: int = 3145728                # 向量缓冲区大小
    vector_buffer_thread_num: int = 2            # 向量缓冲区线程数
    output_fields: Optional[List[str]] = None    # 输出字段列表
```

**方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `to_sql_params()` | `Dict[str, Any]` | 转换为 SQL 参数 |
| `get_limit_sql()` | `str` | 获取 LIMIT 子句 |
| `from_dict(data)` | `SearchParams` | 从字典创建 |

### SearchResult

单个搜索结果。

```python
@dataclass
class SearchResult:
    id: Any                      # 主键值
    distance: float              # 距离/相似度得分
    data: Dict[str, Any]         # 行数据
    rank: Optional[int] = None   # 结果中的排名
```

**属性:**
- 可通过类字典接口访问字段: `result["distance"]`、`result["id"]`、`result["field_name"]`
- `to_dict()` — 转换为字典

### SearchResults

多个搜索结果的容器。

```python
@dataclass
class SearchResults:
    results: List[List[SearchResult]]      # 按查询向量组织
    num_queries: int                       # 查询次数
    elapsed_time: float                    # 查询耗时
    queries: Optional[List[List[float]]]   # 使用的查询向量
```

**方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `__getitem__(index)` | `List[SearchResult]` | 按查询索引获取结果 |
| `get_result(query_index=0)` | `List[SearchResult]` | 获取指定查询的结果 |
| `distances(query_index=0)` | `List[float]` | 获取指定查询索引的距离 |
| `ids(query_index=0)` | `List[Any]` | 获取指定查询索引的 ID |
| `to_list()` | `List[List[Dict]]` | 将所有结果转换为字典列表 |
| `add_result(query_index, results)` | `None` | 为指定查询添加结果 |

### SearchQueryBuilder

用于构建搜索查询的流畅式构建器。

```python
class SearchQueryBuilder(table_name: str):
    def set_vector_field(field: str) -> SearchQueryBuilder       # 设置向量字段
    def set_queries(queries: List[float] | List[List[float]]) -> SearchQueryBuilder  # 设置查询向量
    def set_params(params: SearchParams) -> SearchQueryBuilder   # 设置搜索参数
    def set_filter(expression: str) -> SearchQueryBuilder        # 设置过滤条件
    def set_output_fields(fields: List[str]) -> SearchQueryBuilder  # 设置输出字段
    def set_limit(k: int) -> SearchQueryBuilder                  # 设置返回数量
    def set_radius(radius: float) -> SearchQueryBuilder          # 设置范围搜索半径
    def set_ef_search(ef: int) -> SearchQueryBuilder             # 设置 HNSW ef_search
    def group_by_field(field: str) -> SearchQueryBuilder         # 设置 GROUP BY 字段
    def order_by_field(field: str, direction="ASC") -> SearchQueryBuilder  # 设置 ORDER BY
    def build() -> Tuple[str, List[Tuple]]                       # 构建 SQL，返回 (sql, params)
    def build_batch() -> Tuple[str, List[Tuple]]                 # 构建批量查询
```

### FulltextSearchBuilder

全文搜索查询构建器。

```python
class FulltextSearchBuilder(table_name: str):
    def set_text_field(field: str) -> FulltextSearchBuilder      # 设置文本字段
    def set_query(text: str) -> FulltextSearchBuilder            # 设置查询文本
    def set_output_fields(fields: List[str]) -> FulltextSearchBuilder  # 设置输出字段
    def set_filter(expression: str) -> FulltextSearchBuilder     # 设置过滤条件
    def set_limit(k: int) -> FulltextSearchBuilder               # 设置返回数量
    def order_by_score(ascending=True) -> FulltextSearchBuilder  # 按相关度排序
    def build() -> Tuple[str, Tuple]                             # 构建 SQL
```

### search_vector()

构建向量搜索查询。

```python
search_vector(
    table_name: str,
    vector_field: str,
    query_vector: List[float],
    top_k: int = 10,
    metric_type: DistanceType = DistanceType.L2,
    filter_expr: Optional[str] = None,
    output_fields: Optional[List[str]] = None,
) -> str
```

---

## Utility

### 连接与服务器

```python
# 已在上述 Connection 章节中记录
connect(host, port, database, user, password, alias, pool_size, max_overflow, timeout)
add_connection(alias, host, port, database, user, password)
get_connection(alias="default")
remove_connection(alias="default")
close_all()
list_connections()
health_check(alias="default", timeout=5.0)
get_server_version(alias="default")
get_server_status(alias="default")
get_vb_version(alias="default")
check_vb_version(required=(3, 0, 9, 1), alias="default")
```

### 集合管理

```python
list_collections(alias="default", timeout=None) -> List[str]   # 列出所有集合
has_collection(name: str, alias="default") -> bool              # 检查集合是否存在
describe_collection(name: str, alias="default") -> Dict[str, Any]  # 获取集合 schema 详情
create_collection(name, schema=None, fields=None, description="", auto_id=False, enable_dynamic_fields=False, alias="default", timeout=None) -> Collection  # 创建集合
drop_collection(name, alias="default", timeout=None) -> None   # 删除集合
rename_collection(old_name, new_name, alias="default", timeout=None) -> None  # 重命名集合
```

### 集合生命周期（PyMilvus 兼容）

```python
load_collection(collection_name, alias="default", timeout=None) -> None        # 加载集合到内存
release_collection(collection_name, alias="default", timeout=None) -> None     # 从内存释放集合
refresh_collection(collection_name, timeout=None, using="default") -> None     # 刷新集合统计信息
has_collection_revision(collection_name, revision=None, timeout=None, using="default") -> Union[bool, Dict]  # 检查/获取集合版本
```

### Flush 与 Compact

```python
flush(collection_names=None, alias="default", timeout=None) -> Dict[str, Any]  # 刷写集合数据
flush_sync(collection_names=None, timeout=30.0, interval=0.5, alias="default") -> bool  # 同步刷写
get_flush_state(flush_ts, collection_name=None, segment_name=None, alias="default") -> str  # 获取刷写状态
compact(collection_name, timeout=None, alias="default") -> int                    # 手动压缩集合
get_compact_state(compaction_id, alias="default") -> str                          # 获取压缩状态
get_collection_stats(collection_name, alias="default", timeout=None) -> Dict[str, Any]  # 获取集合统计信息
```

### 索引状态

```python
get_index_state(collection_name, index_name, alias="default") -> str              # 获取索引构建状态
get_index_build_progress(collection_name, index_name, alias="default") -> Dict[str, Any]  # 获取索引构建进度
wait_for_index_building_complete(collection_name, index_name, timeout=300.0, interval=1.0, alias="default") -> bool  # 等待索引构建完成
wait_for_loading_complete(collection_name, timeout=300.0, interval=1.0, alias="default") -> bool  # 等待加载完成
get_loading_progress(collection_name, alias="default") -> Dict[str, Any]          # 获取加载进度
get_query_segment_info(collection_name, query_ts=None, alias="default", timeout=None) -> List[Dict]  # 获取查询段信息
```

### 用户管理

```python
create_user(user: str, password: str, timeout=None, using="default") -> bool     # 创建用户
drop_user(user: str, timeout=None, using="default") -> bool                      # 删除用户
reset_password(user: str, new_password: str, timeout=None, using="default") -> bool  # 重置密码
list_users(timeout=None, using="default") -> List[str]                           # 列出所有用户
```

### 权限管理

```python
grant(privilege: str, object_type: str, object_name: str, user: str, timeout=None, using="default") -> bool   # 授予权限
revoke(privilege: str, object_type: str, object_name: str, user: str, timeout=None, using="default") -> bool  # 撤销权限
```

**支持的权限:** `SELECT`, `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, `REFERENCES`, `TRIGGER`, `ALL`, `ALL PRIVILEGES`, `CREATE`, `CONNECT`, `TEMPORARY`, `EXECUTE`, `USAGE`

**对象类型:** `TABLE`, `COLLECTION`（映射到 TABLE）, `DATABASE`

### 数据库管理

```python
create_database(database: str, timeout=None, using="default") -> bool   # 创建数据库
drop_database(database: str, timeout=None, using="default") -> bool     # 删除数据库
list_databases(timeout=None, using="default") -> List[str]              # 列出所有数据库
```

### 别名管理

```python
create_alias(collection_name: str, alias: str, timeout=None, using="default") -> None    # 创建别名
drop_alias(alias: str, timeout=None, using="default") -> None                            # 删除别名
alter_alias(collection_name: str, alias: str, timeout=None, using="default") -> None     # 修改别名指向
```

### Vastbase 3.0.9+ 特性

#### bm25_search_highlight()

使用 Vastbase 原生的 `bm25_search_highlight` 函数高亮匹配文本。

```python
bm25_search_highlight(
    text: str,                              # 要高亮的文档文本
    query: str,                             # 搜索查询字符串
    table_name: Optional[str] = None,       # 表模式：表名
    text_column: Optional[str] = None,      # 表模式：文本列名
    alias: str = "default",                 # 连接别名
    start_sel: str = "<b>",                 # 高亮起始标记
    stop_sel: str = "</b>",                 # 高亮结束标记
    dict_name: Optional[str] = None,        # 分词词典
) -> Union[str, List[str]]
```

**两种模式:**
1. **直接模式**（仅提供 text）: 高亮单个文本字符串。
2. **表模式**（提供 table_name + text_column）: 高亮表中所有行。

**示例:**
```python
# 直接模式
result = bm25_search_highlight("Vastbase is a vector database", "vector database")
# 'Vastbase is a <b>vector</b> <b>database</b>'

# 表模式
results = bm25_search_highlight(
    query="向量",
    table_name="articles",
    text_column="content",
    dict_name="cn_tokenizer",
)
```

#### vectorbuffer_inspect()

检查向量缓冲区信息。

```python
vectorbuffer_inspect(alias="default", buffer_id=None) -> List[Dict[str, Any]]
```

#### bulkbuffer_inspect()

检查批量缓冲区信息。

```python
bulkbuffer_inspect(alias="default", buffer_id=None) -> List[Dict[str, Any]]
```

### 向量工具函数

```python
normalize_vector(vector: List[float]) -> List[float]                             # 归一化向量
calculate_distance(vec1: List[float], vec2: List[float], metric: str = "l2") -> float  # 计算两点距离
calc_distance(vectors_left: List[List[float]], vectors_right: List[List[float]], metric="L2", timeout=None, alias="default") -> List[List[float]]  # 批量计算距离
batch_iterator(items: List[Any], batch_size: int) -> Generator                   # 按批次生成迭代器
```

### 搜索迭代

```python
search_iterator(
    collection_name: str,
    query_vector: Union[List[float], List[List[float]]],
    search_field: Optional[str] = None,
    search_params: Optional[Dict[str, Any]] = None,
    output_fields: Optional[List[str]] = None,
    limit: int = 100,
    batch_size: int = 100,
    iteration_token: Optional[str] = None,
    timeout: Optional[float] = None,
    using: str = "default",
) -> SearchIterator
```

### 模块配置

```python
configure(**kwargs) -> None     # 配置 pyvastbase 设置
get_config() -> dict            # 获取当前配置
```

**可配置选项:** `default_connection`, `timeout`, `pool_size`, `max_overflow`。

---

## ORM

Django 风格的 ORM，用于通过 Entity 类和 Field 描述符来定义向量数据库集合。

### Entity

ORM 实体基类。使用 `EntityMeta` 元类自动收集 Field 描述符并构建字段注册表。

```python
from pyvastbase.orm import Entity, Field, VectorField, Model

@Model(collection="documents")
class Document(Entity):
    id = Field(primary_key=True, auto_increment=True)
    title = StringField(max_length=255)
    content = TextField()
    embedding = VectorField(dim=128)

# 创建实例
doc = Document(id=1, title="Hello", embedding=[0.1] * 128)
print(doc.title)          # "Hello"
doc.title = "Updated"     # 触发字段验证
```

**类方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `to_schema(collection_name, description, enable_dynamic_fields)` | `CollectionSchema` | 从实体字段生成 schema |
| `from_dict(data)` | `Entity` | 从字典创建实例 |
| `from_record(record, fields)` | `Entity` | 从数据库记录元组创建实例 |
| `get_collection_name()` | `str \| None` | 获取关联的集合名称 |
| `get_primary_key()` | `str \| None` | 获取主键字段名称 |
| `get_vector_fields()` | `Dict[str, FieldInfo]` | 获取所有向量字段 |
| `get_fields()` | `Dict[str, FieldInfo]` | 获取所有字段 |

**实例方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `to_dict()` | `Dict` | 将实体转换为字典 |
| `to_record()` | `Dict` | 转换为数据库记录（可空字段若为 None 则跳过） |
| `validate(raise_on_error=True)` | `bool` | 验证所有字段 |
| `validate_vector(field_name)` | `bool` | 验证向量字段 |
| `normalize_vector(field_name)` | `List[float]` | 归一化向量到单位长度 |
| `ensure_vector_dim(field_name, target_dim)` | `List[float]` | 填充/截断到目标维度 |
| `distance_to(other, field_name, metric)` | `float` | 计算两个实体向量之间的距离 |
| `similarity_to(other, field_name, metric)` | `float` | 计算两个实体向量之间的相似度 |

**批量类方法:**

| 方法 | 返回值 | 说明 |
|--------|---------|-------------|
| `validate_batch(entities)` | `Dict[int, List[str]]` | 验证多个实体 |
| `normalize_batch(entities, field_name)` | `List[List[float]]` | 批量归一化向量 |
| `extract_vectors(entities, field_name)` | `List[List[float]]` | 从批量实体中提取向量 |
| `to_formatted_dict(entities, ...)` | `List[Dict]` | 将批量实体格式化为字典列表 |

### Model

类装饰器，用于设置 Entity 类的集合名称和额外配置。

```python
def Model(collection: Optional[str] = None, **kwargs):
    """
    参数:
        collection: 集合名称（默认为类名小写形式）
        **kwargs: 额外配置，存储为 _model_<key>
    """
```

### Field

用于定义实体字段的描述符。支持验证、默认值、可空、自增和索引配置。

```python
Field(
    field_type: str = "text",
    primary_key: bool = False,
    auto_increment: bool = False,
    nullable: bool = True,
    default: Any = None,
    max_length: Optional[int] = None,
    dim: Optional[int] = None,
    description: str = "",
    index_type: Optional[str] = None,
    metric_type: Optional[str] = None,
    index_params: Optional[Dict[str, Any]] = None,
    validator: Optional[Callable] = None,
)
```

### VectorField

`Field(field_type="floatvector", dim=dim)` 的快捷方式。

```python
VectorField(
    dim: int,
    description: str = "",
    index_type: Optional[str] = None,
    metric_type: Optional[str] = None,
    validator: Optional[Callable] = None,
)
```

### 便捷字段工厂

```python
StringField(max_length=255, **kwargs)    # -> Field(field_type="varchar", ...)
TextField(**kwargs)                      # -> Field(field_type="text", ...)
IntField(**kwargs)                       # -> Field(field_type="integer", ...)
FloatField(**kwargs)                     # -> Field(field_type="real", ...)
BoolField(**kwargs)                      # -> Field(field_type="boolean", ...)
DateField(**kwargs)                      # -> Field(field_type="date", ...)
TimestampField(**kwargs)                 # -> Field(field_type="timestamp", ...)
```

### FieldInfo

从 Field 描述符提取的元数据数据类，存储在 `Entity._fields` 注册表中。

```python
@dataclass
class FieldInfo:
    name: str
    field_type: str
    description: str = ""
    max_length: Optional[int] = None
    nullable: bool = True
    default: Any = None
    dim: Optional[int] = None
    is_primary_key: bool = False
    auto_increment: bool = False
    index_type: Optional[str] = None
    metric_type: Optional[str] = None
    index_params: Optional[Dict[str, Any]] = None
    validator: Optional[Callable] = None

    def to_field_schema() -> FieldSchema  # 转换为核心 schema FieldSchema
```

### 验证器

用于 `Field(validator=...)` 的内置验证函数。

```python
validate_not_empty(value) -> str   # 若为空或全空白则抛出 ValueError
validate_length(min, max)          # 返回检查字符串长度的验证器
validate_range(min, max)           # 返回检查数值范围的验证器
```

**带验证器的示例:**

```python
class Product(Entity):
    name = StringField(max_length=100, validator=validate_not_empty)
    price = FloatField(validator=validate_range(0.01, 999999.99))
    description = TextField(validator=validate_length(10, 5000))
```

---

## Exceptions

所有异常均继承自 `VastbaseException`。

```python
class VastbaseException(Exception)
    def __init__(message: str = "", code: Optional[int] = None)

class ConnectionError(VastbaseException)          # 连接失败
class ParamError(VastbaseException)               # 无效参数
class SchemaError(VastbaseException)              # Schema 问题
class IndexError(VastbaseException)               # 索引操作失败
class CollectionError(VastbaseException)          # 集合操作失败
class DataError(VastbaseException)                # 数据操作失败
class SearchError(VastbaseException)              # 搜索操作失败
class ExpressionError(VastbaseException)          # 无效表达式
class ConnectionPoolExhaustedError(VastbaseException)  # 连接池耗尽
class AuthenticationError(VastbaseException)      # 认证失败
class PermissionError(VastbaseException)          # 权限不足

# 带额外属性信息的异常
class VectorDimensionError(VastbaseException)     # .expected, .actual
class IndexNotSupportedError(VastbaseException)   # .index_type, .reason
class CollectionNotExistsError(VastbaseException) # .collection_name
class AmbiguousIndexError(VastbaseException)      # .indexes
class DuplicateDatabaseObjectError(VastbaseException) # .obj_type, .obj_name
class DatabaseOperationError(VastbaseException)   # .operation, .details
class StatementExecutionError(VastbaseException)  # .statement, .details
```

---

## Async API

使用 `asyncpg` 替代 `psycopg2` 的异步 API，接口与同步版一一对应。

### AsyncCollection

```python
from pyvastbase import AsyncCollection

class AsyncCollection:
    def __init__(name, schema=None, using="default", timeout=None)

    # 所有方法与 Collection 对应，使用 async/await:
    async def create(timeout=None)
    async def drop(timeout=None)
    async def exists() -> bool
    async def insert(data, timeout=None, normalize_vectors=False) -> MutationResultWrapper
    async def delete(expr=None, pks=None, timeout=None) -> MutationResultWrapper
    async def upsert(data, timeout=None) -> MutationResultWrapper
    async def search(data, anns_field=None, param=None, limit=10, expr=None, output_fields=None, timeout=None, normalize_vectors=False) -> SearchResults
    async def query(expr=None, output_fields=None, limit=None, offset=None, timeout=None, batch_size=None) -> Union[List[Dict], QueryIterator]
    async def get(ids, output_fields=None, timeout=None) -> List[Dict]
    async def create_index(field_name, index_params=None, timeout=None)
    async def drop_index(field_name, timeout=None)

    # 属性
    name, schema, description, num_entities, is_empty

# 异步连接
from pyvastbase import AsyncConnections, AsyncVastbaseConnection
```

### AsyncConnections

```python
class AsyncConnections:
    @staticmethod async def connect(host, port, database, user, password, alias="default", pool_size=10) -> AsyncVastbaseConnection
    @staticmethod def get_connection(alias="default") -> AsyncVastbaseConnection
    @staticmethod async def remove_connection(alias="default")
    @staticmethod async def close_all()
    @staticmethod def list_connections() -> List[str]
```

---

## MutationResult

变更操作的结果包装器。

### MutationResult

```python
@dataclass
class MutationResult:
    primary_keys: List[Any]      # 受影响的主键
    insert_count: int            # 插入数量（根据 pks 自动计算）
    delete_count: int            # 删除数量
    upsert_count: int            # Upsert 数量
    timestamp: Optional[int]     # 操作时间戳（毫秒）
    acknowledge: bool            # 是否已确认

    # 属性
    @property count -> int       # 总影响数量
    @property acknowledged -> bool

    # 方法
    to_dict() -> dict
    from_ids(ids, operation) -> MutationResult  # 从 ID 创建工厂方法
```

### MutationResultWrapper

同时提供 `List[int]` 向后兼容访问和 `MutationResult` 接口。

```python
@dataclass
class MutationResultWrapper:
    # 列表式访问（向后兼容 List[int]）
    def __iter__() -> Iterator[int]
    def __len__() -> int
    def __getitem__(index) -> Any

    # MutationResult 属性委托
    @property primary_keys -> List[Any]
    @property insert_count -> int
    @property delete_count -> int
    @property upsert_count -> int
    @property timestamp -> Optional[int]

    # 方法
    to_dict() -> dict
```

---

## Iterators

### SearchIterator

分页搜索结果的迭代器。

```python
class SearchIterator:
    def __init__(collection, query_vectors, search_field, search_params, limit, expr, output_fields, timeout)

    # 迭代
    def __iter__() -> SearchIterator
    def __next__() -> List[Dict[str, Any]]

    # 属性
    @property iteration_token -> Optional[str]  # 用于恢复的令牌
    @property total_count -> int               # 目前已获取的结果数
    @property exhausted -> bool                # 是否已迭代完成
```

### QueryIterator

批量查询结果的迭代器。

```python
class QueryIterator:
    def __init__(data, batch_size, output_fields)

    def __iter__() -> QueryIterator
    def __next__() -> List[Dict[str, Any]]
    def __len__() -> int           # 批次数

    @property total_count -> int   # 总结果数
    @property remaining -> int     # 剩余结果数
```

---

## Constants

### VectorConstraints

```python
class VectorConstraints:
    MIN_DIMENSION = 1           # 最小维度
    MAX_DIMENSION = 16384       # 最大维度
    MAX_VECTORS_PER_FIELD = 16384  # 单字段最大向量数
    GRAPH_INDEX_MAX_DIM = 16384   # Graph 索引最大维度
    OTHER_INDEX_MAX_DIM = 2000   # 其他索引最大维度
```

### Vastbase 版本常量

所有版本常量为 4 元组 `(major, minor, build, patch_level)`：

```python
VB_VERSION_3_0_9 = (3, 0, 9, 1)                 # Vastbase 3.0.9 Patch 1
VB_VERSION_SPARSEVECTOR = (3, 0, 9, 1)          # 稀疏向量最低版本
VB_VERSION_NEW_VECTOR_TYPES = (3, 0, 9, 1)      # 新向量类型最低版本
VB_VERSION_BM25_HIGHLIGHT = (3, 0, 9, 1)        # BM25 高亮最低版本
VB_VERSION_AUTO_QUANTIZATION = (3, 0, 9, 1)     # 自动量化最低版本
```

### 默认索引/查询参数

```python
DEFAULT_INDEX_PARAMS: Dict[str, Any]   # 每种索引类型的默认参数值
DEFAULT_QUERY_PARAMS: Dict[str, Any]   # 默认查询执行参数
```
