# Milvus 与 Vastbase G100 SDK 功能差异矩阵

日期: 2026-05-25

## 基准

- Milvus 基准: `milvus` skill 知识库, 默认版本线为 Milvus 2.6.x, 稳定基线为 Milvus 2.6.16, PyMilvus 2.6.13+.
- Vastbase 基准: 当前仓库 `src/vastbase_g100/`, 已实现 Milvus 风格 Python SDK 门面, Vastbase/PostgreSQL SQL 后端, G100 向量能力, 客户端侧 embedding/reranking 适配.
- 结论标签: 完全兼容表示 API 与行为基本等价; 部分兼容表示入口或核心能力可用但语义不同; 替代实现表示用 Vastbase SQL/客户端逻辑实现近似能力; 不支持表示当前 SDK 未提供该 Milvus 能力.

## 核心结论

当前 SDK 已覆盖 Milvus Python SDK 的主路径: 连接, Collection 建表, 插入/Upsert, Query/Get/Delete, dense vector search, hybrid_search, iterator, alias, database, partition 门面, index 门面, full-text 替代能力, 以及客户端侧 embedding 和 reranking. 与 Milvus 2.6.x 的主要差异集中在四类:

- Milvus 的 Function 模块是服务端执行, 包括 TextEmbedding, BM25, ModelRanker; 当前 SDK 的 embedding/reranking 是客户端执行, Function 配置主要作为 SDK 元数据.
- Milvus 原生支持 sparse vector, binary vector, analyzer/BM25 sparse pipeline, server-side hybrid rankers 和多 provider function; 当前 SDK 以 Vastbase `floatvector` + SQL 全文检索 + 客户端 rerank 替代.
- Milvus 有独立向量数据库控制面, 包括 load/release, shard, segment, consistency, time travel, resource group, replica, compaction; 当前 SDK 面向 Vastbase SQL, 多数控制面是 no-op, 元数据或 Proxy 级占位.
- Milvus schema/index 类型更丰富, 包括 ARRAY, GEOMETRY, TIMESTAMPTZ, SPARSE_FLOAT_VECTOR, BINARY_VECTOR, FLOAT16/BFLOAT16; 当前 SDK 主线是标量, JSON, VARCHAR, BOOL, 数值和 FLOAT_VECTOR.

## SDK 功能对比总表

| 功能域 | 对比 |
| --- | --- |
| 推荐客户端 | Milvus: `MilvusClient`, 旧 ORM `connections.connect`, `Collection`, `utility` 已不推荐.<br>SDK: 提供 `MilvusClient` 兼容门面, 不实现旧 ORM.<br>结论: 部分兼容. |
| 连接协议 | Milvus: gRPC/HTTP, Lite 本地文件, Standalone, Distributed.<br>SDK: psycopg2 直连 Vastbase/PostgreSQL, 可选 Proxy 层.<br>结论: 替代实现. |
| Milvus Lite | Milvus: `MilvusClient("./milvus_demo.db")`, 仅 Strong consistency, 不支持 `num_shards`.<br>SDK: 无 Lite 等价物, 需要 Vastbase 实例或测试 fake connection.<br>结论: 不支持. |
| Standalone 版本基线 | Milvus: 推荐 `milvusdb/milvus:v2.6.16`.<br>SDK: 不依赖 Milvus 服务端版本.<br>结论: 不适用. |
| 异步客户端 | Milvus: `AsyncMilvusClient`.<br>SDK: 提供 `AsyncMilvusClient` awaitable 外观, 复用同步 SQL client 执行路径.<br>结论: 部分兼容. |
| Collection 快速创建 | Milvus: 支持 `dimension`, `metric_type`, `index_params`, `auto_id`, `enable_dynamic_field`.<br>SDK: 支持 `create_collection()` 快速建表, primary/vector/metric/auto_id/dynamic 元数据.<br>结论: 部分兼容. |
| Collection schema 创建 | Milvus: `create_schema()`, `add_field()`, `prepare_index_params()`.<br>SDK: 支持 `CollectionSchema`, `FieldSchema`, `IndexParams`.<br>结论: 部分兼容. |
| create_collection 自动加载 | Milvus: 创建时传 `index_params` 后自动 load.<br>SDK: 创建索引 SQL 后可直接查, `load_collection()` 为兼容 no-op.<br>结论: 替代实现. |
| primary key | Milvus: `INT64` 或 `VARCHAR`, 支持 auto_id.<br>SDK: 支持 int/varchar 主键, 支持 auto_id 门面.<br>结论: 部分兼容. |
| 动态字段 | Milvus: 非 schema 字段写入 `$meta` JSON.<br>SDK: 非 schema 字段写入动态 JSON 字段, 可通过 JSON 路径过滤.<br>结论: 部分兼容. |
| nullable/default | Milvus: 标量字段支持 nullable 与 default.<br>SDK: 字段对象保留部分信息, 建表主路径未完整生成 Milvus 等价 nullable/default SQL.<br>结论: 部分兼容. |
| 标量类型 | Milvus: BOOL, INT8/16/32/64, FLOAT, DOUBLE, VARCHAR, ARRAY, JSON, GEOMETRY, TIMESTAMPTZ 等.<br>SDK: BOOL, INT64, FLOAT/DOUBLE, VARCHAR, JSON 等常用类型; ARRAY/GEOMETRY/TIMESTAMPTZ 无 Milvus 风格封装.<br>结论: 部分兼容. |
| dense vector | Milvus: `FLOAT_VECTOR`, `FLOAT16_VECTOR`, `BFLOAT16_VECTOR`, `INT8_VECTOR`.<br>SDK: `FLOAT_VECTOR` 映射 `floatvector(dim)`, `FLOAT16_VECTOR` 映射 `halfvector(dim)`, `INT8_VECTOR` 映射 `int8vector(dim)`, 其中新类型需要 Vastbase V3.0 Build 9 Patch 1+.<br>结论: 部分兼容. |
| sparse vector | Milvus: `SPARSE_FLOAT_VECTOR`.<br>SDK: `SPARSE_FLOAT_VECTOR` 映射 Vastbase `sparsevector`, 支持写入 literal 和 IP/COSINE opclass, 需要 Vastbase V3.0 Build 9 Patch 1+.<br>结论: 部分兼容. |
| binary vector | Milvus: `BINARY_VECTOR`.<br>SDK: 无 binary vector 字段.<br>结论: 不支持. |
| 多向量字段 | Milvus: 默认最多 4 个向量字段, 配置可提升到 10.<br>SDK: 可通过 schema/额外列尝试多 `floatvector` 字段, 但无 Milvus 限额与多向量管理语义.<br>结论: 部分兼容. |
| Insert | Milvus: list[dict], columns, dynamic fields.<br>SDK: 支持 list[dict], 动态 JSON, 自动 embedding 写入.<br>结论: 部分兼容. |
| Upsert | Milvus: 原生 upsert.<br>SDK: 支持 `upsert()`.<br>结论: 部分兼容. |
| Bulk import | Milvus: bulk import 任务.<br>SDK: `bulk_insert()`/`copy_insert()` 走 SQL COPY/批量写入.<br>结论: 替代实现. |
| Query | Milvus: 标量过滤, output_fields, limit, offset.<br>SDK: 支持 `query()` 和参数化 filter 编译.<br>结论: 部分兼容. |
| Get | Milvus: 按主键获取.<br>SDK: 支持 `get()`.<br>结论: 部分兼容. |
| Delete | Milvus: filter 或 ids 删除.<br>SDK: 支持 `delete()`.<br>结论: 部分兼容. |
| Filter 表达式 | Milvus: 表达式, JSON/ARRAY 操作, `TEXT_MATCH`, `PHRASE_MATCH`, random sample 等.<br>SDK: 支持常用比较, IN, LIKE, `TEXT_MATCH`, `PHRASE_MATCH`, JSON 动态路径等参数化 SQL; 不覆盖 ARRAY/GEOMETRY/random sample.<br>结论: 部分兼容. |
| Dense search | Milvus: ANN search, metric, params, output_fields.<br>SDK: 支持 `search()` 映射 Vastbase 向量距离 SQL.<br>结论: 部分兼容. |
| Range search | Milvus: 半径和范围过滤.<br>SDK: 支持 `radius`, `range_filter` 映射距离条件.<br>结论: 部分兼容. |
| Search iterator | Milvus: 分批遍历搜索结果.<br>SDK: 支持 `search_iterator()`, 当前主打单 query vector.<br>结论: 部分兼容. |
| Query iterator | Milvus: 分批遍历 query 结果.<br>SDK: 支持 `query_iterator()`.<br>结论: 部分兼容. |
| Grouping search | Milvus: `group_by_field`.<br>SDK: 支持基础 `group_by_field` 去重.<br>结论: 部分兼容. |
| Hybrid search | Milvus: `hybrid_search()` + `AnnSearchRequest` + ranker.<br>SDK: 支持多路请求融合, dense + fulltext 替代路径, RRF/Weighted ranker.<br>结论: 部分兼容. |
| Hybrid timezone | Milvus: TIMESTAMPTZ 场景可指定 timezone.<br>SDK: 无 TIMESTAMPTZ/timezone 搜索语义.<br>结论: 不支持. |
| RRF ranker | Milvus: `RRFRanker`/Function ranker.<br>SDK: 支持 `RRFRanker`.<br>结论: 部分兼容. |
| Weighted ranker | Milvus: `WeightedRanker`.<br>SDK: 支持 `WeightedRanker`.<br>结论: 部分兼容. |
| Decay/Boost ranker | Milvus: ranker family 可用于更复杂排序.<br>SDK: 未实现 Milvus 等价 decay/boost ranker.<br>结论: 不支持. |
| Full-text search | Milvus: Analyzer + BM25 Function + sparse vector, 支持 `TEXT_MATCH`/`PHRASE_MATCH`.<br>SDK: `create_fulltext_index()` + `text_search()` 走 Vastbase SQL 全文检索.<br>结论: 替代实现. |
| BM25 Function | Milvus: `FunctionType.BM25`, VARCHAR 输入自动写入 sparse vector.<br>SDK: 当前 `FunctionType.BM25` 仅作为配置对象, 无服务端 sparse BM25 pipeline.<br>结论: 不支持. |
| Analyzer | Milvus: 支持内置和自定义 analyzer.<br>SDK: 无 Milvus analyzer API, 依赖 Vastbase SQL FTS 配置.<br>结论: 替代实现. |
| Highlighter | Milvus: text highlighter.<br>SDK: `search(..., highlighter=...)` 和 `text_search(..., highlight_fields=...)` 提供应用层高亮, 非 Milvus 服务端 highlighter.<br>结论: 替代实现. |
| TextEmbedding Function | Milvus: `FunctionType.TEXTEMBEDDING`, 服务端调用 OpenAI, Azure OpenAI, DashScope, Bedrock, Vertex AI, Voyage AI, Cohere, SiliconFlow, Hugging Face TEI 等.<br>SDK: 支持客户端侧 `FunctionType.TEXTEMBEDDING` 元数据, `OpenAICompatibleEmbeddingFunction`, `OpenAIEmbeddingFunction`, `TEIEmbeddingFunction`.<br>结论: 部分兼容. |
| Embedding helper | Milvus: `DefaultEmbeddingFunction`, `BGEM3EmbeddingFunction`, `OpenAIEmbeddingFunction`, `GeminiEmbeddingFunction` 等 pymilvus model helper.<br>SDK: 提供 OpenAI-compatible 与 TEI helper, 不内置 BGEM3/Gemini/default local model helper.<br>结论: 部分兼容. |
| Raw text search embedding | Milvus: 可对 query 文本自动执行 embedding function.<br>SDK: `search(data=["text"])` 或 `query_texts` 可通过客户端 embedding function 转向量.<br>结论: 部分兼容. |
| Embedding 写入 | Milvus: Function 服务端根据 input/output 字段生成向量.<br>SDK: `insert()`/`upsert()`/`copy_insert()` 可在客户端侧根据文本字段补向量.<br>结论: 部分兼容. |
| Model reranker | Milvus: `FunctionType.RERANK`, 服务端 model ranker, 可用于标准 search 或 hybrid_search.<br>SDK: 支持客户端侧 `HTTPRerankFunction`, `TEIRerankFunction`, `VLLMRerankFunction`, `search(..., rerank_function=...)`.<br>结论: 部分兼容. |
| Rerank providers | Milvus: vLLM, TEI, Cohere, Voyage AI, SiliconFlow 等.<br>SDK: vLLM/TEI HTTP 兼容封装; Cohere/Voyage/SiliconFlow 暂无内置类.<br>结论: 部分兼容. |
| Rerank 限制 | Milvus: group search 不可用; rerank 字段必须是 VARCHAR; 一个 model ranker 仅支持一个 VARCHAR rerank 字段.<br>SDK: 按命中文档字段客户端重排, 不复刻 Milvus 服务端限制; 需要指定或推断文本字段.<br>结论: 替代实现. |
| Function 注册 | Milvus: 服务端 Function 绑定 collection schema.<br>SDK: `create_function()`, `list_functions()`, `drop_function()` 为内存 registry, collection schema 可保存 functions.<br>结论: 部分兼容. |
| 向量索引 | Milvus: AUTOINDEX, HNSW, IVF_FLAT, IVF_SQ8, DISKANN, SCANN, GPU 等.<br>SDK: `create_index()` 映射 Vastbase 可用索引 SQL; 不覆盖所有 Milvus index type.<br>结论: 部分兼容. |
| 默认文本索引建议 | Milvus: 文本向量常用 `AUTOINDEX` + `COSINE`.<br>SDK: 支持 metric/index 参数, 实际能力取决于 Vastbase G100.<br>结论: 部分兼容. |
| 标量索引 | Milvus: scalar index.<br>SDK: 支持常用 SQL index, JSONB GIN 等.<br>结论: 部分兼容. |
| Index metadata | Milvus: `describe_index()`, `list_indexes()`, `drop_index()`.<br>SDK: 支持索引元数据查询/删除.<br>结论: 部分兼容. |
| Load/Release | Milvus: collection/partition load state, replica, resource group.<br>SDK: `load_collection()`/`release_collection()`/partition load 为兼容 no-op 或状态占位.<br>结论: 替代实现. |
| Flush | Milvus: flush segment.<br>SDK: 提交 SQL 事务.<br>结论: 替代实现. |
| Compact | Milvus: compaction.<br>SDK: 暂无等价 API.<br>结论: 不支持. |
| Collection stats | Milvus: 行数, segment/index/load 信息.<br>SDK: 支持基础统计, 不含 Milvus segment/load 细节.<br>结论: 部分兼容. |
| Collection properties | Milvus: shard, mmap, TTL, consistency, dynamic field 等.<br>SDK: 部分属性记录为元数据或忽略, 无 Milvus 原生 shard/mmap/TTL/consistency 行为.<br>结论: 部分兼容. |
| Partition | Milvus: 物理/逻辑分区.<br>SDK: 提供 partition 门面和元数据; 真实隔离语义有限.<br>结论: 部分兼容. |
| Partition key | Milvus: partition key 自动路由.<br>SDK: 提供 schema 字段标记, 不实现 Milvus 自动分区路由.<br>结论: 部分兼容. |
| Alias | Milvus: collection alias.<br>SDK: 支持 alias registry.<br>结论: 部分兼容. |
| Database | Milvus: database 管理.<br>SDK: 支持 `using_database()`/`list_databases()` 等门面, 映射 SQL database/schema 能力有限.<br>结论: 部分兼容. |
| RBAC/Auth | Milvus: user/role/privilege/privilege group.<br>SDK: 提供 user/role/privilege SQL 映射, 支持 `create_user`, `list_users`, `create_role`, `grant_privilege` 等主入口; privilege group 不等价.<br>结论: 部分兼容. |
| Consistency | Milvus: Strong, Bounded, Session, Eventually.<br>SDK: Vastbase 事务一致性, 无 Milvus consistency level 语义.<br>结论: 不支持. |
| Time travel/timestamp | Milvus: travel timestamp, guarantee timestamp 等.<br>SDK: 无 Milvus 时间戳读语义.<br>结论: 不支持. |
| Resource group | Milvus: resource group, transfer replica/node.<br>SDK: Proxy 层有部分占位; SDK 直连无实际 Milvus 调度.<br>结论: 部分兼容. |
| Backup/Control plane 工具 | Milvus: 生态工具.<br>SDK: 不提供 Milvus 生态工具封装.<br>结论: 不支持. |

## Embedding 与 Reranking 专项对比

| 项目 | 对比 |
| --- | --- |
| 执行位置 | Milvus: 服务端 Function 模块执行.<br>SDK: Python 客户端执行. |
| Collection schema 绑定 | Milvus: Function 作为 schema 的一部分, 输入/输出字段由服务端维护.<br>SDK: `CollectionSchema.functions` 可保存配置, 主要用于 SDK 侧识别和文档化. |
| 写入自动向量化 | Milvus: 插入文本后服务端生成 vector 字段.<br>SDK: `insert()`/`upsert()`/`copy_insert()` 在客户端调用 embedding provider 后写入 vector 字段. |
| 查询自动向量化 | Milvus: `search(data=["raw text"], anns_field=...)` 可触发服务端 embedding.<br>SDK: `search(data=["raw text"], embedding_function=...)` 或 client 默认 embedding function 转向量. |
| Provider 覆盖 | Milvus: OpenAI, Azure OpenAI, DashScope, Bedrock, Vertex AI, Voyage AI, Cohere, SiliconFlow, Hugging Face TEI 等.<br>SDK: OpenAI-compatible, OpenAI, Hugging Face TEI. |
| BM25 | Milvus: Analyzer + BM25 Function + sparse vector.<br>SDK: SQL FTS 替代, 无 sparse vector BM25 Function pipeline. |
| Rerank | Milvus: ModelRanker 服务端重排, vLLM/TEI/Cohere/Voyage/SiliconFlow 等.<br>SDK: HTTP 客户端重排, 当前内置 TEI/vLLM 兼容封装. |
| 排序结果字段 | Milvus: 返回距离/score 语义由 search/ranker 决定.<br>SDK: 保留 `distance`, 额外写入 `score` 与 `rerank_score`. |

## 已支持功能的接口语法一致性

| 功能 | 语法状态 | 结论 |
| --- | --- | --- |
| Client 初始化 | 同名初始化参数可用; `timeout` 映射到会话 `statement_timeout`. | 语法一致 |
| 创建集合 | `create_collection()` 主参数可用; 额外支持 `overwrite`, `extra_fields`, `enable_partitions`. | 主语法一致 |
| Schema builder | `create_schema()` 与 `add_field()` 可用; `add_field()` 兼容 `name/dtype` 别名. | 主语法一致 |
| IndexParams | `prepare_index_params()` 与 `add_index()` 可用; `AUTOINDEX` 映射 `graph_index`. | 语法一致 |
| 创建索引 | `create_index()` 支持 `index_params`; 同时兼容旧式直传参数. | 语法一致 |
| Insert | `insert()` 同名参数可用; 返回 `insert_count`, `ids`, `primary_keys`. | 语法一致 |
| Upsert | `upsert()` 同名参数可用; 额外支持 `partial_update` 和客户端 embedding. | 语法一致 |
| Search | `search()` 主参数可用; 支持常用 positional 顺序. | 主语法一致, 高级参数不等价 |
| Query | `query()` 主参数可用; 支持 `ids`, `partition_names`, `limit/offset`. | 语法一致 |
| Get | `get()` 主参数可用; 支持单值或列表 `ids`. | 语法一致 |
| Delete | `delete()` 主参数可用; 支持 `partition_name/partition_names`. | 语法一致 |
| Hybrid search | `hybrid_search()` 主参数可用; 支持 `AnnSearchRequest` 与常用 ranker. | 主语法一致 |
| AnnSearchRequest | 同名字段可用; 默认值更宽松. | 语法一致 |
| RRFRanker | `RRFRanker(k=60)` 可用. | 语法一致 |
| WeightedRanker | `norm_score` 形参可用; 融合在 SDK 侧执行. | 语法一致, 排序语义为替代实现 |
| Alias | alias 创建, 修改, 删除, 描述和列表入口可用. | 语法一致 |
| Database | database 创建, 删除, 切换和描述入口可用. | 语法一致 |
| Partition | partition 创建, 列表, 存在性, 删除和统计入口可用. | 语法一致, 语义替代 |
| Load state | load/release/state/progress 入口可用; 返回兼容状态. | 语法一致, 语义替代 |
| Function 配置 | `Function(...)` 构造可用; 执行在 SDK 侧. | 语法一致, 生命周期不等价 |
| Embedding helper | OpenAI-compatible, OpenAI 与 TEI helper 可用. | 功能可用, 模块路径不一致 |
| Reranker helper | TEI 与 vLLM reranker helper 可用. | 功能可用, 模块路径不一致 |

## 仍需明确的接口边界

- `TEXT_MATCH` 使用 Vastbase fulltext `@~@` 替代, `PHRASE_MATCH` 使用参数化 `ILIKE` 短语包含替代; 可迁移常见语法, 不等价 Milvus analyzer 全量语义.
- `highlighter` 是应用层字符串高亮, 支持 PyMilvus `LexicalHighlighter` 的常见字段, 不等价 Milvus 服务端 fragment/highlighter pipeline.
- sparse vector, binary vector, Milvus timestamp/consistency 参数不属于已支持功能, 不承诺语法等价.
- `AsyncMilvusClient` 已提供 awaitable 外观, 但底层仍是同步 SQL client, 不能认为等价独立 async 驱动.
- `timeout` 已映射为会话级 `statement_timeout`; 与 PyMilvus 单次 RPC timeout 不是完全相同的生命周期.
- `FunctionType.TEXTEMBEDDING/RERANK` 构造语法兼容, 执行位置为 Python 客户端, 不是 Milvus 服务端 pipeline.

## 当前 SDK 已覆盖能力清单

- `MilvusClient`: 连接, context manager, collection/schema/index/database/alias/partition/user/role/privilege 兼容入口.
- `AsyncMilvusClient`: awaitable facade, 复用同步 `MilvusClient`.
- 写入路径: `insert()`, `upsert()`, `bulk_insert()`, `copy_insert()`, 动态 JSON 字段, 客户端自动 embedding.
- 查询路径: `query()`, `get()`, `delete()`, 参数化 filter, JSON 动态字段过滤.
- 搜索路径: dense `search()`, range search, grouping search, `search_iterator()`, `query_iterator()`, raw text embedding search.
- 混合检索: `hybrid_search()`, `AnnSearchRequest`, `RRFRanker`, `WeightedRanker`, dense + SQL full-text 替代融合.
- 文本能力: `create_fulltext_index()`, `text_search()`, `drop_fulltext_index()`, `highlight_text()`.
- 模型能力: `Function`, `FunctionType`, `BaseEmbeddingFunction`, `OpenAICompatibleEmbeddingFunction`, `OpenAIEmbeddingFunction`, `TEIEmbeddingFunction`, `BaseRerankFunction`, `HTTPRerankFunction`, `TEIRerankFunction`, `VLLMRerankFunction`.

## 不等价边界

- 当前 SDK 不是 Milvus 服务端, 不提供 segment/load/release/consistency/time travel/resource group 等 Milvus 原生运行时语义.
- 当前 Function/Rerank 设计优先提供 PyMilvus 风格开发体验, 不承诺与 Milvus 服务端 Function 生命周期, schema 持久化和 provider 参数完全一致.
- 当前 full-text/BM25 是 Vastbase SQL 路径替代; `SPARSE_FLOAT_VECTOR` 已映射 Vastbase 原生 `sparsevector`, 但不等价 Milvus analyzer/BM25 Function pipeline.
- 当前多向量能力依赖 schema/SQL 字段定义, 未实现 Milvus 对多向量字段数量, sparse/dense 混合索引和 per-field load/index 状态的完整管理.

## 验证状态

- 离线单元测试: `python -m unittest discover -s tests -v`, 85 tests OK.
- 语法检查: `compileall` 覆盖 `src/vastbase_g100`, 18 files OK.
- live check: 仍需可用 Vastbase G100 实例和 `VASTBASE_*` 环境变量后执行 `examples/smoke_test.py` 或 `examples/p0_live_check.py`.

## 参考来源

- Milvus 官方文档：https://milvus.io/docs
- PyMilvus API Reference：https://milvus.io/api-reference/pymilvus
- Vastbase G100 官方文档：https://docs.vastdata.com.cn/
