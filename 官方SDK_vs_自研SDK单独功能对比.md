# 官方 SDK vs 自研 SDK 单独功能对比

日期: 2026-05-26

## 对比对象

- 官方 SDK: `guanfang/pyvastbase-0.1.1-py3-none-any.whl`, 文档为 `guanfang/api-reference_zh.md` 和 `guanfang/README_zh.md`.
- 自研 SDK: 当前仓库 `vastbase_g100`, 主入口为 `VastbaseG100Client`, `MilvusClient`, `AsyncMilvusClient`.
- 当前自研实现节点: `9e5f58c feat: absorb official vastbase sdk capabilities`.

## 总体结论

| 维度 | 官方 SDK | 自研 SDK | 结论 |
| --- | --- | --- | --- |
| 产品定位 | Vastbase 原生 Python SDK, 偏完整数据库 SDK, 有 Collection, ORM, Utility, Async API. | Milvus-style Vastbase SDK, 主打 `MilvusClient` 迁移, SQL 安全映射, Proxy 和应用侧模型能力. | 官方更像原生全量 SDK, 自研更适合 Milvus 生态迁移和 RAG 工程落地. |
| 主入口 | `connect()` + `Collection` + utility 函数 + ORM. | `VastbaseG100Client`, `MilvusClient`, `AsyncMilvusClient`. | 自研入口更贴近现有 MilvusClient 业务代码. |
| 连接模型 | 全局 alias 连接池, `connect/get_connection/remove_connection/close_all`. | client 实例持有连接, 支持已有 connection, `uri`, host/port/database/user/password. | 官方连接池更完整, 自研实例模型更清晰, 更易隔离租户和测试. |
| 返回契约 | `MutationResult`, `MutationResultWrapper`, 搜索对象/结果包装更多. | dict/list 为主, 如 `insert_count`, `ids`, `primary_keys`, `entity`. | 自研返回更轻, 更贴近现有业务 JSON 处理; 官方对象模型更完整. |
| 安全策略 | 文档接口支持 `expr`, 更接近 SQL/Collection 操作习惯. | filter 编译为参数化 SQL, 拒绝 raw SQL 子查询和函数调用. | 自研在表达式安全边界上更严格. |

## 功能对比明细

| 功能域 | 官方 SDK | 自研 SDK 当前能力 | 差异结论 |
| --- | --- | --- | --- |
| 版本要求 | Python >= 3.9, Vastbase >= 3.0.8, 新向量特性需要 3.0.9+. | Python >= 3.9, 新向量类型和原生诊断函数按 `vb_version()` 做 V3.0 Build 9 Patch 1+ 门控. | 两者均覆盖版本门控, 自研已按官方逻辑补齐. |
| 版本检测 | `get_vb_version()`, `check_vb_version()`, 连接级缓存. | `get_vb_version()`, `check_vb_version()`, client 级缓存. | 基本对齐. |
| Schema 对象 | `DataType`, `FieldSchema`, `CollectionSchema`, `create_collection_schema()`, 字段链式 helper 较多. | `DataType`, `FieldSchema`, `CollectionSchema`, `create_schema()`, `prepare_index_params()`. | 官方 schema helper 更完整; 自研保留 Milvus-style 建模方式. |
| 标量类型 | BOOL, INT8/16/32/64, FLOAT, DOUBLE, VARCHAR, JSON, ARRAY 等文档覆盖更全. | INT64, INT32, VARCHAR/STRING, JSON, FLOAT, DOUBLE, BOOL 等常用类型. | 官方标量类型覆盖更宽; 自研覆盖 RAG 常用主路径. |
| `FLOAT_VECTOR` | `floatvector(dim)`. | `floatvector(dim)`. | 已对齐. |
| `FLOAT16_VECTOR` | `halfvector(dim)`, 3.0.9+. | `halfvector(dim)`, 版本门控. | 已对齐. |
| `INT8_VECTOR` | `int8vector(dim)`, 3.0.9+. | `int8vector(dim)`, 版本门控和 int8 值校验. | 已对齐, 自研增加写入校验. |
| `SPARSE_FLOAT_VECTOR` | `sparsevector`, 3.0.9+. | `sparsevector`, 支持 mapping / indices-values / pair list literal, IP/COSINE opclass. | 主能力已吸收; 稀疏高级场景仍需 live check 验证. |
| `BINARY_VECTOR` | 文档列出类型, 但未确认完整 Vastbase SQL 映射. | 显式 `VastbaseFeatureError`. | 自研不宣称支持, 避免误导. |
| `BFLOAT16_VECTOR` | 官方文档未作为明确主能力展示. | 显式 `VastbaseFeatureError`. | 自研不宣称支持. |
| Collection CRUD | `Collection.create/drop/exists/truncate/refresh`, insert/delete/upsert/search/query/get. | `create_collection/drop_collection/has_collection/truncate_collection`, insert/delete/upsert/search/query/get. | 主路径两者都有; 官方对象式, 自研 client 方法式. |
| 写入返回 | `MutationResultWrapper`. | dict: `insert_count`, `upsert_count`, `ids`, `primary_keys`. | 自研保留轻量 dict 契约, 未吸收官方 wrapper. |
| 批量写入 | Collection 写入和 utility 能力, 文档有批量对象. | `bulk_insert()` 和 `copy_insert()` 支持批量与 COPY 协议. | 自研批量写入工程路径更直接. |
| 向量检索 | Collection `search()`, SearchParams, SearchResult, QueryBuilder. | `search()`, range search, group_by, search iterator, output_fields, partition_names. | 两者主能力接近; 官方 builder 更丰富, 自研 Milvus-style 参数更直接. |
| 标量 query/get/delete | 支持. | 支持, 并支持参数化 filter, ids 单值/列表, offset/limit. | 自研安全边界更强. |
| filter 表达式 | 偏官方 Collection/SQL 表达式风格. | Milvus Boolean Expression 子集, 参数化 SQL. | 自研更适合外部用户输入场景. |
| 索引 | IndexParams, IndexBuilder, IndexType, DistanceType, collection index 管理. | `prepare_index_params()`, `create_index()`, `drop_index()`, `list_indexes()`, `describe_index()`, 支持 HNSW/GRAPH/IVF/DISKANN/HYBRIDANN/FULLTEXT 映射. | 两者都覆盖索引; 官方对象模型更丰富, 自研映射更贴近迁移. |
| 新向量 opclass | 支持 half/int8/sparse 等 Vastbase opclass. | 已支持 float/half/int8/sparse opclass, sparse 限 IP/COSINE. | 已吸收. |
| 全文搜索 | FulltextSearchBuilder, BM25 相关工具, `bm25_search_highlight()`. | `create_fulltext_index()`, `text_search()`, `hybrid_text_search()`, `bm25_search_highlight()`, 应用层 highlight. | 自研文本检索更偏 RAG 工作流; 官方 builder 更原生. |
| BM25 高亮 | 原生 `bm25_search_highlight()`. | 已补 `bm25_search_highlight()`, 不替换应用层 highlighter. | 已吸收. |
| hybrid search | 官方有搜索 builder 和组合能力. | `hybrid_search()` 支持多路向量请求, RRF/Weighted 形态; `hybrid_text_search()` 支持 dense + BM25. | 自研 hybrid 更贴近 Milvus/RAG 调用. |
| embedding | 官方文档未主打应用侧模型 provider wrapper. | OpenAI-compatible, OpenAI, TEI embedding, insert/search 自动向量化. | 自研更强. |
| rerank | 官方文档未主打应用侧 rerank provider wrapper. | TEI/vLLM rerank wrapper, search 后重排. | 自研更强. |
| ORM | Django 风格 ORM: Entity, Model, Field, VectorField, validators. | 不提供 ORM. | 官方明显更强; 自研刻意不吸收, 避免主入口分裂. |
| Async | `AsyncCollection`, `AsyncConnections`, asyncpg 路径. | `AsyncMilvusClient` awaitable facade, 底层复用同步 SQL client. | 官方是真异步设计更完整; 自研只解决 async 调用形态迁移. |
| Iterator | `SearchIterator`, `QueryIterator`. | `search_iterator()`, `query_iterator()`. | 两者都有; 自研 search iterator 当前主打单 query vector. |
| 用户管理 | `create_user/drop_user/reset_password/list_users`. | `create_user/drop_user/update_password/reset_password/list_users`. | 已基本对齐. |
| 角色和权限 | `grant/revoke`, 对象类型 TABLE/COLLECTION/DATABASE. | `create_role/drop_role/list_roles/grant_role/revoke_role`, `grant_privilege/revoke_privilege`, `grant/revoke` 别名, 支持 COLLECTION/TABLE/DATABASE/SCHEMA/FUNCTION. | 自研已补齐且对象类型更宽. |
| Database/Alias | 支持 database 管理和 alias. | 支持 database/schema 映射和 alias 元数据表. | 两者都有; 语义均依赖 Vastbase/PostgreSQL. |
| Partition | 官方 Collection/utility 有加载, 进度, segment 信息等函数. | 逻辑 `_partition` 列, create/list/drop/load/release 门面. | 官方控制面更多; 自研偏兼容和查询过滤. |
| Load/Flush/Compact | 官方 utility 覆盖加载等待, 索引等待, segment 查询等. | load/release 为 client-safe no-op 或状态占位; stats/analyze/reindex/compact_collection 映射 SQL 维护. | 官方控制面更细; 自研不伪装 Milvus/数据库内核生命周期. |
| Buffer 诊断 | `vectorbuffer_inspect()`, `bulkbuffer_inspect()`. | 已补同名能力. | 已吸收. |
| 向量工具函数 | `normalize_vector`, `calculate_distance`, `calc_distance` 等. | 未提供完整同名工具; 提供 SQL literal 编码和检索路径. | 官方工具函数更多. |
| gRPC Proxy | 未见同类能力. | `vastbase-g100-proxy` 支持 Milvus gRPC 客户端接入 Vastbase. | 自研更强, 适合 Dify/LangChain/Milvus 客户端迁移. |
| 错误模型 | 多类 VastbaseException 子类, 如 ConnectionError, ParamError, SchemaError, SearchError 等. | `VastbaseError`, `VastbaseValidationError`, `VastbaseFeatureError`. | 官方错误类型更细; 自研错误更少但边界清晰. |
| 测试覆盖 | 官方 wheel 和文档为主, 本次未运行官方测试. | 离线单测覆盖 SQL, filter, fake client, proxy protocol, model helper. | 自研当前验证证据更完整. |

## 能力强弱归纳

| 结论类型 | 功能 |
| --- | --- |
| 官方 SDK 更强 | 全局连接池/alias 管理, Collection 对象模型, ORM, 真异步 asyncpg 路径, schema/index/search builder, MutationResultWrapper, 向量工具函数, 更细异常类型. |
| 自研 SDK 更强 | MilvusClient 迁移入口, gRPC Proxy, 参数化 filter 安全边界, 客户端 embedding/rerank, dense + BM25 hybrid, COPY 批量写入, 轻量 dict 返回, 离线测试覆盖. |
| 已基本对齐 | 版本检测, `FLOAT_VECTOR`, `FLOAT16_VECTOR`, `INT8_VECTOR`, `SPARSE_FLOAT_VECTOR`, BM25 高亮, buffer inspect, 用户/角色/权限, database/alias, collection CRUD, search/query/get/delete/upsert. |
| 自研明确不支持 | 官方 ORM, 官方 MutationResultWrapper 替换, 全局连接别名模型替换, `BINARY_VECTOR`, `BFLOAT16_VECTOR`, 官方完整 asyncpg client, 未验证的官方控制面细节. |

## 选型建议

| 使用场景 | 推荐 |
| --- | --- |
| 新项目希望使用 Vastbase 原生对象模型, ORM, asyncpg 异步链路 | 官方 SDK 更合适. |
| 现有 MilvusClient, Dify, LangChain 或 RAG 业务迁到 Vastbase | 自研 SDK 更合适. |
| 重视外部 filter 输入安全和可测试性 | 自研 SDK 更合适. |
| 需要官方 Collection builder, ORM Entity, 细粒度异常类型 | 官方 SDK 更合适. |
| 需要 embedding, rerank, hybrid RAG, gRPC proxy | 自研 SDK 更合适. |

## 当前验证状态

| 项目 | 结果 |
| --- | --- |
| 自研离线测试 | `python -m compileall -q src tests; python -m unittest discover -s tests -v`, 85/85 通过. |
| 官方 SDK 运行验证 | 本次仅按 `guanfang` 文档和 wheel 能力对比, 未连接实库运行. |
| Vastbase live check | 当前未配置可用 Vastbase G100 实例和 `VASTBASE_*` 环境变量, 未执行. |

