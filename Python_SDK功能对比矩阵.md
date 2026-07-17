# Python SDK 功能对比矩阵

日期：2026-05-22  
作者：lee

> **关系说明**：下表把公开的官方 `pyvastbase2`、PyMilvus 与本仓库 `vastbase-g100-sdk` 做功能对照。  
> 本仓库由 lee 自研实现；对 `pyvastbase2` 仅为公开资料上的能力对比与局部 API 形态借鉴，**不是 fork、也不是整包拷贝官方源码**。

## 对比基准

- 官方公开 SDK（对照对象）：`pyvastbase2`，Gitee 固定提交 `a35278fdfe0b962f0b3c4616ec8fd3ba136ee93c`，源码临时克隆后核对 `README.md`、`pyvastbase2/vectorstores.py`、`pyvastbase2/types.py`。
- Milvus SDK：以 Milvus Python SDK `MilvusClient` / `AsyncMilvusClient` 当前官方文档为基准，补充全文检索、稀疏向量、hybrid search 等文档能力。
- 本仓库（lee 自研）：`vastbase-g100-sdk`，入口为 `vastbase_g100.VastbaseG100Client`。

## 总表

| 功能维度 | 这个 Git | Milvus SDK | 我们这个 SDK |
| --- | --- | --- | --- |
| SDK 定位 | `VBVector` 高层向量库，偏 LangChain VectorStore 风格但已移除 LangChain 依赖。 | 原生 Milvus/Zilliz 客户端，核心入口是 `MilvusClient`，也有 ORM、异步客户端和 Rerankers。 | `VastbaseG100Client`，偏 Milvus-style SQL client，直接映射 Vastbase G100 SQL/向量能力。 |
| 连接方式 | SQLAlchemy `Engine` / `AsyncEngine` 或 `postgresql+psycopg://...` URL。 | `uri`、`token`、`user/password`、`db_name`，连接 Milvus/Zilliz 服务。 | `psycopg2` 连接，支持 `uri`、host/port/database/user/password、已有 connection；不支持 SQLAlchemy URL 方言。 |
| 包装对象 | 有 `Document`、`Embeddings`、`DistanceStrategy`、`VBVector`。 | 有 `DataType`、`CollectionSchema`、`FieldSchema`、`AnnSearchRequest`、Ranker、Function 等 Milvus 原生对象；不提供 LangChain 风格 `Document`。 | 有 `DataType`、`FieldSchema`、`CollectionSchema`、`IndexParams`、错误类型；不提供 `Document` / `Embeddings` / `VBVector`。 |
| 自动 embedding | `add_texts()` 调 `embed_documents()`；`similarity_search()` 调 `embed_query()`。 | 通常由应用侧传向量；全文 BM25 可通过 Function 自动从文本生成稀疏向量。 | 不内置 embedding；用户直接传 `vector` 或 `data=[[...]]`。 |
| 同步 API | 支持主要同步方法。 | 支持。 | 支持。 |
| 异步 API | 类型里有 `aembed_*`，README 宣称 `aadd_texts`、`asimilarity_search` 等；当前源码主要只看到 `IndexManager.alist_indexes`，`VBVector` 异步方法未完整落地。 | 有 `AsyncMilvusClient`，官方提示还处早期阶段。 | 支持 `AsyncMilvusClient` awaitable 外观, 底层复用同步 SQL client。 |
| 建表/建集合 quick setup | `VBVector.__init__()` 创建固定表结构：`id`、`document`、`embedding`、`meta_data`，可加 sparse/custom fields。 | `create_collection(collection_name, dimension, primary_field_name, id_type, vector_field_name, metric_type, auto_id, ...)`。 | `create_collection(collection_name, dimension, primary_field_name, id_type, vector_field_name, metric_type, auto_id, ...)` 已支持。 |
| 自定义 schema | 支持 `custom_fields` 追加 SQL 字段；主表结构整体固定。 | 支持 `create_schema()` + `schema.add_field()`，字段类型丰富。 | 支持 `create_schema()`、`FieldSchema`、`extra_fields` / `schema`，覆盖基础标量和 `FLOAT_VECTOR`。 |
| 动态字段 | 使用固定 `meta_data JSONB` 存元数据。 | 支持 dynamic field。 | 支持 `enable_dynamic_field=True`，默认 `"$meta" JSONB` 折叠未声明字段，支持 `$meta.a.b` 深层路径。 |
| 主键 | 固定 `id VARCHAR PRIMARY KEY`，写入时可自动 UUID。 | 支持 `INT64` / `VARCHAR` 主键和 `auto_id`。 | 支持 `BIGINT/INT64`、`TEXT/VARCHAR`，`BIGINT` 可 `auto_id`。 |
| 稠密向量类型 | `floatvector(dim)`。 | 支持多种 dense vector，例如 `FLOAT_VECTOR`、`FLOAT16_VECTOR`、`BFLOAT16_VECTOR`、`INT8_VECTOR`。 | 支持 Vastbase `floatvector(dim)`, `halfvector(dim)`, `int8vector(dim)`；`BFLOAT16_VECTOR` 和 `BINARY_VECTOR` 仍明确不支持。 |
| 稀疏向量类型 | 支持 `sparsevector` 字段、写入、检索、索引。 | 支持 `SPARSE_FLOAT_VECTOR`、稀疏索引和稀疏向量检索。 | 支持 `SPARSE_FLOAT_VECTOR` 映射 Vastbase `sparsevector`, 支持写入 literal 和 IP/COSINE opclass。 |
| 二进制向量 | 未见支持。 | 支持 `BINARY_VECTOR` 及 Hamming/Jaccard 等相关能力。 | 明确不支持 `BINARY_VECTOR`，会抛 `VastbaseFeatureError`。 |
| 距离/metric | `DistanceStrategy.COSINE`、`EUCLIDEAN`、`MAX_INNER_PRODUCT`，映射 `<=>`、`<->`、`<#>`。 | 常用 `L2`、`IP`、`COSINE`；二进制/全文有对应 metric。 | 支持 `COSINE`、`L2/EUCLIDEAN`、`IP/INNER_PRODUCT`，映射 Vastbase 操作符和 opclass。 |
| 插入向量数据 | `add_embeddings()` / `add_texts()`，使用 upsert 语义。 | `insert(collection_name, data, partition_name=...)`。 | `insert(collection_name, data, partition_name=...)`，返回 `insert_count` 和 `ids`。 |
| Upsert | `add_embeddings()` 内部 `ON CONFLICT DO UPDATE`。 | `upsert()`。 | `upsert()` 已支持。 |
| 批量插入 | `add_texts()` / `add_embeddings()` 循环写入；无独立 batch-size API。 | 有 insert/upsert；批量导入还有 DataImport 能力。 | `bulk_insert(collection_name, data, batch_size=...)` 和 `copy_insert()` 已支持；`copy_insert()` 是 COPY 协议, 不是 Milvus DataImport 任务。 |
| 文本添加 API | `add_texts(texts, metadatas, ids, sparse_vectors)`。 | 无同名 VectorStore API；通常 `insert()` 原始字段。 | 无同名 API；可用 `insert()` 写 `text` 字段和向量。 |
| 按向量搜索 | README 宣称 `similarity_search_by_vector`；当前源码片段未见实现。 | `search(data=[[...]], anns_field=...)`。 | `search(data=[[...]], anns_field/vector_field_name=...)` 已支持。 |
| 按文本搜索向量 | `similarity_search(query)` 自动 embedding 后向量检索。 | 不内置通用 embedding；全文 BM25 可直接传文本到 sparse field。 | 不支持自动 embedding；需应用侧先生成向量。 |
| 搜索返回分数 | `similarity_search_with_score()` 返回 `(Document, score)`。 | `search()` 返回 hits，含 id/distance/score/entity。 | `search()` 返回 Milvus 风格嵌套 list，含 `id`、`distance`、`entity`。 |
| 输出字段 | 返回 `Document.page_content` 和 `metadata`。 | `output_fields`。 | `output_fields` 已支持，动态字段也可输出。 |
| 标量过滤语法 | dict filter，如 `{"source": "test"}`，源码用字符串拼 SQL。 | Boolean expression 字符串，也支持模板参数。 | Milvus Boolean Expression 子集：比较、and/or/not、in、like、null；参数化 SQL；不直接支持 dict filter。 |
| Query | 未见独立 `query()`，主要通过搜索和 `get_by_ids()`。 | `query()`、`query_iterator()`。 | `query(filter, output_fields, limit, offset, partition_names)` 已支持；无 iterator。 |
| Get by ids | `get_by_ids(ids)` 返回 `Document`。 | `get(ids=...)`。 | `get(ids=...)` 已支持，并按输入 ids 顺序返回。 |
| Delete | `delete(ids=...)`、`delete(filter=dict)`。 | `delete(ids/filter=...)`。 | `delete(ids/filter=...)` 已支持；filter 为表达式字符串。 |
| 删除集合 | `delete_collection()`。 | `drop_collection()`。 | `drop_collection()` 已支持。 |
| Collection 列表/描述/统计 | 未见通用 list/describe/stats。 | `list_collections()`、`describe_collection()`、`get_collection_stats()`、`has_collection()` 等。 | 已支持 `list_collections()`、`describe_collection()`、`get_collection_stats()`、`has_collection()`。 |
| Rename/truncate/add/drop field | 未见。 | 支持 `rename_collection()`、`truncate_collection()`、`alter/add/drop collection field` 等。 | 支持 `rename_collection()`、`truncate_collection()`、`add_collection_field()`、`drop_collection_field()`；drop 会保护核心字段。 |
| Collection properties | 未见。 | 支持 `alter_collection_properties()`、`drop_collection_properties()`。 | 支持 `alter_collection_properties()`、`drop_collection_properties()`，用 SDK 元数据表保存。 |
| 表和索引统计维护 | 未见。 | `flush/compact` 是 Milvus segment 语义。 | 支持 `table_stats()`、`index_stats()`、`analyze_table()`、`reindex_collection()`；不伪装 Milvus segment flush/compact。 |
| Partition | 未见 Milvus 式 partition。 | 支持 create/list/drop/load/release partition，真实分区/segment 管理。 | 支持 `create_partition()`、`list_partitions()`、`drop_partition()`，用 `_partition` 逻辑列模拟；无物理分区语义。 |
| Load/release | 不适用。 | `load_collection()` / `release_collection()` / progress/state，影响服务端加载状态。 | `load_collection()` / `release_collection()` 为 no-op；`get_load_state()` 固定 Loaded，`get_loading_progress()` 固定 100。 |
| Alias | 未见。 | 支持 `create_alias()`、`alter_alias()`、`describe_alias()`、`drop_alias()`、`list_aliases()`。 | 已支持 alias，用 `__vastbase_g100_aliases` 元数据表，`list_aliases(collection_name=...)` 可过滤。 |
| Database | 未见。 | 支持 create/list/describe/use/drop database。 | 支持 create/list/describe/use/drop database，但映射为 PostgreSQL/Vastbase schema，不是独立 Milvus database 模型。 |
| Role/RBAC | 未见。 | 支持用户、角色、授权等管理能力。 | 支持 `create_user/drop_user/list_users/update_password`, `create_role/list_roles/grant_role/revoke_role`, `grant_privilege/revoke_privilege`, 直接映射 SQL user/role/privilege。 |
| ResourceGroup | 不适用。 | Milvus SDK 有 ResourceGroup API。 | 不支持。 |
| Snapshot/backup | 不适用。 | Milvus SDK 文档列出 Snapshot；生态还有 backup 工具。 | 不支持。 |
| 向量索引 | `IndexManager.create_vector_index(index_type, distance_strategy, **kwargs)`。 | `prepare_index_params().add_index()` + `create_index()`；支持多种内存/磁盘/GPU/标量索引。 | `prepare_index_params()`、`create_index()` 已支持；映射 `HNSW`、`GRAPH_INDEX`、`IVF_FLAT/IVFFLAT`，源码也预留 `IVF_PQ`、`DISKANN`、`HYBRIDANN` 参数校验。 |
| 标量/元数据索引 | `IndexManager.create_meta_data_index()` 在 `meta_data` 上建 GIN。 | 可对标量字段建索引，例如 `STL_SORT` / AUTOINDEX 等。 | `create_scalar_index()` 支持 btree/hash/gin/gist/brin；没有同名 `create_meta_data_index()` helper。 |
| Index manager 对象 | 有 `store.index_manager`。 | 没有这个对象模型；通过 client 方法管理。 | 没有 `index_manager` 属性；通过 client 方法管理。 |
| 列出/删除/描述索引 | `list_indexes()`、`drop_vector_index()`；无完整 describe。 | `list_indexes()`、`describe_index()`、`drop_index()`。 | 已支持 `list_indexes()`、`describe_index()`、`drop_index()`。 |
| 全文检索开关 | `enable_fulltext=True`，字段、词典、算法、BM25 参数可配置。 | 支持全文检索；通过 `VARCHAR enable_analyzer`、`SPARSE_FLOAT_VECTOR` 和 BM25 Function 实现。 | 不支持全文检索专用 API。 |
| 全文索引 | `FulltextManager.create_fulltext_index()`，`USING fulltext(...)`。 | 通过 sparse field + BM25 Function + index params 建立全文搜索链路。 | 不支持 `create_fulltext_index()`。 |
| 全文检索查询 | `fulltext_search(query, field, k, filter, with_score)`，使用 `@~@` 和 `bm25_score()`。 | `search(data=["raw text"], anns_field="sparse")`，Milvus 自动转 sparse 并 BM25 排名。 | 不支持 raw text 全文搜索。 |
| 词典管理 | `create_text_search_dictionary()`；README 宣称 `drop_text_search_dictionary()`，当前源码只看到 create。 | 支持 analyzer / BM25 Function；不是 PostgreSQL text search dictionary 模型。 | 不支持词典管理。 |
| Sparse manager 对象 | 有 `store.sparse_manager`。 | 没有这个对象模型；通过 schema/index/search API 管理 sparse vector。 | 没有；稀疏向量显式不支持。 |
| 稀疏索引 | `create_sparse_index()` / `SparseManager.create_sparse_index()`；`drop_sparse_index()` 在 manager 上。 | 支持稀疏向量索引，例如 `SPARSE_INVERTED_INDEX`。 | 不支持。 |
| 稀疏检索 | `sparse_search(sparse_vector, k, filter, with_score)`。 | `search()` 可传稀疏向量到 sparse field。 | 不支持。 |
| 向量+全文混合检索 | `hybrid_search(query, vector_weight, fulltext_weight, normalize_method)`。 | `hybrid_search(reqs, ranker, ...)` 支持多路 ANN request 和 rerank；全文可作为 sparse/BM25 路参与。 | 仅支持多稠密向量请求的客户端侧 RRF，不支持全文路。 |
| 稠密+稀疏混合检索 | `dense_sparse_hybrid_search(query, sparse_vector, dense_weight, sparse_weight, normalize_method)`。 | 支持 dense+sparse hybrid search，通过多 vector field/request 和 ranker 组合。 | 不支持 sparse，因此不支持 dense+sparse。 |
| 混合检索归一化 | `min-max`、`rrf`，带权重。 | 官方 Ranker/Reranker，如 Weighted/RRF/Function/Model ranker。 | 只有客户端侧 RRF；支持 request `weight`，不支持 min-max。 |
| Ranker/Reranker | 只有本地 `_combine_results()` 逻辑。 | 支持 `BaseRanker`、RRF、Weighted、Function/Model Ranker 等。 | 支持 `RRFRanker`、`WeightedRanker` 形态，客户端侧 RRF/加权 RRF；Function/Model Ranker 不支持。 |
| Function | 无 Milvus Function 模型。 | 支持 Function，例如 BM25 Function，也有 collection function 管理能力。 | `create_function/list_functions/drop_function` 明确抛不支持。 |
| Highlighter | 无。 | 全文搜索可配置 highlighter；search API 有 `highlighter` 参数。 | 不支持。 |
| GroupBy / TopHits / search aggregation | 无。 | search/hybrid_search 支持 group_by、TopHits、search aggregation 等高级返回组织。 | 支持 `search(group_by_field=..., group_size=...)` 基础分组；不支持 Milvus TopHits/Search Aggregation 对象。 |
| Search/query iterator | 无。 | `search_iterator()`、`query_iterator()`。 | 支持 `query_iterator()`；`search_iterator()` 支持单查询向量，分批返回 hit。 |
| Range search / radius | 未见。 | search params 支持 `radius`、`range_filter` 等。 | 支持 `radius` / `range_filter`，会映射为 Vastbase 距离操作符过滤；L2 直接按距离，COSINE/IP 会把 Milvus score 边界转换为距离边界。 |
| Search params 下发 | `index_search_params` README 提到，但当前源码没有完整使用。 | 完整按索引类型支持搜索参数。 | 支持 `nprobe/probes -> ivf_probes`、`ef/efSearch -> hnsw_ef_search`、`radius/range_filter`；不支持需重启的 `max_vector_indexer_query_threads`。 |
| 多向量字段 | 未见明确支持。 | 支持 collection 多 vector field 与 hybrid search。 | 支持通过 `vector_field_name` / `anns_field` 指定字段；可用 `hybrid_search()` 合并多向量字段结果。 |
| 自定义表字段 | `custom_fields={"category": "VARCHAR(50)"}`。 | schema field。 | `extra_fields` / `schema`。 |
| Metadata 存储 | `meta_data JSONB`。 | dynamic field / JSON / scalar fields。 | `"$meta" JSONB` 动态字段；也支持普通 JSONB 字段、JSON contains 查询和 JSONB GIN index helper。 |
| Metadata filter 安全性 | 源码中 dict filter 拼接 SQL 字符串，需注意注入风险。 | 表达式由 Milvus 解析，支持模板参数。 | filter 编译为参数化 SQL，支持基础算术表达式，拒绝 raw SQL 子查询/函数等。 |
| 返回数据模型 | `Document` 或 `(Document, score)`。 | Milvus Hit/SearchResult/dict。 | Milvus 风格 dict/list。 |
| from_texts | 源码支持 `VBVector.from_texts()`。 | 不适用；MilvusClient 不提供 VectorStore 构造器。 | 不支持。 |
| from_documents/from_embeddings | README 宣称支持，但当前源码未见对应实现。 | 不适用。 | 不支持。 |
| 低层 SQL 执行 | 通过 SQLAlchemy session/connection 间接执行。 | 不暴露 SQL。 | 暴露 `execute()`、`cursor()`，便于直接执行 Vastbase SQL。 |
| pyvector/vexdb 类型适配 | 随仓带 `vexdb-psycopg2`，支持 float/half/int8/sparse vector 适配代码。 | 不适用。 | 可尝试 `vastbase.psycopg2.register_vector`，失败时回退为字符串 literal；只覆盖 floatvector。 |
| Live smoke / 测试 | 这个 Git 带 `tests/test_readme_features.py`；未在本次对比中执行。 | 官方 SDK 能力以文档为准，未本地连 Milvus 执行。 | 已有离线单测和 live smoke 记录；P0/P1/P2 live check 文档显示通过。 |

## 差距优先级

| 优先级 | 建议补齐项 | 原因 |
| --- | --- | --- |
| P0 | 明确是否要新增 `VBVector` 兼容层 | 这是 pyvastbase2 和我们 SDK 最大的使用心智差异；没有它就无法直接承接 `add_texts()` / `similarity_search()` 用户。 |
| P0 | dict filter 兼容层 | pyvastbase2 用户会写 `filter={"source": "test"}`；我们现在只吃 Milvus 表达式字符串。 |
| P1 | `Document` / `Embeddings` / `DistanceStrategy` 轻量对象 | 可低成本承接官方 README 示例，且不影响现有 Milvus-style client。 |
| P1 | `add_texts()`、`add_embeddings()`、`similarity_search*()` | 这是 pyvastbase2 README 的核心入门路径。 |
| P1 | metadata GIN helper / `index_manager` 兼容壳 | 当前已有通用 `create_scalar_index()`，但方法名不兼容。 |
| P1 | 全文检索能力评估 | 如果 Vastbase 实例稳定支持 `USING fulltext`、`@~@`、`bm25_score()`、词典模板，可补 `FulltextManager`；否则应继续明确不支持。 |
| P2 | 稀疏向量能力评估 | 需要确认 Vastbase 当前 `sparsevector` 类型、索引和距离操作符是否可用；不能只按 Milvus `SPARSE_FLOAT_VECTOR` 硬映射。 |
| P2 | async client | 已补 `AsyncMilvusClient` awaitable 外观；若后续需要真正异步驱动, 再评估 asyncpg/psycopg3。 |
| P2 | hybrid min-max / dense+sparse / vector+fulltext | 依赖全文和稀疏是否补齐。 |
| P3 | Milvus 高级能力：ResourceGroup、Snapshot、Highlighter、GroupBy、Iterator、Function Ranker | 这些和 Vastbase SQL 模型差异大，除非有明确业务场景，否则不建议伪兼容。 |

## 来源（公开对照，非本仓库上游）

- 官方 pyvastbase2 固定提交（仅调研对照）：`https://gitee.com/dbalyy_dbalyy/pyvastbase2/tree/a35278fdfe0b962f0b3c4616ec8fd3ba136ee93c`
- 官方 pyvastbase2 README：`https://gitee.com/dbalyy_dbalyy/pyvastbase2/blob/a35278fdfe0b962f0b3c4616ec8fd3ba136ee93c/README.md`
- Milvus `create_collection()`：`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Collections/create_collection.md`
- Milvus `insert()` / `search()` / `hybrid_search()`：`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/insert.md`、`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/search.md`、`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/hybrid_search.md`
- Milvus `create_index()` / `prepare_index_params()`：`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Management/create_index.md`、`https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Management/prepare_index_params.md`
- Milvus 全文检索和 BM25：`https://milvus.io/docs/full-text-search.md`、`https://milvus.io/docs/bm25-function.md`
- Milvus 稀疏向量：`https://milvus.io/docs/sparse_vector.md`
- Milvus AsyncMilvusClient：`https://milvus.io/api-reference/pymilvus/v2.6.x/MilvusClient/Client/AsyncMilvusClient.md`
