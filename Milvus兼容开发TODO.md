# Milvus 兼容开发 TODO

## 分类规则

- [ ] A 类: 底层机制一致或可直接映射 SQL, 立即补.
- [ ] B 类: 底层能力存在, 但需要语法转换或 SDK 侧结果整理, 分批补.
- [ ] C 类: 底层机制不同, 不伪装等价, 只做 Vastbase 独立扩展或明确抛错.

## A 类: 直接映射 SQL

- [x] `rename_collection()`: 使用 `ALTER TABLE ... RENAME TO ...`.
- [x] `truncate_collection()`: 使用 `TRUNCATE TABLE`.
- [x] `add_collection_field()`: 使用 `ALTER TABLE ADD COLUMN`.
- [x] `drop_collection_field()`: 使用 `ALTER TABLE DROP COLUMN`, 保护主键, 向量列, `$meta`, `_partition`.
- [x] `get_collection_stats()`: 返回行数, 表大小, 索引大小.
- [x] `list_indexes()` / `describe_index()`: 查询 `pg_indexes`.
- [x] `create_scalar_index()`: 使用 SQL 标量索引.
- [x] `has_partition()` / `get_partition_stats()`: 基于逻辑分区列查询.
- [x] `describe_database()`: 映射到 schema 元数据.
- [x] `list_aliases(collection_name=...)`: 在 metadata 表按 collection 过滤.
- [x] `get(ids=...)` 保持输入 ID 顺序.
- [x] `query/search/delete/get/hybrid_search` 统一接受 `partition_name` 单数别名.
- [x] `table_stats()` / `index_stats()`: 暴露 SQL 表和索引统计.
- [x] `analyze_table()` / `reindex_collection()`: 暴露 Vastbase 维护命令, 不叫 Milvus compact.
- [x] `compact_collection()`: 映射 Vastbase `VACUUM (ANALYZE)`, 不伪装 Milvus segment compaction.
- [x] Proxy database 控制面: `CreateDatabase` / `DropDatabase` / `ListDatabases` / `DescribeDatabase`.
- [x] Proxy alias 控制面: `CreateAlias` / `AlterAlias` / `DropAlias` / `DescribeAlias` / `ListAliases`.
- [x] Proxy partition 控制面: `CreatePartition` / `DropPartition` / `HasPartition` / `ShowPartitions` / `LoadPartitions` / `ReleasePartitions` / `GetPartitionStatistics`.
- [x] Proxy stats/index/maintenance 控制面: collection stats, index state/progress/statistics, flush state, compaction state.

## B 类: 机制可实现, 需要语法转换或 SDK 整理

- [x] `insert()` / `upsert()` 返回 `primary_keys`.
- [x] `MilvusClient` 兼容入口: 保持应用层 class 名称, 接受 `uri`, `token`, `db_name` 常用连接参数.
- [x] `upsert(partial_update=True)`: 使用 `COALESCE(EXCLUDED.col, table.col)`.
- [x] `hybrid_search()` 兼容 `AnnSearchRequest`, `RRFRanker`, `WeightedRanker`.
- [x] `query_iterator()`: 使用 `LIMIT/OFFSET`.
- [x] `search_iterator()`: 支持单查询向量分批返回.
- [x] `search_params.radius/range_filter`: 转换为 Vastbase 距离操作符范围过滤.
- [x] `search(group_by_field=...)`: 使用 SQL 窗口函数按字段分组取 Top hits.
- [x] `query()` 扩展基础算术表达式过滤: `+`, `-`, `*`, `/`, `%`.
- [x] 动态字段深层路径: `$meta.a.b`.
- [x] JSON contains / JSONB GIN helper.
- [x] `copy_insert()`: 使用 PostgreSQL/Vastbase COPY 协议导入行数据.
- [x] Vastbase 向量索引映射: `GRAPH_INDEX`, `HNSW`, `IVF_FLAT`, `IVF_PQ`, `DISKANN`, `HYBRIDANN`.
- [x] Vastbase fulltext/BM25 映射: `create_fulltext_index()` / `text_search()`.
- [x] Dense + BM25 融合: `hybrid_text_search()` 和文本请求混入 `hybrid_search()`.
- [x] 应用层高亮: `text_search(highlight_fields=...)`, 明确不是 Milvus Highlighter 等价.
- [x] 搜索 GUC 映射扩展: `hnsw_ef_search`, `ivf_probes`, `diskann_search_list_size`, `hybrid_query_ivf_probes_factor`, `ivfpq_refine_k_factor`.
- [x] 客户端侧 embedding/rerank 接口: `BaseEmbeddingFunction`, `OpenAIEmbeddingFunction`, `TEIEmbeddingFunction`, `TEIRerankFunction`, `VLLMRerankFunction`; `insert/search` 可接入 `embedding_function` 和 `rerank_function`.
- [ ] `AsyncVastbaseG100Client`: 基于异步驱动另开实现.

## C 类: 先不做 Milvus 伪等价

- [ ] Milvus 服务端 Function pipeline / BM25 Function / Function Ranker 的内核等价语义.
- [ ] Milvus Highlighter.
- [ ] Sparse / Binary / Float16 / BFloat16 / Int8 vector, 除非 Vastbase 原生类型和操作符确认可用.
- [ ] ResourceGroup / Replica / transfer node / transfer replica 的真实调度语义.
- [x] Proxy ResourceGroup control-plane 兼容元数据响应, 仅保证客户端探测不失败.
- [x] Flush / compact / compaction state 的 proxy client-safe 响应和 Vastbase 维护映射.
- [ ] Flush / compact / compaction state 的 Milvus segment 语义.
- [ ] Snapshot / backup 的 Milvus 工具体系.
- [ ] External collection / FileResource 的 Milvus 外部数据源语义.
- [ ] Consistency level, timestamp, ignore growing 的 Milvus 分布式一致性参数.

## 本轮执行队列

- [x] 实现 `list_aliases(collection_name=...)`.
- [x] 实现 `get()` 输入 ID 顺序保持.
- [x] 实现 `partition_name` 单数别名覆盖 `query/search/search_iterator/query_iterator/get/hybrid_search`.
- [x] 实现 `search(group_by_field=..., group_size=...)` 基础分组搜索.
- [x] 实现 Vastbase fulltext/BM25 检索和 dense+BM25 融合检索.
- [x] 实现 proxy database/alias/partition/index/stats/maintenance/resource-group control-plane.
- [x] 新增 `examples/extended_live_smoke.py`.
- [x] 跑 `python -m unittest discover -s tests`.
- [x] 跑 `examples/proxy_smoke_test.py` 实库 proxy smoke.
- [x] 跑 `examples/extended_live_smoke.py` 实库扩展 smoke.
- [x] 更新 README 和矩阵状态.
