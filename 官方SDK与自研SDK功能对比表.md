# 官方 SDK 与自研 SDK 功能对比表

日期: 2026-05-26

## 优化原则

- Milvus 已有能力: 以 PyMilvus 2.6.6 语义和自研 `MilvusClient` 现有契约为准.
- Milvus 没有但官方 SDK 有的 Vastbase 原生能力: 作为 `VastbaseG100Client` 扩展方法补入.
- 官方 SDK 与 Milvus 或自研契约冲突: 保留 Milvus 或自研契约, 不替换主入口和返回结构.

## 功能对比与处理结果

| 功能项 | Milvus 是否有 | 官方 SDK 能力 | 自研优化前 | 本次处理 | 自研优化后结论 |
| --- | --- | --- | --- | --- | --- |
| 主客户端入口 | 有, `MilvusClient` | 以 Vastbase/ORM 风格和全局连接别名为主 | `VastbaseG100Client` + `MilvusClient` facade | 保留自研 `MilvusClient`, 不切换官方 ORM | 以 Milvus-style client 为主入口 |
| 返回结构 | 有, PyMilvus 返回 dict/list 或对象 | 官方有 `MutationResultWrapper` 等包装 | 写入返回 `{"insert_count", "ids", "primary_keys"}` | 不吸收官方包装对象 | 保持现有 dict 契约 |
| filter 表达式 | 有, Milvus Boolean Expression | 官方路径可接受偏 SQL 的表达式 | 参数化编译 Milvus 子集, 拒绝 raw SQL | 不吸收 raw SQL 方式 | 保持参数化安全路径 |
| 版本检测 | Milvus 无 Vastbase 版本概念 | `SELECT vb_version()` 并按 Build/Patch 判断 | 无统一版本门控 | 新增 `get_vb_version()` / `check_vb_version()` | 已支持, 连接级缓存 |
| `FLOAT_VECTOR` | 有 | `floatvector(dim)` | 已支持 | 保留 | 已支持 |
| `FLOAT16_VECTOR` | 有 | `halfvector(dim)`, V3.0 Build 9 Patch 1+ | 不支持 | 吸收官方 Vastbase 原生映射 | 已支持, 带版本门控 |
| `INT8_VECTOR` | 有 | `int8vector(dim)`, V3.0 Build 9 Patch 1+ | 不支持 | 吸收官方 Vastbase 原生映射 | 已支持, 带版本门控和 int8 值校验 |
| `SPARSE_FLOAT_VECTOR` | 有 | `sparsevector`, V3.0 Build 9 Patch 1+ | 显式不支持 | 吸收官方 Vastbase 原生映射 | 已支持字段, 写入, 搜索 literal, IP/COSINE opclass |
| `BINARY_VECTOR` | 有 | 未见完整 Vastbase 映射 | 显式不支持 | 保持不支持 | 继续 `VastbaseFeatureError` |
| `BFLOAT16_VECTOR` | 有 | 官方资料未确认完整实现 | 不支持 | 保持不支持 | 继续 `VastbaseFeatureError` |
| 新向量索引 opclass | Milvus 有对应索引语义 | 官方映射 half/int8/sparse opclass | 仅 floatvector opclass | 补 halfvector, int8vector, sparsevector opclass | 已支持, sparse 不声明 L2 |
| 稀疏向量 literal | 有 | `{idx:value}/dim` | 不支持 | 补 mapping, indices/values, pair list 编码 | 已支持 |
| BM25 高亮函数 | Milvus 有 highlighter, 但不是同一函数 | `bm25_search_highlight()` | 只有应用层 highlighter | 作为 Vastbase 扩展方法补入 | 已支持, 不替换 Milvus highlighter 兼容层 |
| vectorbuffer 诊断 | Milvus 无 | `vectorbuffer_inspect()` | 无 | 作为 Vastbase 扩展方法补入 | 已支持 |
| bulkbuffer 诊断 | Milvus 无 | `bulkbuffer_inspect()` | 无 | 作为 Vastbase 扩展方法补入 | 已支持 |
| 用户管理 | 有, `create_user/drop_user/list_users/update_password` | 官方有 `create_user/drop_user/reset_password/list_users` | 仅 role 基础方法 | 以 Milvus 命名补齐, 复用 SQL user | 已支持 |
| 角色管理 | 有, `create_role/drop_role/grant_role/revoke_role/list_roles` | 官方有授权相关函数 | 有 create/drop/grant/revoke role | 补 `list_roles` 并保留原 SQL 映射 | 已支持 |
| 权限授予 | 有, `grant_privilege/revoke_privilege` | 官方有 `grant/revoke` | 无对象权限入口 | 同时支持 Milvus 命名和官方 `grant/revoke` 别名 | 已支持 COLLECTION/TABLE/DATABASE/SCHEMA/FUNCTION |
| 异步客户端 | 有, `AsyncMilvusClient` | 官方有 async connection/client | 无 async client | 补 awaitable `AsyncMilvusClient` facade | 已支持调用形态, 底层仍复用同步 SQL client |
| Collection/ORM | 有旧 ORM, 但主推 `MilvusClient` | 官方 ORM 能力更完整 | 不实现 ORM | 不吸收 | 保持不支持, 避免主入口分裂 |
| 全局连接别名 | Milvus 旧 connections 有 | 官方以 alias 管连接 | client 实例持有连接 | 不吸收 | 保持实例连接模型 |
| 服务端 Function pipeline | 有 | 官方与 Vastbase SQL 能力不同 | 客户端 Function/embedding/rerank | 不替换 | 保持客户端侧实现 |

## 验证结果

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| 优化前基线 | `python -m unittest discover -s tests -v` | 76/76 通过 |
| 本次实现后 | `python -m compileall -q src tests; python -m unittest discover -s tests -v` | 85/85 通过 |
| live check | 需要可用 Vastbase G100 实例和 `VASTBASE_*` 环境变量 | 当前未执行 |

