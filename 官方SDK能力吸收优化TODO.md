# 官方 SDK 能力吸收优化 TODO

日期: 2026-05-26

## 执行规则

- [x] 固定优化原则: Milvus 已定义的 API 或语义优先沿用 `pymilvus 2.6.6` 与当前自研 SDK 形态.
- [x] 固定补齐原则: Milvus 未定义但官方 SDK 已实现的 Vastbase 原生能力, 以自研客户端扩展方法补入.
- [x] 固定冲突原则: 官方返回结构, 对象模型或调用方式与 `MilvusClient` 当前契约冲突时, 不替换现有契约.
- [x] 固定证据口径: 以官方 wheel 源码, 官方文档, 当前源码和测试结果作为判断依据.

## 基线与回退

- [x] 提交优化前工作区基线: `61cee3b chore: snapshot sdk before official capability merge`.
- [x] 执行基线离线测试: `python -m unittest discover -s tests -v`, `76/76` 通过.
- [x] 建立 `重大变更节点记录.md`, 记录风险, 影响范围, 验证命令和回退方式.

## 冲突边界确认

- [x] 核验 `pymilvus 2.6.6` 已包含 `MilvusClient`, `AsyncMilvusClient`, `Collection`, RBAC API 和新向量 `DataType`.
- [x] 保留自研 `MilvusClient` dict 返回结构, 不切换为官方 `MutationResultWrapper`.
- [x] 保留参数化 Milvus filter, 不切换为官方可接受 raw SQL 的 `expr` 查询路径.
- [x] 保留客户端 embedding/rerank 和 Proxy 迁移路径, 不切换为官方 `Collection` 主入口.

## 第一批: 官方原生能力补入

- [x] 实现 `get_vb_version()` 与 `check_vb_version()`, 按连接缓存 `vb_version()` 解析结果.
- [x] 对 Vastbase 3.0.9+ 原生功能增加版本门控, 失败时返回明确错误.
- [x] 以 Milvus `DataType` 命名补入 `FLOAT16_VECTOR`, `INT8_VECTOR`, `SPARSE_FLOAT_VECTOR` 到 Vastbase SQL 类型映射.
- [x] 为新向量类型补入索引 opclass 和值编码校验, 保持 `BINARY_VECTOR` 显式不支持.
- [x] 增加 Vastbase 原生 `bm25_search_highlight()` 扩展方法, 不替代现有 Milvus highlighter 兼容实现.
- [x] 增加 `vectorbuffer_inspect()` 与 `bulkbuffer_inspect()` 扩展方法.
- [x] 为以上能力增加离线测试和 API contract 记录.

## 第二批: Milvus 已有能力按自研形态补齐

- [x] 以 Milvus 命名补齐用户与权限入口, 复用 Vastbase SQL 用户/角色/授权能力.
- [x] 提供 `AsyncMilvusClient` 兼容入口, 保持同步 `MilvusClient` 业务契约不变.
- [x] 为新增入口增加测试与使用文档.

## 明确保留与不替换

- [x] 记录官方 `Collection`/ORM 不替换 `MilvusClient` 主入口的决策.
- [x] 记录官方 `MutationResultWrapper` 不替换当前 dict 返回契约的决策.
- [x] 记录官方全局连接别名模式不替换当前 client 实例连接模型的决策.
- [x] 记录 `BINARY_VECTOR` 与 `BFLOAT16_VECTOR` 不在缺少官方完整实现或实库证据时宣称支持.

## 验证与交付

- [x] 运行完整离线测试并记录结果.
- [x] 运行可执行的 Vastbase live check, 或记录当前环境阻塞证据.
- [x] 更新 SDK 功能文档, README 与最终功能对比表.
- [x] 提交本轮实现 commit: `9e5f58c feat: absorb official vastbase sdk capabilities`, 保留基线 commit 可单独回退.
