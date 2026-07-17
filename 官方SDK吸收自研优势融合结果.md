# 官方 SDK 吸收自研优势融合结果

日期: 2026-05-26

## 版本节点

| 对象 | 节点 | 说明 |
|---|---:|---|
| 自研 SDK 当前对比节点 | `89aeb2e` | 已完成官方/自研单独功能对比文档. |
| 官方 SDK 源码基线 | `1077205` | 从 `guanfang/pyvastbase-0.1.1-py3-none-any.whl` 解包得到原始源码. |
| 官方 SDK 融合实现 | `11e2bb3` | 在官方源码上吸收自研优势, 保持官方整体设计理念. |

## 融合清单

| 自研优势 | 官方原状 | 融合方式 | 保持官方理念的处理 | 影响文件 | 验证 |
|---|---|---|---|---|---|
| 参数化 Milvus-style filter 编译 | `expr` 支持原始 SQL 字符串, `filter_utils` 的字符串路径不做参数化 | 新增 `compile_safe_expr()` 和 `compile_milvus_expr()`, `Collection.query/delete` 新增可选 `safe_expr` | 不替换 `expr`; 老代码继续用官方原始 SQL 契约, 新代码可主动选择安全参数化路径 | `utils/safe_expr.py`, `collection.py`, `utils/__init__.py`, `__init__.py` | `test_compile_safe_expr_*`, `test_query_safe_expr_*` |
| 自研 dict/ids 兼容输出 | 官方已有 `MutationResultWrapper`, 但缺 Milvus 常见 `ids` 别名 | 新增 `to_milvus_dict()` | 不改变 `to_dict()` 和 wrapper 默认 list-like 行为 | `core/mutation_result.py` | `test_mutation_result_exposes_milvus_ids_alias` |
| Embedding/Rerank 函数基类 | 官方没有客户端侧模型函数抽象 | 新增可选 `model` 模块: `BaseEmbeddingFunction`, `BaseRerankFunction`, `RerankResult` | 不绑定任何第三方服务, 不接管官方搜索 pipeline | `model/base.py`, `model/__init__.py`, `__init__.py` | `test_model_base_contracts_are_importable` |
| `MilvusClient` 应用层门面 | 官方主心智是 `connect + Collection + utility` | 新增薄封装 `MilvusClient`, `AsyncMilvusClient` | 只代理官方 `utility.connect` 和 `Collection`, 不搬运自研客户端主体 | `milvus_client.py`, `__init__.py` | `test_milvus_client_uri_normalization` |
| 离线 fake 验证 | 官方源码基线无新增融合测试 | 新增官方融合专项测试 | 不依赖实库, 只验证接口契约, SQL 参数绑定和导入稳定性 | `tests/test_official_fusion.py` | 新增测试 `7/7`, 全量离线 `92/92` |

## 未融合项

| 项目 | 处理 |
|---|---|
| 自研 `vastbase_g100` 包整体 | 不塞进官方包, 避免破坏官方目录和 API 心智. |
| 官方 ORM/AsyncCollection/Utility 主设计 | 不替换, 本轮只新增 helper 和薄门面. |
| gRPC Proxy | 不混入官方 Python 包主路径, 后续作为独立工具评估. |
| 实库行为承诺 | 本轮只做 compile/import/offline 测试, 未配置 Vastbase G100 实例时不声明 live 通过. |

## 验证结果

| 命令 | 结果 |
|---|---|
| `python -m compileall -q guanfang\pyvastbase_official_src\pyvastbase tests\test_official_fusion.py` | 通过 |
| `python -m unittest discover -s tests -p test_official_fusion.py -v` | `7/7` 通过 |
| `python -m unittest discover -s tests -v` | `92/92` 通过 |
