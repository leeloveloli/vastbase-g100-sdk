# 官方 SDK 吸收自研优势 TODO

日期: 2026-05-26

## 目标与边界

- [x] 固定目标: 保持官方 SDK 的 Collection, Utility, ORM, Async 等整体设计理念.
- [x] 固定融合原则: 自研优势以可选增强模块, helper, facade 或安全默认项加入官方源码, 不改官方主入口心智.
- [x] 固定回退原则: 官方源码基线单独提交, 融合实现单独提交, 回退使用 `git revert`.
- [x] 解出官方 wheel 源码并提交官方源码基线: `1077205`.
- [x] 定位官方源码中连接, collection, schema, search, utility, async, orm 的真实实现.
- [x] 对照自研优势选出第一批低冲突融合项.

## 第一批低冲突融合项

- [x] 吸收自研参数化 filter 安全编译能力, 以可选 `safe_expr` 或 helper 方式接入, 不替换官方 `expr`.
- [x] 吸收自研轻量 dict 返回工具, 作为 `MutationResultWrapper.to_milvus_dict()` 或兼容 helper, 不替换官方 wrapper.
- [x] 吸收自研 embedding/rerank provider wrapper, 作为官方可选 model helper 模块, 不绑定服务端 Function pipeline.
- [x] 吸收自研 MilvusClient facade 思路, 如官方已无同名入口则提供兼容门面, 不影响 `Collection`.
- [x] 吸收自研验证用 fake/offline 测试思路, 给新增能力补离线测试.

## 暂不融合

- [x] 不把自研 `vastbase_g100` 包整体塞进官方包.
- [x] 不替换官方 ORM, AsyncCollection, Collection 和连接别名模型.
- [x] 不改变官方 `MutationResultWrapper` 默认返回契约.
- [x] 不把 gRPC Proxy 混入官方 Python 包主路径, 仅作为后续独立工具评估.

## 验证与交付

- [x] 对官方源码执行可用的 import/compile 验证.
- [x] 运行新增或可执行测试.
- [x] 更新融合说明文档和 decision log.
- [x] 提交官方融合实现 commit: `11e2bb3`.
