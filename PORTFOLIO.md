# Portfolio 说明 · vastbase-g100-sdk

- **作者**：lee  
- **角色**：从零自研 Python SDK（整体代码原创；非官方 SDK fork）  
- **对 FDE 证明**：Milvus 风格 API 兼容层、向量检索抽象、能力边界文档、测试与示例  
- **与官方 SDK 关系**：开发时对照公开仓库 [dbalyy_dbalyy/pyvastbase2](https://gitee.com/dbalyy_dbalyy/pyvastbase2) 做能力对比与局部 API 形态借鉴；本仓库实现路径、SQL 映射、proxy/MCP 等均为自研。`guanfang/` 仅为官方公开文档摘录，用于对照。  
- **公开清洗**：已去除 `.venv`、`dist` 及第三方官方 SDK 源码/wheel（`guanfang/pyvastbase_official_src` 等）  
- **版权 / 许可**：MIT，Copyright (c) 2026 lee  
- **GitHub**：https://github.com/leeloveloli/vastbase-g100-sdk  
- **面试重点**：为何做兼容层、哪些能力刻意不伪装、hybrid/MCP 扩展意图、与官方 SDK 的差异取舍  

详见根目录 `README.md`。
