# Live Smoke Matrix

日期：2026-05-22

## 环境

- Host：Windows PowerShell + WSL `Ubuntu-22.04`
- Vastbase 进程：`/vastbase/home/bin/vastbase -D /vastbase/oracle`
- 连接方式：Unix socket `/tmp/.s.PGSQL.15432`
- Python 命令：`PYTHONPATH=src python3 ...`
- `select version()`：`PostgreSQL 9.2.4 on x86_64-pc-linux-gnu, compiled by g++ (GCC) 7.3.0, 64-bit`

## 已解除的待确认项

| 项 | 实测结论 |
| --- | --- |
| `examples/smoke_test.py` | 通过：建表、插入、`GRAPH_INDEX` 索引、搜索、query、delete、upsert、drop collection 均成功。 |
| `graph_index` | `CREATE INDEX ... USING graph_index` 成功。 |
| `hnsw` | `CREATE INDEX ... USING hnsw` 成功，且 `WITH (m=16, ef_construction=64)` 成功。 |
| `ivfflat` | `CREATE INDEX ... USING ivfflat` 成功，且 `WITH (ivf_nlist=100)` 成功。 |
| `IP` / `<#>` 排序 | 查询 `[1,0,0]` 时结果为 id `3,1,2`，距离 `-2.0,-1.0,0.0`；升序排序可以让内积更大的向量排前。 |
| `hnsw_ef_search` | `SET hnsw_ef_search = 100` 成功。 |
| `ivf_probes` | `SET ivf_probes = 10` 成功。 |
| `max_vector_indexer_query_threads` | 运行时 `SET` 失败：`cannot be changed without restarting the server`；已从 SDK 运行时 search params allowlist 移除。 |
| P0 live check | `examples/p0_live_check.py` 通过：`IndexParams`、参数化 filter、`query/search/delete/get`、`IP` 排序均成功。 |
| P1/P2 live check | `examples/p1_p2_live_check.py` 通过：动态 `$meta`、逻辑 partition、alias、bulk insert、多向量 `hybrid_search`、load state no-op、Sparse/Binary 显式不支持均成功。 |

## 可复跑命令

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/smoke_test.py"
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/p0_live_check.py"
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/p1_p2_live_check.py"
```
