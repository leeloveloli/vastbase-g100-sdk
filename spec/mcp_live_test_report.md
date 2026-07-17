# Vastbase G100 MCP Live Test Report

Date: 2026-05-30

## Environment

- Host: Windows + WSL `Ubuntu-22.04`
- VastBase start workflow: local `vbstart` skill instructions
- Instance: `/vastbase/oracle`
- Port: `15432`
- User: `test_user`
- Socket host used by tests: `/tmp`
- Database: `postgres`
- Test schema: `vb_mcp_live_schema`

## VastBase Startup Evidence

The `vbstart` workflow detected the Build9 multi-instance layout:

- Manager: `/vastbase/manage.sh`
- Environment: `/vastbase/env-build9.sh`
- Instance: `oracle`
- Fixed port: `15432`

Startup/status checks:

```text
/vastbase/manage.sh oracle status
no server running

/vastbase/manage.sh oracle start
server started (/vastbase/oracle)

/vastbase/manage.sh oracle status
vb_ctl: server is running (PID: 53)
/vastbase/home/bin/vastbase "-D" "/vastbase/oracle"

/vastbase/manage.sh oracle port
15432

show sql_compatibility;
A
```

## Test Cases

### Offline Unit Tests

Command:

```powershell
python -m unittest discover -s tests
```

Result:

```text
Ran 97 tests in 0.184s
OK
```

Coverage:

- Existing SDK SQL/helper/fake-client tests
- MCP server tool registration
- MCP resource registration
- MCP tool-to-SDK delegation
- MCP CLI argument parsing

### MCP Tool Schema Smoke

Command:

```powershell
python - <<'PY'
from vastbase_g100.mcp_server import create_server
# instantiate with fake client and call FastMCP.list_tools()
PY
```

Result:

```text
28 True
```

Coverage:

- FastMCP can instantiate the server
- `vastbase_search` is visible in the generated MCP tool list
- 28 tools are exposed

### Live MCP Tool Test

Command:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_DATABASE=postgres VASTBASE_USER=test_user VASTBASE_SCHEMA=zhishiku PYTHONPATH=src python3 examples/mcp_live_check.py"
```

Result:

```text
ping 3 0 9 0
create_collection ok
create_partition ok
write ok 2 1
index ok ['vb_mcp_live_docs_pkey', 'vb_mcp_live_docs_text_fulltext_idx', 'vb_mcp_live_docs_vector_hnsw_idx']
metadata ok
query ok [{'id': 1, 'text': 'alpha fox', 'color': 'red'}, {'id': 3, 'text': 'gamma fox', 'color': 'red'}]
get ok [{'id': 3, 'text': 'gamma fox'}, {'id': 1, 'text': 'alpha fox'}]
search ok {'id': 3, 'distance': 0.0, 'entity': {'text': 'gamma fox', 'category': 'animal'}}
text_search ok {'id': 3, 'score': 0.470004, 'entity': {'text': 'gamma fox', 'category': 'animal', '_highlights': {'text': 'gamma <mark>fox</mark>'}}}
hybrid_text_search ok {'id': 3, 'score': 0.03278688524590164, 'entity': {'text': 'gamma fox', 'category': 'animal'}}
hybrid_search ok {'id': 3, 'score': 0.02459016393442623, 'entity': {'text': 'gamma fox'}}
alias ok {'alias': 'vb_mcp_live_alias', 'collection_name': 'vb_mcp_live_docs'}
stats_resource ok 3
delete ok {'delete_count': 1}
cleanup ok
MCP live check passed
```

Coverage:

- `vastbase_ping`
- `vastbase_create_collection`
- `vastbase_create_partition`
- `vastbase_insert`
- `vastbase_upsert`
- `vastbase_create_index` for vector and fulltext indexes
- `vastbase_list_indexes`
- `vastbase_list_collections`
- `vastbase_describe_collection`
- `vastbase_query` with dynamic JSON field filtering
- `vastbase_get` with input order preservation
- `vastbase_search`
- `vastbase_text_search` with highlights
- `vastbase_hybrid_text_search`
- `vastbase_hybrid_search`
- `vastbase_create_alias`
- `vastbase_describe_alias`
- `vastbase_collection_stats`
- `vastbase://collections` resource
- `vastbase_delete`
- `vastbase_drop_alias`
- `vastbase_drop_collection`

### Existing SDK Live Check

Command:

```powershell
wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 VASTBASE_DATABASE=postgres VASTBASE_USER=test_user VASTBASE_SCHEMA=zhishiku PYTHONPATH=src python3 examples/p0_live_check.py"
```

Result:

```text
created_with_index_params
{'insert_count': 3, 'ids': [1, 2, 3], 'primary_keys': [1, 2, 3]}
query_filter [{'id': 1, 'text': 'alpha'}, {'id': 3, 'text': 'gamma'}]
search_filter [[{'id': 3, 'distance': 0.0, 'entity': {'text': 'gamma'}}, {'id': 1, 'distance': 1.19209289550781e-07, 'entity': {'text': 'alpha'}}]]
ip_order [[{'id': 3, 'distance': -2.0, 'entity': {'text': 'gamma'}}, {'id': 1, 'distance': -1.0, 'entity': {'text': 'alpha'}}, {'id': 2, 'distance': 0.0, 'entity': {'text': 'beta'}}]]
delete_filter {'delete_count': 1}
get_after_delete [{'id': 1, 'text': 'alpha'}, {'id': 3, 'text': 'gamma'}]
```

## Issues Found And Fixed

1. WSL had an older `mcp` package that failed on postponed string annotations from `from __future__ import annotations`.
   - Fix: MCP registration now resolves annotations with `get_type_hints()` before passing functions to FastMCP.

2. The same older `mcp` package also failed when a parameter annotation was bare `Any`.
   - Fix: MCP registration maps bare `Any` to `object` for FastMCP compatibility.

3. FastMCP `call_tool()` return shape differs between installed Windows and WSL versions.
   - Fix: `examples/mcp_live_check.py` normalizes both tuple structured output and older content-block output.

## Conclusion

The MCP server passed offline tests, schema-generation smoke tests, and a real live MCP tool chain against a started VastBase G100 instance. The live test covered collection lifecycle, partition, writes, vector index, fulltext index, vector search, BM25 search, hybrid search, alias, stats resource, delete, and cleanup.
