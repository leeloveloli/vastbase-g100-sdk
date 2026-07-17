# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python SDK for Vastbase G100 vector search with a Milvus-style API.

- `src/vastbase_g100/`: package source. Core entry point is `client.py`; SQL helpers, filters, schema, indexes, rankers, and errors live in separate focused modules.
- `tests/`: offline unit tests using fake connections and SQL/helper assertions.
- `examples/`: runnable smoke and live-check scripts against a Vastbase instance.
- `spec/`: API contracts, SQL fixtures, error cases, and live smoke matrix documentation.
- Root Markdown files contain research notes and feature comparison matrices.

## Build, Test, and Development Commands

Use an isolated Python environment. Python 3.9+ is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

- `pip install -e .[dev]`: installs the SDK in editable mode with test dependencies.
- `python -m unittest discover -s tests`: runs the offline test suite.
- `python examples/smoke_test.py`: runs a live smoke test using `VASTBASE_*` environment variables.
- `wsl -d Ubuntu-22.04 sh -lc "cd /mnt/d/path/to/vastbase-g100-sdk && VASTBASE_HOST=/tmp VASTBASE_PORT=15432 PYTHONPATH=src python3 examples/p0_live_check.py"`: runs the documented local socket P0 live check.

## Coding Style & Naming Conventions

Follow the existing Python style: 4-space indentation, type hints for public APIs and helpers, explicit exceptions, and small modules with narrow responsibility. Keep imports grouped as standard library, third-party, then local package imports. Public SDK names use Milvus-compatible terminology where possible, for example `create_collection`, `prepare_index_params`, and `hybrid_search`. Tests should name behavior directly, such as `test_query_filter_is_parameterized`.

## Testing Guidelines

Add offline tests for SQL generation, filter compilation, validation, and fake-client behavior before relying on live checks. Live tests require a reachable Vastbase G100 instance and should read credentials from environment variables such as `VASTBASE_HOST`, `VASTBASE_PORT`, `VASTBASE_DATABASE`, `VASTBASE_USER`, `VASTBASE_PASSWORD`, and `VASTBASE_SCHEMA`. Do not hard-code passwords or instance-specific secrets.

## Commit & Pull Request Guidelines

The current history uses concise Conventional Commit-style subjects, for example `docs: add python sdk feature comparison matrix` and `chore: snapshot vastbase g100 sdk baseline`. Keep subjects imperative and scoped. Pull requests should include the behavioral change, affected modules, test command output, and any live-check evidence. For SDK API changes, update `README.md` or `spec/` when contracts or examples change.
