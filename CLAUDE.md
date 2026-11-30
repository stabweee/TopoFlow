# CLAUDE.md — TopoFlow

Models vertical sag-curve anomalies and traffic phase breakdown at the I-495 American Legion Bridge (-3.2% descent, +3.8% climb) via empirical transport physics and causal econometrics.
**Stack**: Python 3.12+ (`uv`), polars, duckdb, geopandas, shapely, pyproj, laspy, statsmodels, linearmodels, scipy, pydantic v2, pytest, ruff.

## Commands (`uv` only, never global `pip`)
- `uv sync` | `uv add <pkg> [--dev]`
- `uv run ruff check . [--fix]` | `uv run ruff format . [--check]`
- `uv run pytest -v` | `uv run --with mypy mypy src tests`
- **Verify**: `uv run ruff check . && uv run ruff format --check . && uv run pytest -v`

## Invariants
- **CRS**: all metric calcs, grades, buffers in UTM 18N `EPSG:26918`; `EPSG:4326` only for ingest/export.
- **Data**: `data/raw/` read-only. Marts = compressed Parquet. Vectorized Polars/DuckDB only (no row iteration).
- **Security**: no hardcoded credentials. Tests use synthetic mocks in `tests/fixtures/`; no network or production data.

## Workflow (never write code without approval)
1. Analyze files/schemas → concise plan (scope, files, signatures, edge cases, verify cmds; phase big work) → ask *"Would you like me to proceed with these changes as planned?"* and wait.
2. Implement (no TODO stubs).
3. **`test-writer`** agent (`subagent_type: "test-writer"`; Sonnet, can only write under `tests/`; never write tests in the main thread): pass only public signatures, expected behavior, target test path, invariants (EPSG:26918, `tests/fixtures/` mocks, zero-division). Omit implementation code. It writes tests, runs `uv run pytest <path> -v`, returns a ≤10-line summary.
4. Run **Verify**; fix until 100% green. A `Stop` hook (`.claude/hooks/quality_gate.py`) also runs Verify whenever `.py`/`.toml` files changed since the last green run; treat its failure output as blocking.
5. **Milestone gate** (end of Phases 1–6 only): generate and visually inspect a domain figure in `outputs/figures/` (e.g. `p1_corridor_centerlines.png`), confirming physical properties.
6. **`code-reviewer`** agent (`subagent_type: "code-reviewer"`; Sonnet, read-only) on `git diff`: scope, zero-division, nulls, CRS, vectorization, test rigor, typing. Fix, re-verify until clean. Return a concise findings list.
7. Update docs + `AGENT_STATE.md` (keep it short; history goes in `docs/changelog.md`).

**Scale to task size**: steps 3 and 6 are mandatory for new or changed `src/` logic. Docs-only, config-only, or trivial edits (<~20 lines, no new behavior) need only step 1 approval + Verify.

**Delegation**: use `test-writer` / `code-reviewer` for new or changed `src/` logic, refactors touching public signatures, and pre-commit review of non-trivial diffs. Keep docs, config, and <~20-line edits in the main session. Never use `general-purpose` for these roles.

**Done** = all applicable steps above completed.

## Git
Before any git write, show target files, command, and message, then ask *"Would you like me to stage/commit/push these changes?"* Wait for explicit approval.
