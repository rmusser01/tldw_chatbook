# ADR-421: Ratcheted static type-checking gate (`mypy` per-file baseline)

> Renumbered from ADR-385 on 2026-12-20 when unstacking PR #4209 onto `dev` (ADR-385 was taken by `385-ratatui-terminal-client-host-process-and-terminal-handoff.md`).

> Renumbered from ADR-414 on 2026-12-21. The [Sync owner decision](414-production-sync-owner-transactions.md) dated 2026-12-01 keeps that number under the [numbering rule](README.md#numbering-rule).

> Renumbered from ADR-415 on 2026-12-22. The [local CalDAV import decision](415-calendar-local-caldav-import.md) already holds that number on `dev`; 417 to 420 are claimed by open branches.

Status: Accepted 2026-12-14  
Date: 2026-12-14  
Related Task: [TASK-45706](../tasks/task-45706%20-%20Add-ratcheted-static-type-checking-gate-to-CI.md)  
Spec: [2026-12-14-static-typecheck-gate-design.md](../../Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md)  
Related ADR: [ADR-355](355-ruff-lint-gate.md)

## Context

`pyproject.toml` has carried a permissive `[tool.mypy]` block (`follow_imports = "skip"`, `ignore_missing_imports = true`), yet no GitHub Actions workflow runs any static typechecker. Interface mismatches across `app_services.py`, `DB/`, `Utils/`, and `Agents/` protocols (such as missing attributes on service bundles or mismatched return types) therefore surface only during slow integration/UI runs or after merge.

Empirical benchmarking on the lower architectural layers (`kernel` + `DB/` + `app_services.py` + `Agents/`, 265 files) with compiled `mypy 2.3.0` (already installed in `.venv`) showed:

- Cold run completes in ~6 s CPU with `--follow-imports=skip`, while still fully type-checking cross-module calls between all 265 gated files and avoiding crawling into `UI/` (where legacy comments in `library_screen.py` trigger a mypy Python-2 type-comment parse error).
- Third-party packages installed in local `.venv` vs a bare `pip install mypy==2.3.0` CI runner shifted counts by 5 errors (921 vs 916).
- Host OS platform shifted counts by 1 error (`--platform darwin`: 916 vs `--platform linux`: 917 on `tldw_chatbook/Utils/file_durability.py`).

## Decision

1. **`mypy==2.3.0` is the pinned static typechecker** for CI and local preflight, configured in `[tool.mypy]` inside `pyproject.toml`:
   - `python_version = "3.12"` (matching the repository runtime floor pinned by `Tests/Packaging/test_python_runtime_floor.py`).
   - `platform = "linux"` and `no_site_packages = true`, ensuring byte-identical results across macOS, Linux, Windows, local virtualenvs with arbitrary optional extras, and bare `pip install mypy==2.3.0` CI runners.
   - `follow_imports = "skip"` and `ignore_missing_imports = true`, checking all cross-module contracts among the explicitly listed gated targets without crawling into un-gated higher layers.
   - `files = [...]` is the single source of truth for the gated scope, read directly by `Tests/lint/mypy_gate.py` via stdlib `tomllib`.

2. **Initial layer-ordered scope (300 files on `dev` at rebase):**
   - Kernel root modules (`tldw_chatbook/__init__.py`, `config.py`, `Constants.py`, `Logging_Config.py`) and kernel packages (`Utils`, `Metrics`, `state`, `runtime_policy`, excluding `Third_Party`).
   - DB layer (`tldw_chatbook/DB`, `tldw_chatbook/app_services.py`).
   - Core agent runtime (`tldw_chatbook/Agents`).
   - Expansion roadmap: add remaining `domain` packages (`Chat`, `Library`, `Notes`, `Workspaces`, `Backup_Recovery`, etc.) in follow-up ratchets, then `presentation` (`UI`, `Widgets`, `Event_Handlers`) once lower layers stabilize.

3. **Per-`(file, error-code)` allow-shrink ratchet (`Tests/lint/mypy_gate.py`, `Tests/lint/mypy_baseline.tsv`):**
   - Mirrors ADR-355's per-file Ruff ratchet: any `(posix_rel_path, code)` with `current > allowed` fails (exit 1) with offending line numbers; `current <= allowed` passes (exit 0) and prints improved rows.
   - **Hard zero-`syntax` / zero-uncoded-error policy:** `syntax` errors and uncoded (`code is None`) mypy errors always fail immediately and are forbidden in `mypy_baseline.tsv`.
   - **Version-header pinning:** `mypy_baseline.tsv` records `# generated with: mypy 2.3.0` (normalized semantic version, ignoring `(compiled: yes|no)`). Local version mismatches warn during checks and fail `--update-baseline` unless `--allow-version-change` is passed.
   - **Isolated gate cache:** Uses `--cache-dir <repo_root>/.mypy_cache/gate` so local `preflight.sh` warm runs stay fast (~1–2 s) without thrashing IDE caches.

4. **Escape-hatch discipline:** Planned companion work in `TASK-45705` (ADR-355) ratchets inline `# type: ignore` suppressions per file; until that gate lands, reviewers and `mypy_gate.py` guidance direct authors to fix underlying type errors rather than silencing them.

5. **CI & local preflight wiring:** `.github/workflows/lint.yml` adds `gate-typecheck` (ADR-359 control runner routing, `pip install mypy==2.3.0`, runs `Tests/lint/mypy_gate.py` and `python -m unittest Tests/lint/test_mypy_gate.py -v`), mirrored into `.github/workflows/derived-artifacts.yml`'s `preflight` job (per `test_required_preflight_runs_the_same_pinned_lint_rules`) and registered in `Tests/CI/test_self_hosted_runner_routing.py`. `scripts/preflight.sh` runs `Tests/lint/mypy_gate.py` when `mypy` is installed locally (skipping with an install hint otherwise unless `PREFLIGHT_REQUIRE_MYPY=1`).

## Consequences

- New type errors in `kernel`, `DB/`, `app_services.py`, and `Agents/` fail both local preflight and PR CI deterministically in seconds.
- Existing 1,037 baselined errors across 301 `(file, code)` pairs in 129 files (300 gated files total) do not block unrelated PRs and can be paid down incrementally with `--update-baseline`.
- Expanding the gate to a new package is a single-line addition to `[tool.mypy].files` plus a baseline regeneration.
- Third-party library typing (e.g. `pydantic` or `httpx` stubs) is intentionally deferred by `no_site_packages = true` so CI stays install-light and deterministic; internal `Protocol` and data-model contracts are fully checked.

## Alternatives considered

- **Astral `ty`:** Fast Rust checker from the Ruff team, but not currently installed in `.venv` and still evolving its diagnostic codes faster than `mypy`; worth revisiting once `ty` stabilizes if mypy speed becomes a bottleneck on larger layers.
- **`basedpyright` / `pyright`:** Stronger inference, but introduces a Node/pyright toolchain not installed locally and higher initial baseline churn.
- **Full-repo mypy with `--follow-imports=silent` immediately:** Crawls into legacy `UI/` files (including `# type:` comment parse errors in `library_screen.py`), multiplies cold runtime, and mixes presentation debt with core boundary enforcement.
- **Running mypy against full `.venv` site-packages:** Rejected because error counts vary with whichever optional extras (`[embeddings_rag]`, `[audio]`, etc.) happen to be installed, causing local/CI baseline drift.
