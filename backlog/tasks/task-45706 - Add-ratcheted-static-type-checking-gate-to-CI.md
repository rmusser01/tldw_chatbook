---
id: TASK-45706
title: Add ratcheted static type-checking gate to CI
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - typing
  - ci
  - architecture
  - harness
dependencies: []
references:
  - backlog/decisions/429-static-typecheck-gate.md
  - Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md
  - pyproject.toml
  - .github/workflows/lint.yml
  - Docs/Architecture/layer-map.md
  - scripts/preflight.sh
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`pyproject.toml` configures a permissive `[tool.mypy]` section (`follow_imports = "skip"`, `ignore_missing_imports = true`), yet no GitHub Actions workflow runs any static typechecker. Interface mismatches across service boundaries, `app.services` protocols, and test doubles therefore surface only during slow UI or integration runs — or after merge.

Introduce a fast, pinned, ratcheted static type-checking gate in CI and local preflight, starting strictly on the lowest architectural layers (`kernel`, `DB/`, `app_services.py`, and `Agents/` contracts) and expanding upward without blocking unrelated work. Requires a new ADR documenting the chosen checker, pinning policy, scope progression, and baseline rules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A new ADR records the chosen static typechecker, version-pinning strategy, initial strict-layer scope, and baseline/ratchet rules before implementation begins.
- [x] #2 `.github/workflows/lint.yml` runs the pinned typechecker on pull requests and `dev` pushes over the agreed initial packages (`kernel`, `DB/`, `app_services.py`, and `Agents/` core contracts) and fails on any new type error beyond a checked-in shrink-only baseline.
- [x] #3 `scripts/preflight.sh` (or an explicit fast local check command documented alongside it) runs the same typecheck gate locally with matching version/config semantics.
- [x] #4 Targeted tests verify that introducing a deliberate type error in a gated module fails the gate while shrinking baseline debt passes and reports the improvement.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: yes
ADR path: backlog/decisions/429-static-typecheck-gate.md
Reason: Introduces pinned mypy==2.3.0 static type-checking in CI and preflight, --no-site-packages + --platform linux determinism rules, layer-ordered scope progression, and per-file ratcheting.
```

See [Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md](../../Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md) and [Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md](../../Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md):
1. Configure `[tool.mypy]` (`platform = "linux"`, `no_site_packages = true`, canonical `files = [...]`), implement `Tests/lint/mypy_gate.py`, generate `Tests/lint/mypy_baseline.tsv`, and add `Tests/lint/test_mypy_gate.py` (TDD).
2. Wire `mypy_gate.py` into `scripts/preflight.sh` after `test_layer_direction.py` and verify preflight/floor contracts.
3. Add `gate-typecheck` to `.github/workflows/lint.yml`, register it in `Tests/CI/test_self_hosted_runner_routing.py`, run targeted verification, and close out `TASK-45706`.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Approach & Key Decisions (ADR-429)
- **ADR-429 (`backlog/decisions/429-static-typecheck-gate.md`)**: Selected `mypy==2.3.0` as the pinned static typechecker with `python_version = "3.12"`, `platform = "linux"`, `no_site_packages = true`, `follow_imports = "skip"`, and `ignore_missing_imports = true` in `pyproject.toml` `[tool.mypy]`, ensuring deterministic results across local virtualenvs and CI runners. See [spec](../../Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md) and [plan](../../Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md).
- **Initial layer-ordered scope**: `[tool.mypy].files` is the single source of truth covering `kernel` root modules and packages (`Utils`, `Metrics`, `state`, `runtime_policy`), `DB/`, `app_services.py`, and `Agents/`.
- **Per-`(file, code)` allow-shrink ratchet**: Stdlib-only `Tests/lint/mypy_gate.py` reads `[tool.mypy].files` via `tomllib`, invokes mypy with `--cache-dir <repo_root>/.mypy_cache/gate`, enforces hard-zero `syntax` and uncoded (`code is None`) errors (forbidden in `Tests/lint/mypy_baseline.tsv`), fails closed on unexpected non-zero exits with no diagnostics, and compares per-`(posix_rel_path, code)` counts against `Tests/lint/mypy_baseline.tsv` (1,037 findings across 301 `(file, code)` pairs in 129 of 300 gated files under `mypy 2.3.0` on `dev`). Shrinking (`current <= allowed`) passes and prints improvements; `--update-baseline` checks the normalized mypy version header unless `--allow-version-change` is passed.
- **Preflight & CI wiring**: Wired `Tests/lint/mypy_gate.py` into `scripts/preflight.sh` (running when `mypy` is installed locally or `PREFLIGHT_REQUIRE_MYPY=1`, otherwise printing a clear skip + install hint), added the `gate-typecheck` job (ADR-359 control runner routing, `pip install mypy==2.3.0`, `Tests/lint/mypy_gate.py`, and `python -m unittest Tests/lint/test_mypy_gate.py -v`) to `.github/workflows/lint.yml`, mirrored those steps into `.github/workflows/derived-artifacts.yml`'s `preflight` job, and registered `gate-typecheck` in `Tests/CI/test_self_hosted_runner_routing.py::ROUTES`.

### Files Modified / Created
- `backlog/decisions/429-static-typecheck-gate.md`
- `Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md`
- `Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md`
- `pyproject.toml`
- `Tests/lint/mypy_gate.py`
- `Tests/lint/mypy_baseline.tsv`
- `Tests/lint/test_mypy_gate.py`
- `scripts/preflight.sh`
- `.github/workflows/lint.yml`
- `.github/workflows/derived-artifacts.yml`
- `Tests/CI/test_self_hosted_runner_routing.py`
- `Tests/CI/test_derived_artifacts_workflow.py`
- `Tests/CI/test_tiered_ci.py`
- `backlog/tasks/task-45706 - Add-ratcheted-static-type-checking-gate-to-CI.md`

### Verification Summary
- `.venv/bin/python Tests/lint/mypy_gate.py`: passed (`MYPY RATCHET OK -- 1037 findings across 301 (file, code) pairs, all at or under baseline`).
- `.venv/bin/python -m unittest Tests/lint/test_mypy_gate.py -v`: 11 tests passed.
- `.venv/bin/pytest --noconftest -o addopts="" Tests/CI/test_self_hosted_runner_routing.py Tests/CI/test_derived_artifacts_workflow.py Tests/CI/test_tiered_ci.py Tests/Packaging/test_python_runtime_floor.py -q`: all passed.
- `.venv/bin/python scripts/check_adr_numbers.py` & `scripts/check_backlog_task_files.py --tasks-dir backlog/tasks`: passed.
<!-- SECTION:NOTES:END -->
