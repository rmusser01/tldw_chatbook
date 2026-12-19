---
id: TASK-45705
title: Harden Ruff lint gate with per-file ratchets, suppression cap, and preflight wiring
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - lint
  - ci
  - architecture
  - harness
dependencies: []
references:
  - backlog/decisions/355-ruff-lint-gate.md
  - Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md
  - .github/workflows/lint.yml
  - Tests/lint/ruff_gate.py
  - Tests/lint/ruff_baseline.txt
  - scripts/preflight.sh
  - pyproject.toml
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The current Ruff gate enforces zero F-class findings and tracks remaining debt (B, ASYNC, PLE) as repo-wide per-rule totals. Because totals are global rather than per-file, fixing one baselined finding in one module silently permits introducing a new finding in another. At the same time, over 3,600 inline suppression directives (`# noqa`, `# type: ignore`, `# pragma: no cover`) have accumulated across `tldw_chatbook/` — over 2,400 of them `# noqa: BLE001` for a rule not even enabled in `pyproject.toml` — acting as unguarded escape hatches that coding agents replicate. Finally, local preflight does not run the Ruff gate or the layer-direction guard, so authors discover lint or boundary regressions only in CI.

Strengthen the deterministic static lint layer (amending ADR-355) so new debt cannot enter any file silently, inline suppressions can only shrink, unused `noqa` directives are rejected, and the local preflight script catches fast static failures in one command.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-355 is amended (or superseded) to record the per-file ratchet policy, inline suppression ceiling, and `RUF100` enforcement before implementation begins.
- [x] #2 The Ruff ratchet tracks debt per file and rule so introducing a new baselined finding in any file fails CI even if another file removes an existing finding of the same rule, while removing debt never fails.
- [x] #3 Unused inline `# noqa` directives (`RUF100`) are enforced with a zero-growth ratchet or clean zero policy in CI, and existing inline suppressions (`# noqa`, `# type: ignore`, `# pragma: no cover`) are pinned by a shrink-only baseline that rejects any net increase or unreasoned new directive.
- [x] #4 `scripts/preflight.sh` runs the Ruff gate, suppression ratchet, and `Tests/Architecture/test_layer_direction.py` locally and exits non-zero when any of them fails, while CI (`.github/workflows/lint.yml`) runs the same checks under the pinned Ruff version.
- [x] #5 Unit tests verify the gate fails on a newly added finding in a touched file, fails on a newly added inline suppression, and passes when debt shrinks.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: yes
ADR path: backlog/decisions/355-ruff-lint-gate.md
Reason: Amends ADR-355 to adopt per-file Ruff ratchets, BLE001/RUF100 selection, an inline suppression baseline, canonical __all__ re-export guidance, and preflight/CI wiring.
```

See [Docs/superpowers/plans/2026-12-14-lint-suppression-hardening.md](../../Docs/superpowers/plans/2026-12-14-lint-suppression-hardening.md) and [Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md](../../Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md):
1. Upgrade `Tests/lint/ruff_gate.py` + `pyproject.toml` to per-file ratchets (`BLE001`, `RUF100`, hard zero-`F`), generate `Tests/lint/ruff_baseline.tsv`, delete `Tests/lint/ruff_baseline.txt`, and add `Tests/lint/test_lint_gates.py`.
2. Add stdlib `tokenize`-based `Tests/lint/suppression_gate.py`, generate `Tests/lint/suppression_baseline.tsv`, and add `TestSuppressionGate` unit tests.
3. Add stdlib `main()` CLI to `Tests/Architecture/test_layer_direction.py` + test, and wire all 3 static checks into `scripts/preflight.sh`.
4. Add `gate-suppressions` and self-tests to `.github/workflows/lint.yml`, update `Tests/CI/test_self_hosted_runner_routing.py`, run targeted verification, and close out `TASK-45705`.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Approach & Key Decisions (ADR-355 Amendment)
- **ADR-355 amended (`backlog/decisions/355-ruff-lint-gate.md`)**: Recorded per-file Ruff ratchets, `BLE001` and `RUF100` rule selection in `pyproject.toml`, inline suppression baseline policy, canonical `__all__` re-export guidance, and CI/preflight wiring.
- **Per-file Ruff ratchet**: `Tests/lint/ruff_gate.py` reads `[tool.ruff.lint] select` via `tomllib` and compares per-`(file, rule)` counts against `Tests/lint/ruff_baseline.tsv` (replacing `Tests/lint/ruff_baseline.txt`; 6,229 findings across 1,414 `(file, rule)` pairs under `ruff 0.16.6`). `F`-class rules are strictly forbidden from the baseline and fail immediately; shrink (`current <= allowed`) passes and prints improvements; `--update-baseline` checks the pinned Ruff version unless `--allow-version-change` is passed.
- **Inline suppression ratchet**: Stdlib `tokenize`-based `Tests/lint/suppression_gate.py` tracks per-`(file, kind)` counts (`file_noqa`, `noqa`, `type_ignore`, `pragma_no_cover`) against `Tests/lint/suppression_baseline.tsv` (3,619 suppressions across 933 `(file, kind)` pairs) and rejects bare `# noqa` directives unconditionally.
- **Preflight & CI wiring**: Added stdlib `main()` CLI to `Tests/Architecture/test_layer_direction.py`, wired `ruff_gate.py`, `suppression_gate.py`, and `test_layer_direction.py` into `scripts/preflight.sh` after the 13 derived-artifact checks, and updated `.github/workflows/lint.yml` with `Tests/lint/test_lint_gates.py` in `gate-ratchet` plus the stdlib-only `gate-suppressions` job (covered by `Tests/CI/test_self_hosted_runner_routing.py`).

### Files Modified / Added
- `backlog/decisions/355-ruff-lint-gate.md`
- `Docs/superpowers/specs/2026-12-14-lint-suppression-hardening-design.md`
- `Docs/superpowers/plans/2026-12-14-lint-suppression-hardening.md`
- `pyproject.toml`
- `Tests/lint/ruff_gate.py`, `Tests/lint/ruff_baseline.tsv` (deleted `Tests/lint/ruff_baseline.txt`)
- `Tests/lint/suppression_gate.py`, `Tests/lint/suppression_baseline.tsv`
- `Tests/lint/test_lint_gates.py`
- `Tests/Architecture/test_layer_direction.py`
- `scripts/preflight.sh`
- `.github/workflows/lint.yml`
- `Tests/CI/test_self_hosted_runner_routing.py`
- `backlog/tasks/task-45705 - Harden-Ruff-lint-gate-with-per-file-ratchets,-suppression-cap,-and-preflight-wiring.md`

### Verification Summary
- `.venv/bin/ruff check tldw_chatbook --select F --output-format concise`: passed (`ruff 0.16.6`, all checks passed).
- `.venv/bin/python Tests/lint/ruff_gate.py`: passed (6,229 findings across 1,414 pairs at or under baseline).
- `.venv/bin/python Tests/lint/suppression_gate.py`: passed (3,619 suppressions across 933 pairs at or under baseline).
- `.venv/bin/python Tests/Architecture/test_layer_direction.py`: passed (4 static checks passed).
- `.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v`: 13 tests passed.
- `.venv/bin/pytest --noconftest Tests/lint/test_lint_gates.py Tests/CI/test_self_hosted_runner_routing.py Tests/CI/test_derived_artifacts_workflow.py Tests/Packaging/test_python_runtime_floor.py -v`: 492 passed, 1 pre-existing unrelated failure in `Tests/Packaging/test_python_runtime_floor.py::test_ci_jobs_that_install_or_parse_chatbook_use_python_312` (`derived-artifacts` aggregator job in `.github/workflows/derived-artifacts.yml`).
- `.venv/bin/python scripts/check_backlog_task_files.py`: passed (all 6,737 task files readable).
<!-- SECTION:NOTES:END -->
