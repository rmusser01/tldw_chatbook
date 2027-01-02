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
- **ADR-355 amended (`backlog/decisions/355-ruff-lint-gate.md`)**: Recorded per-file Ruff ratchets, `BLE001` and `RUF100` selection + `external` non-selected rule codes (`E402`, `E721`, `E731`, `PLC0414`, `PLC0415`, `S110`, `S112`, `SLF001`, `TRY004`), inline suppression baseline policy with the sanctioned reasoned `# noqa: BLE001 - <why>` broad-except escape hatch, canonical `__all__` re-export guidance, and CI/preflight wiring.
- **Per-file Ruff ratchet**: `Tests/lint/ruff_gate.py` reads `[tool.ruff.lint] select` via `tomllib` and compares per-`(file, rule)` counts against `Tests/lint/ruff_baseline.tsv` (replacing `Tests/lint/ruff_baseline.txt`; 5,805 findings across 1,303 `(file, rule)` pairs under `ruff 0.16.6` on `dev` `6527c65bef`). `F`-class rules and `invalid-syntax` are strictly forbidden from the baseline and fail immediately; shrink (`current <= allowed`) passes and prints improvements; `--update-baseline` checks the pinned Ruff version unless `--allow-version-change` is passed.
- **Inline suppression ratchet**: Stdlib `tokenize`-based `Tests/lint/suppression_gate.py` tracks per-`(file, kind)` counts (`file_noqa`, `noqa`, `type_ignore`, `pragma_no_cover`) against `Tests/lint/suppression_baseline.tsv` (1,440 suppressions across 549 `(file, kind)` pairs on `dev` `6527c65bef`), rejects bare `# noqa` directives unconditionally, and exempts single reasoned broad-except directives (`# noqa: BLE001 - <why>`, optionally paired with `S110`/`S112`).
- **Preflight & CI wiring**: Added stdlib `main()` CLI to `Tests/Architecture/test_layer_direction.py`, wired graceful `ruff_gate.py` (skip with install hint when `ruff` is missing unless `PREFLIGHT_REQUIRE_RUFF=1`, matching `mypy_gate.py`) plus unconditional stdlib `suppression_gate.py` and `test_layer_direction.py` into `scripts/preflight.sh`, updated `.github/workflows/lint.yml` + `.github/workflows/derived-artifacts.yml` `preflight` parity, and registered `gate-suppressions` in `Tests/CI/test_self_hosted_runner_routing.py`.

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
- `.github/workflows/derived-artifacts.yml`
- `Tests/CI/test_self_hosted_runner_routing.py`
- `backlog/tasks/task-45705 - Harden-Ruff-lint-gate-with-per-file-ratchets,-suppression-cap,-and-preflight-wiring.md`

### Verification Summary (2026-12-22 pre-un-draft prep on `dev` `6527c65bef`)
- `.venv/bin/python Tests/lint/ruff_gate.py`: passed (`5,805` findings across `1,303` `(file, rule)` pairs).
- `.venv/bin/python Tests/lint/suppression_gate.py`: passed (`1,440` suppressions across `549` `(file, kind)` pairs).
- `.venv/bin/python Tests/Architecture/test_layer_direction.py`: passed (`4` static checks).
- `.venv/bin/python -m unittest Tests/lint/test_lint_gates.py -v`: `17/17` passed.
- `.venv/bin/python -m pytest --noconftest -o addopts="" Tests/CI/test_self_hosted_runner_routing.py Tests/CI/test_derived_artifacts_workflow.py Tests/Packaging/test_python_runtime_floor.py Tests/CI/test_tiered_ci.py::test_required_preflight_runs_the_same_pinned_lint_rules -q`: all passed.
- Note: PR #4208 remains in **Draft** until the open PR burn-down completes; regenerate `ruff_baseline.tsv` and `suppression_baseline.tsv` once more against `dev` immediately before un-drafting.
<!-- SECTION:NOTES:END -->
