---
id: TASK-45705
title: Harden Ruff lint gate with per-file ratchets, suppression cap, and preflight wiring
status: In Progress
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
- [ ] #1 ADR-355 is amended (or superseded) to record the per-file ratchet policy, inline suppression ceiling, and `RUF100` enforcement before implementation begins.
- [ ] #2 The Ruff ratchet tracks debt per file and rule so introducing a new baselined finding in any file fails CI even if another file removes an existing finding of the same rule, while removing debt never fails.
- [ ] #3 Unused inline `# noqa` directives (`RUF100`) are enforced with a zero-growth ratchet or clean zero policy in CI, and existing inline suppressions (`# noqa`, `# type: ignore`, `# pragma: no cover`) are pinned by a shrink-only baseline that rejects any net increase or unreasoned new directive.
- [ ] #4 `scripts/preflight.sh` runs the Ruff gate, suppression ratchet, and `Tests/Architecture/test_layer_direction.py` locally and exits non-zero when any of them fails, while CI (`.github/workflows/lint.yml`) runs the same checks under the pinned Ruff version.
- [ ] #5 Unit tests verify the gate fails on a newly added finding in a touched file, fails on a newly added inline suppression, and passes when debt shrinks.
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
