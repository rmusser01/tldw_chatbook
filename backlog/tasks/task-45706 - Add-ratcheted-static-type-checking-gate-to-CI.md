---
id: TASK-45706
title: Add ratcheted static type-checking gate to CI
status: In Progress
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - typing
  - ci
  - architecture
  - harness
dependencies: []
references:
  - backlog/decisions/385-static-typecheck-gate.md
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
- [ ] #1 A new ADR records the chosen static typechecker, version-pinning strategy, initial strict-layer scope, and baseline/ratchet rules before implementation begins.
- [ ] #2 `.github/workflows/lint.yml` runs the pinned typechecker on pull requests and `dev` pushes over the agreed initial packages (`kernel`, `DB/`, `app_services.py`, and `Agents/` core contracts) and fails on any new type error beyond a checked-in shrink-only baseline.
- [ ] #3 `scripts/preflight.sh` (or an explicit fast local check command documented alongside it) runs the same typecheck gate locally with matching version/config semantics.
- [ ] #4 Targeted tests verify that introducing a deliberate type error in a gated module fails the gate while shrinking baseline debt passes and reports the improvement.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: yes
ADR path: backlog/decisions/385-static-typecheck-gate.md
Reason: Introduces pinned mypy==2.3.0 static type-checking in CI and preflight, --no-site-packages + --platform linux determinism rules, layer-ordered scope progression, and per-file ratcheting.
```

See [Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md](../../Docs/superpowers/plans/2026-12-14-static-typecheck-gate.md) and [Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md](../../Docs/superpowers/specs/2026-12-14-static-typecheck-gate-design.md):
1. Configure `[tool.mypy]` (`platform = "linux"`, `no_site_packages = true`, canonical `files = [...]`), implement `Tests/lint/mypy_gate.py`, generate `Tests/lint/mypy_baseline.tsv`, and add `Tests/lint/test_mypy_gate.py` (TDD).
2. Wire `mypy_gate.py` into `scripts/preflight.sh` after `test_layer_direction.py` and verify preflight/floor contracts.
3. Add `gate-typecheck` to `.github/workflows/lint.yml`, register it in `Tests/CI/test_self_hosted_runner_routing.py`, run targeted verification, and close out `TASK-45706`.
