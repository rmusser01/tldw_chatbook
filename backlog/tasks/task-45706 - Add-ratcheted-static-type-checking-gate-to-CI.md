---
id: TASK-45706
title: Add ratcheted static type-checking gate to CI
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - typing
  - ci
  - architecture
  - harness
dependencies: []
references:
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
