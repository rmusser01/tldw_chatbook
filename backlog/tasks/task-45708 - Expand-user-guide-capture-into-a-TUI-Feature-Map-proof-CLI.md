---
id: TASK-45708
title: Expand user-guide capture into a TUI Feature Map proof CLI
status: In Progress
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - ui
  - testing
  - verification
  - harness
dependencies: []
references:
  - Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md
  - scripts/capture_user_guide.py
  - backlog/docs/lessons-textual-ui-verification.md
  - Docs/Architecture/app-shell.md
  - Docs/Architecture/web-server.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mounted UI tests built on the synthetic app factory (`Tests/UI/app_factory._build_test_app`) have repeatedly stayed green while real `TldwCli` flows stalled or behaved differently. `scripts/capture_user_guide.py` already demonstrates isolated real-app execution and SVG capture, but covers only four user-guide targets, and the test suite currently has no visual snapshot checks.

Generalize real-app verification into a shared **Feature Map** CLI that maps every major shell destination and core user journey to a one-command real-`TldwCli` driver emitting deterministic visual (SVG + plain text) and structured UI-state proof artifacts, paired with targeted layout regression checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A documented Feature Map registry and CLI runner executes named real-`TldwCli` user journeys on isolated temporary profiles (loopback-only, real-profile guard active) covering all primary shell destinations (Console, Library, Personas, Settings/Tools & MCP, Watchlists, Study, and Plugins).
- [ ] #2 Each journey outputs reproducible proof artifacts: a clean SVG frame, a plain-text screen capture, a structured summary of focused/disabled controls and active route, and journey-specific state/DB assertions.
- [ ] #3 Existing `scripts/capture_user_guide.py` targets remain functional (or delegate cleanly to the shared Feature Map engine) without breaking User Guide asset generation.
- [ ] #4 At least one deterministic visual/layout regression test suite pins core screen layouts against unintended visual regressions and runs cleanly in headless CI.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A
Reason: Reusable verification CLI and headless UI regression harness built on existing Textual/Rich dependencies and scripts/capture_user_guide.py's isolation boundary; no runtime, schema, or external dependency changes.
```

See [Docs/superpowers/plans/2026-12-14-tui-feature-map-proof.md](../../Docs/superpowers/plans/2026-12-14-tui-feature-map-proof.md) and [Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md](../../Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md):
1. Extract shared real-`TldwCli` isolation, dual SVG+text capture, state/landmark inspection, and visual invariant checks into `scripts/feature_map_runtime.py`; delegate `scripts/capture_user_guide.py` cleanly while preserving all public exports; add fast unit tests in `Tests/UI/test_feature_map_proof.py`.
2. Add declarative 10-journey Feature Map registry and isolated child-process proof CLI (`scripts/feature_map.py`) plus registry/CLI unit tests.
3. Add parametrized `@pytest.mark.ui` real-`TldwCli` headless layout regression tests covering all 8 core shell destinations, verify live, and close out `TASK-45708`.
