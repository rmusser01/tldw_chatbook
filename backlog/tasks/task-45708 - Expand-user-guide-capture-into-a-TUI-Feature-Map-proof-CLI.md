---
id: TASK-45708
title: Expand user-guide capture into a TUI Feature Map proof CLI
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - ui
  - testing
  - verification
  - harness
dependencies: []
references:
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
