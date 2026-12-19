---
id: TASK-45709
title: Drain recurring prose lessons into harness defaults and pit-of-success APIs
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - testing
  - architecture
  - docs
  - harness
dependencies: []
references:
  - AGENTS.md
  - backlog/docs/lessons-testing-evidence.md
  - backlog/docs/lessons-live-verification.md
  - backlog/docs/lessons-textual.md
  - backlog/docs/lessons-textual-ui-verification.md
  - Tests/Architecture/
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prose lessons in `backlog/docs/lessons-*.md` have grown past 37,000 lines (`lessons-testing-evidence.md` alone exceeds 25,000 lines). Agents cannot load or reliably follow tens of thousands of lines of historical narratives, and many of those lessons describe recurring test-harness divergences or raw Textual footguns that should be eliminated mechanically rather than remembered in prose.

Audit the top recurring failure classes across the lessons docs and AST census guards, push high-frequency traps down into default test-harness behavior and safer `BaseAppScreen`/`app_services` primitives, and reorganize active lessons into a concise, actionable index backed by an archive for historical incident narratives.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The highest-frequency test-harness divergences documented in `lessons-testing-evidence.md` and `lessons-textual.md` (including aligning `run_test` with `asyncio.eager_task_factory` where appropriate and failing loud on stale config-source bindings) are fixed at the harness/API layer with regression tests.
- [ ] #2 At least two high-churn AST census footgun categories are simplified by introducing pit-of-success helpers in shared base classes or services and draining existing call sites where safe.
- [ ] #3 Active prose rules in `backlog/docs/lessons-*.md` are separated from historical incident archives so the active guidance loaded by contributors and agents stays concise, indexed by subsystem, and drops rules already enforced mechanically by CI.
- [ ] #4 `AGENTS.md` links to the reorganized active lessons index and all modified architecture/harness tests pass.
<!-- AC:END -->
