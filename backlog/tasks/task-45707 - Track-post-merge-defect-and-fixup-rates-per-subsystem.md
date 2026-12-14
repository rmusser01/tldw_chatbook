---
id: TASK-45707
title: Track post-merge defect and fixup rates per subsystem
status: To Do
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - ci
  - metrics
  - harness
dependencies: []
references:
  - scripts/measure_required_runs_per_merge.py
  - scripts/measure_sync_merge_conflicts.py
  - Docs/Architecture/layer-map.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Existing repository measurement scripts track merge-queue efficiency (required runs per merge and sync conflicts), but there is no repeatable measurement of post-merge quality outcomes — reverts, immediate follow-up fixups, and regression tasks broken down by subsystem. Without measuring where defects escape CI, investments in new lint rules, typechecks, and architecture guards rely on guesswork rather than observed failure hotspots.

Add a stdlib-only reporting script that analyzes git history and backlog defect records over a configurable window to report revert/fixup rates and defect escapes by subsystem, helping prioritize future harness hardening.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A stdlib-only CLI script under `scripts/` computes post-merge revert counts, short-window follow-up fixup commits, and defect-escape rates grouped by top-level subsystem over a configurable commit range or date window.
- [ ] #2 Output supports both human-readable summary tables (ranked by escape rate and volume) and machine-readable JSON so trends can be compared across time windows.
- [ ] #3 The script runs offline against local git history with no third-party dependencies or network calls, and handles empty windows or clean ranges without error.
- [ ] #4 Unit tests on synthetic git histories verify revert detection, fixup attribution by subsystem, window filtering, and JSON schema stability.
<!-- AC:END -->
