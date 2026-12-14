---
id: TASK-45707
title: Track post-merge defect and fixup rates per subsystem
status: Done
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
- [x] #1 A stdlib-only CLI script under `scripts/` computes post-merge revert counts, short-window follow-up fixup commits, and defect-escape rates grouped by top-level subsystem over a configurable commit range or date window.
- [x] #2 Output supports both human-readable summary tables (ranked by escape rate and volume) and machine-readable JSON so trends can be compared across time windows.
- [x] #3 The script runs offline against local git history with no third-party dependencies or network calls, and handles empty windows or clean ranges without error.
- [x] #4 Unit tests on synthetic git histories verify revert detection, fixup attribution by subsystem, window filtering, and JSON schema stability.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A
Reason: Standalone offline git-history measurement script under scripts/ with unit tests; no storage/schema, runtime boundary, CI contract, or dependency change.
```

1. Add TDD tests in `Tests/CI/test_measure_defect_escapes.py` using synthetic git repositories (reverts, PR merge-commit fix detection, per-subsystem short-window fixups, `--since` lookback buffer, empty windows, table & JSON schema v1 output, invalid CLI args).
2. Implement stdlib-only `scripts/measure_defect_escapes.py` scanning `git -c core.quotepath=false log -m --first-parent --no-renames --name-only` with delimiter-safe parsing and per-subsystem ranking.
3. Verify tests, Ruff check, live smoke run against `dev`, and `scripts/check_backlog_task_files.py`, then close out `TASK-45707`.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **ADR check:** No ADR required (standalone offline measurement CLI under `scripts/` with unit tests; no storage/schema, runtime boundary, CI contract, or dependency change).
- **Files added/modified:**
  - Created `scripts/measure_defect_escapes.py` (100% stdlib, offline local git; scans `git -c core.quotepath=false log -m --first-parent --no-renames --name-only` with `%x1e`/`%x1f` separators, classifies reverts and conventional/branch fixes across both subject and GitHub PR-title first body line, attributes `short_window_fixups` per subsystem with a `--followup-days` lookback buffer for `--since`, and outputs ranked `table` or `schema_version: 1` `json`).
  - Created `Tests/CI/test_measure_defect_escapes.py` (5 synthetic-git-repo unit tests verifying subsystem mapping, revert detection, per-subsystem short-window fixup attribution, `--since` lookback buffer, empty windows, table/JSON schema v1 output, and invalid CLI argument rejection).
- **Verification:**
  - `.venv/bin/python -m unittest Tests/CI/test_measure_defect_escapes.py -v` — 5/5 passed.
  - `.venv/bin/ruff check scripts/measure_defect_escapes.py Tests/CI/test_measure_defect_escapes.py` — 0 findings.
  - Live smoke against `dev` (`--ref dev --limit 100 --format table`): 72 product commits, 25 short-window fixups (`34.7%` escape rate; top volume hotspots `Chat` 16/35 and `UI` 10/39).
  - `.venv/bin/python scripts/check_backlog_task_files.py` — passed.
<!-- SECTION:NOTES:END -->
