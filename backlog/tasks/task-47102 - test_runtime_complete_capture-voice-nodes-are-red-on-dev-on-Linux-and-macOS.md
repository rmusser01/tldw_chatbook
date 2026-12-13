---
id: TASK-47102
title: test_runtime_complete_capture voice nodes are red on dev on Linux and macOS
status: To Do
assignee: []
created_date: '2026-12-13 23:15'
labels:
  - dev-red
  - backup-recovery
  - testing
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two nodes of `Tests/Backup_Recovery/test_runtime_complete_capture.py` fail on dev:
- `test_known_constructor_selected_voice_root_requires_declaration`
- `test_actual_app_captures_voice_and_reference_bytes_before_packaging`

Both fail at an assertion inside their child script ("line 64, in main"):
- in GitHub CI (PR #4200's dev smoke, job 151278432665);
- in a CI-like Linux container with dev's product code;
- locally on macOS.

No PR lane runs the file, so the red is only seen when a PR's smoke selection samples it, as happened to #4200 (it changes `Tools/workspace_file_roots.py`). Those PRs then fail the required check for a cause they did not introduce. The file landed in b5251e9a6e (2026-09-16), the same commit as `Tests/DB/test_sqlite_source_pin_lifetime.py`, which TASK-45924 found red since landing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of each failure is named with evidence: the product changed on purpose (test drift) or a product defect
- [ ] #2 Drift is re-pinned to the shipped behaviour with a negative control, or the defect is fixed with a test that fails before the change; no assertion is weakened
- [ ] #3 Both nodes pass on macOS and in a CI-like Linux run, and lane entries for the file are proposed
<!-- AC:END -->
