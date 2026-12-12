---
id: TASK-46308
title: Decide whether dev PRs that change Notes sync or the MCP permission store should run their real tests
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - ci
  - tests
  - notes-sync
  - mcp
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
This is a tier-policy question for the owner (ADR-366). A light-tier dev PR that changes either module below runs none of the tests that drive it for real. The two causes are different.

**Notes sync: no per-PR lane at all for some files.** On origin/dev 87e7233194, `scripts/ci/tier_policy.select_changes` gives a changed product module the tests in `SUBSYSTEM_TESTS` (line 60-97). It samples importers only for modules with at most `IMPORTER_CAP` (8, line 124) of them, and `notes_sync_executor.py` has 24 importing test files. `select_changes([("M", "tldw_chatbook/Notes/notes_sync_executor.py")])` returns 6 targets: the Ctrl+S binding contract, the Console approval-scope journeys, the MCP approval-timeout policy, `test_notes_library_unit.py`, `test_notes_sync_models.py` and the smoke test. None of them drives the executor.
- Six executor test files run on the "PR Fast Lane (admission-sensitive)" job (`.github/workflows/derived-artifacts.yml:648-654`): tail_edit, delete_restore_signal, crlf_single_line, source_moved_settle, watcher_after_heal and resave_window. That job runs only when the tier is full (line 594).
- `Tests/Notes/test_notes_sync_unlanded_write_recovery.py` (from PR #4117, TASK-34794) is on no lane. Only release qualification (PRs into main, line 337-341) or a change to the test file itself runs it.

**MCP permission store: full tier only, and part of it nowhere.** `select_changes([("M", "tldw_chatbook/MCP/permission_store.py")])` returns 5 targets: the Ctrl+S contract, the approval-scope journeys, the approval-timeout policy, `Tests/UI/test_approval_details_privacy.py` and smoke. It reports running 1 of 4 UI-gate files.
- `Tests/Chat/test_native_v2_mcp_events.py` needs the managed Darwin runtime and skips on Linux. It runs only in the full-tier "Managed plugin recovery UI" job on macOS (line 1304-1365, which requires zero skips).
- `Tests/MCP/test_permission_store_read_errors.py` (7 tests; 6 make the file unreadable with chmod 000) and `Tests/MCP/test_permission_store.py` are on no lane, full tier included. The chmod tests skip only for root; on Windows `chmod` does not deny reads, so they would fail on a Windows runner as written.

A gap is not by itself a reason to spend CI minutes. Adding a lane or a `SUBSYSTEM_TESTS` row costs every PR that touches these modules. What it would have caught should be measured first: for example, changes to these modules that merged green and later broke one of these tests.

Related: TASK-45217 (UI-gate importer sampling) and TASK-42626.

Source: local review of PR #4117 (TASK-34794), 2026-12-12, and the same day's review of the MCP permission-store tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each module, the harm a per-PR run would have prevented (regressions in the history that one of these tests caught late, or none found) and the added CI cost are measured and recorded
- [ ] #2 The owner's decision for each module is recorded: a `SUBSYSTEM_TESTS` row, importer sampling, a lane, or leave as is
- [ ] #3 If a decided change lands, `select_changes` for a change to that module returns the chosen tests, and a tier-policy test pins it
- [ ] #4 If the read-error tests get a lane, they pass or skip correctly on every OS that lane runs on
<!-- AC:END -->
