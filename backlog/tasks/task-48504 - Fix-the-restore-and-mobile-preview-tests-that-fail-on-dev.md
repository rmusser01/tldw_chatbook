---
id: TASK-48504
title: Fix the restore and mobile-preview tests that fail on dev
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 17:00
updated_date: 2026-12-24 17:00
labels:
- backup
- mobile
- tests
priority: high
references:
- tldw_chatbook/Agents/recovery.py
- tldw_chatbook/Backup_Recovery/capture_service.py
- Tests/Backup_Recovery
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A set of backup, restore and mobile-history tests fails on a clean checkout of `dev`. They run only in the nightly CI or not at all, so merges did not show it. Each one needs a decision: the test is out of date, or the app is wrong. ADR required: no. Reason: four bug fixes inside existing behaviour (ADR-244), the rest is tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The module function `preview_mobile_consolidation` accepts a source folder that is not named after the user
- [x] #2 A mobile rollback pays the same read price per registered folder as an ordinary capture
- [x] #3 A profile below a shared sticky folder such as `/tmp` starts after a mobile rollback
- [x] #4 The price of hashing the sealed archive does not grow with its size
- [x] #5 Every listed test passes with `umask 077`, or has a written cause and a backlog task
- [x] #6 No assertion is loosened without a stated reason
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each listed failure on current `dev`
2. Find the commit or limit behind each one and decide test or app
3. Fix, then rerun with and without PR 4355, which changes the validation time limit
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Four app faults are fixed. The first one is in a module function that only tests call today; the shipped callers pass a real config, for which old and new code give the same folder. The rest were out-of-date tests or time limits. One needs a larger change and is recorded as TASK-48474. The repairs of five slow test files are written but left to TASK-48754: with them the PR tier needed more than its 40 minutes per job.

**App**

- `Agents/recovery.py`: the preview rebuilt the `.local-command-runs` folder from the sanitized user name, so a source folder with another name gave `mobile_missing_file_dependency`. It now uses the folder of the reviewed stores.
- `capture_service._capture_names`: with absent databases in scope, which only the mobile rollback uses with an allowance, each registered folder cost eight times the ordinary price for the same work. Eight paths and eight folders used up all 16 MiB.
- `mobile_restored_observer._physical`: the check after a rollback pinned every parent folder, which is refused for shared sticky ones. It now compares the same `lstat` facts the record was made from. The direct parent still gets the full safety walk, which covers every folder above it, and is now also compared with its own record.
- `archive_reader._hash`: each 64 KB cost 512 bytes of the allowance although one buffer is reused, and each reference hashes the archive four times. A file that grows during the hash now stops at its recorded size.

**Tests that were out of date**

- `test_native_credential_runner.py`, `test_native_credential_recovery.py`: `acquire` became a wrapper around `_acquire_with_manifest`, and the file helpers got two arguments.
- `test_mobile_content_memory.py`: 610 to 613 and 582 to 585 columns, for three columns that 40dc6c053a added.
- `test_mobile_builtin_preservation.py`: counted one failed operation twice since TASK-43700.
- `test_chachanotes_v87_...py`, `test_research_chat_details.py`: fixed schema numbers. The first one now breaks the last real step of the upgrade.
- `test_mobile_captured_authority_custody.py`: its nested pytest used `--no-cov`, an unknown option where pytest-cov is not installed. The flag did nothing. Two more files do the same (TASK-48753).

**Time limits that only stop a hang, raised**

- Two waits in `test_native_credential_runner.py` 5 to 120 s.
- Eight slow test functions carry a pytest limit of 600 s. They need 100 to 165 s on a normal CI machine and the PR tier stops a test at 180 s. One of them was stopped on a machine that ran 1.5 times slower, while it was still reading the journal in its last step.

**Known limits**

- `test_public_capture_includes_legacy_mobile_and_referenced_artifact` still fails with `mixed_owner_schema_versions` (TASK-48474).
- Still failing until TASK-48754: the listed tests in `test_mobile_history_files.py`, `test_mobile_content_settings.py`, `test_mobile_empty_history.py`, `test_mobile_consolidation_admission.py` and `test_mobile_live_completion.py`. The causes are recorded there.
- Without PR 4355 (TASK-48412) the slow tests can stop with `sqlite_resource_limit`, a fixed 30 seconds of wall-clock time. The native lineage, captured authority, built-in package, empty history, geometry and captured content tests were verified with that PR merged into a scratch copy.
- The geometry test passes from a short pytest folder. The allowance is still tight for long paths (TASK-48534).
- `test_research_quick_note_sync.py` was already fixed by PR 4356.
- `test_mobile_served_console_browser.py` refuses Linux's shared `/tmp`, so most of the file fails on Linux in every tier. The PR tier does not install Playwright either (TASK-48752).
- The slow rollback, lineage and geometry tests were run with `--timeout=3400`: 11 to 30 minutes each on this overloaded Mac. The default 300 s is not enough there. The 600 s limits override that option, so held preview (2427 s) and safety source (3012 s) would now stop on such a machine.
- `test_full_discovered_target_...` was not on the list and also fails on `dev` (TASK-48535).
<!-- SECTION:NOTES:END -->
