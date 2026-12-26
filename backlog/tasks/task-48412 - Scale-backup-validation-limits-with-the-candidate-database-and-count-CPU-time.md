---
id: TASK-48412
title: Scale backup validation limits with the candidate database and count CPU time
status: Done
created_date: 2026-12-22 23:35
updated_date: 2026-12-23 05:25
labels:
- backup-recovery
- bug
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restoring a valid Watchlists (Subscriptions) database fails with `sqlite_resource_limit` once it holds enough articles, because every SQLite step of one validation shares a fixed budget however large the file is. A backup made before a schema upgrade is scanned several times and fails much earlier. The fixed 30-second limit counts wall-clock time, so a small valid database is also refused on a heavily loaded machine. A backup that cannot be restored is data loss, so the limits must follow the size of the file while a hostile file is still refused in bounded time. The same limits guard every other database in a backup. ADR required: no. Reason: ADR-126 requires SQL execution budgets before and during staged migration; this changes their size, not that rule.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A valid Subscriptions database above the measured refusal threshold validates and passes the restore relocation step, both at the current schema version and when it needs an upgrade
- [x] #2 The work allowed for a candidate is a fixed amount plus a fixed rate per byte of that candidate, and a query that exceeds it is stopped
- [x] #3 Time the validating thread spends waiting for a processor does not count against the time limit, and processor time it uses does
- [x] #4 Cancelling a validation still stops it and reports cancelled
- [x] #5 Existing hostile-input and validation tests pass, and no restore test fails that passes on dev
- [x] #6 A rollback journal or WAL file supplied beside a restore candidate is refused and cannot delete or change any file
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure steps and processor time per article, per scan and per byte, and find the real refusal thresholds on dev
2. Write failing tests just above both thresholds, for the size-scaled allowance and for the time limit
3. Scale the step budget and time limit with the size SQLite reports for the candidate, and give each check its own step allowance
4. Count the validating thread's processor time instead of wall-clock time
5. Run the validation, restore and sandbox suites and preflight
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The limits live in `Backup_Recovery/sqlite_validation.py` and guard every candidate database, so the fix is there; the Subscriptions adapter in `DB/recovery_operations.py` picks it up unchanged.

- **Measured on dev.** One restore scan costs about 110 SQLite steps per article. The fixed 5,000,000-step budget therefore refused a current-schema Watchlists file above about 45,400 articles, and one needing an upgrade, which is scanned three times, above about 15,100. The backup's own read-only check costs about half as much, so a backup of such a file succeeded and only its restore failed.
- **Step budget.** The allowance is the old 5,000,000 plus 8 steps per byte of the candidate. The densest shapes measured needed 2.6 steps per byte for one scan. The size is `page_count * page_size`, capped at the bytes on disk when a WAL is present. SQLite rejects a header that claims more pages than the file holds, but it believes any size recorded in a WAL.
- **Sidecar files.** Review found that a rollback journal beside a candidate opened for writing makes SQLite stretch the candidate, and delete any other file the journal names. This was possible before this change. A writable open now refuses a `-journal`, and a restore candidate also refuses a `-wal`; both report `sqlite_sidecar_unsupported`. An empty one is allowed, because staging reads a shared WAL-mode ChaChaNotes file between validations and that leaves an empty WAL. A detached source may still bring its own WAL, which is checked first.
- **Upgrades.** Each check starts with a fresh step allowance, because every upgrade step scans the whole file again. The time limit still covers the whole validation.
- **Time limit.** It counts the validating thread's processor time instead of wall-clock time, at 30 seconds plus 1 microsecond per byte. An empty database took 1.6 s of processor time but 19.9 s of wall time on a loaded machine. Cancellation is still checked in every progress callback.
- **Changed test.** `test_sql_progress_budget_interrupts` now also zeroes the per-byte rate, because zeroing only the constant no longer gives an empty budget. The restored-lineage test in `Tests/Subscriptions/test_source_authority_boundary.py` and the custom-view case in `test_canvas_recovery_validation.py` left their own connection open, so a live WAL sat beside the candidate; they now close it.

Trade-off: a hostile file is refused in time proportional to its size, so a very large hostile file may run longer than 30 seconds before it is refused. A valid file padded with empty pages also buys a larger allowance, at 1 second of processor time per megabyte on disk. Wall time is no longer bounded, because waiting does not count; cancelling still works.

Verified before the merge with dev: all 109 tests in the validation file, the size and inventory ratchets, preflight, and a real backup, archive, isolated restore and reopen of a 47,000-article profile, which fails on dev with `sqlite_resource_limit`. A nightly CI run on the branch passed 1,136 tests in the backup owner suites and failed 3. Every test that failed there or in the local caller and restore runs also failed on dev.

Brought up to dev at 344aeac73f, and later rebased onto newer dev. By 344aeac73f the Console mobile work had moved the candidate-opening code from `DB/private_sqlite.py` into `sqlite_validation._open_recovery_validation`. The `-journal` refusal moved with it, so `private_sqlite.py` is no longer changed here. `Tests/DB/test_private_sqlite_inventory.py` pins that function's text and a fingerprint of `_validate_candidate`; both pins now include the two sidecar refusals. On the combined code the validation file (113 tests), the inventory file (149) and preflight pass. Three mobile preview tests (`test_mobile_plan_manifest.py`, `test_mobile_content_memory.py`) forced the old constant and wall clock; they now use the connection's own `step_limit` and processor time, as does a diagnostic in `test_mobile_builtin_preservation.py`. Every other failure in the 130 related test files also fails on dev at 344aeac73f, or passes when rerun.

Modified: `tldw_chatbook/Backup_Recovery/sqlite_validation.py`, `Tests/Backup_Recovery/test_sqlite_validation.py`, `Tests/DB/test_private_sqlite_inventory.py`, `Tests/Backup_Recovery/test_canvas_recovery_validation.py`, `Tests/Subscriptions/test_source_authority_boundary.py`, `Tests/Backup_Recovery/test_mobile_plan_manifest.py`, `Tests/Backup_Recovery/test_mobile_content_memory.py`, `Tests/Backup_Recovery/test_mobile_builtin_preservation.py`, `backlog/docs/sqlite-private-owner-inventory.md`.
<!-- SECTION:NOTES:END -->
