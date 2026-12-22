---
id: TASK-48342
title: Refuse a CalDAV rollback remap when the original calendar has uncheckpointed WAL rows
status: Done
assignee:
- '@claude'
created_date: 2026-12-22 11:30
updated_date: 2026-12-22 11:30
labels:
- backup
- calendar
- data-safety
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A replacement rollback that must move a CalDAV credential to a new keyring slot reads the original calendar database without its write-ahead log. After a crash, or a quit that left the store open, the last committed rows can be in that log only. The rollback then judges, and copies, an outdated database, and later restores the log over the copy. Rollback must notice this state and stop before changing anything.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A rollback that needs a CalDAV credential remap is refused with `credential_sidecar_unprocessed` when SQLite could replay a non-empty WAL over the original calendar, before any keyring or live-file change and before the remap is journaled.
- [x] #2 An empty WAL does not cause a refusal, and neither does a WAL when no remap is needed.
- [x] #3 The state is reproduced through `replace` and `recover_replacement`, with the WAL retained as the product retains it.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace whether replacement checkpoints or closes the calendar before the reference mapping runs.
2. Reproduce uncheckpointed rows through the real replacement and rollback path.
3. Add the smallest check that fails closed at the reference mapping.

ADR required: no
ADR path: N/A
Reason: One extra refusal inside the existing rollback contract; no change to storage, records or authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The stale read is real.** `replace()` never checkpoints. It inventories `-wal` and `-shm` and retires them as separate artifacts, so rows left in the WAL reach the rollback intact. `_verify_caldav_archive_identity` then opens the original with `immutable=1`, which ignores the WAL. Through the real path:

- An identity change held only in the WAL was refused as `rollback_credential_scope_changed`, although nothing had changed.
- Any other account change held only in the WAL passed the comparison.

**Why the existing sidecar check was not enough.** Each retired file is stored as `sha256(logical_id)`, so a retained database never has its WAL beside it and `_has_sqlite_sidecars(leaf)` would always pass. `_has_replayable_wal` looks the WAL up by its original path in the prepared artifacts, and beside the live path. It ignores an empty WAL, which `_has_sqlite_sidecars` would have refused.

**Changed after review.** The first version missed a WAL that appears beside the published replacement while the operation is pending: SQLite replays it over the original that rollback puts back. The live path is now checked too. The helper was renamed from `_has_uncheckpointed_wal`, because SQLite also replays a WAL that was already checkpointed; the test covers that. `Docs/Backup-and-Recovery.md` now says what to do when rollback refuses, including when **Finish recovery** refuses too: it rechecks the old password entry if the backup includes that password, which is older than this change.

**What accepting it would do.** On `dev` a separate defect currently stops every CalDAV remap in a real rollback one step later: `_rewrite_caldav_db_refs` uses ordinary private-file admission, which refuses inside a held maintenance session. With only that gate lifted in a throwaway experiment, the rollback recorded `rolled_back`, but the restored WAL replayed over the remapped row and the account pointed back at the old keyring slot, which by then held another secret. That defect is not fixed here.

**Trade-off.** The refusal leaves the operation pending, as before. Folding the WAL into the remapped copy would let such a rollback complete, and is not attempted here.

**Files.** `tldw_chatbook/Backup_Recovery/rollback_credentials.py`; `Tests/Backup_Recovery/test_rollback_credentials.py`; `Tests/Backup_Recovery/test_held_sqlite_rollback.py` (the shared fixture can now place a file in its own folder); `Docs/Backup-and-Recovery.md`.
<!-- SECTION:NOTES:END -->
