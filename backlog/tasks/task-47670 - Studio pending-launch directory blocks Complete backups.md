---
id: TASK-47670
title: Studio pending-launch directory blocks Complete backups
status: To Do
assignee: []
created_date: '2026-12-17 16:04'
labels:
  - backup-recovery
  - library
  - bug
dependencies: []
priority: medium
references:
  - tldw_chatbook/Widgets/Library/studio_pending.py
  - tldw_chatbook/Backup_Recovery/inventory.py
  - tldw_chatbook/Backup_Recovery/capture.py
  - tldw_chatbook/Backup_Recovery/capture_service.py
  - tldw_chatbook/Backup_Recovery/restore_plan.py
  - Tests/Architecture/test_backup_owner_inventory.py
  - Tests/Backup_Recovery/test_workflow_census.py
  - backlog/docs/backup-recovery-owner-inventory.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4244 added the Studio pending-launch store (`PendingStore`). It keeps a private receipt, `<user data>/studio-pending/<sha256>.json`, holding the approved request, the idempotency key and the server's `optimization_id`. Next to it, `_writer` creates a `.lock`. `clear` removes only the receipt, never the lock or the directory, so after the first Studio launch `studio-pending/` stays in the profile for good.

No backup participant, inventory container or exclusion declares that directory. Reading the code (the same pattern `Tests/Backup_Recovery/test_workflow_census.py` pins), the effect is:
- `inventory._unknown_children` lists it as `…:unknown:studio-pending` under the profile's user-data root.
- `classify_entries` then marks the inventory incomplete (`unsupported_owner`).
- `capture.py` marks such a capture `partial`, so Create cannot make a Complete backup:
  - Without the partial acknowledgement it raises `CaptureReviewRequired` (`capture.py`, `capture_service.py`).
  - With it, the archive is written Partial and omits `studio-pending/`, and a whole-profile Replace restore of that archive is then refused (`partial_replacement`, `restore_plan.py`).

The expected result: after any Studio launch, that profile can no longer get a Complete backup. This was found by reading the code during the review of #4265 (closed as a duplicate of #4263), not by running a backup. It exists on dev since #4244. #4263, which only adds the store's `read`/`save` census rows, does not fix it.

A related gap: the census vocabulary (`PRODUCER_CALLS`) lists neither `open_private_lock_stream` nor `unlink_private_file`, so the store's lock file and its `clear` have no reviewed rows.
- `studio_pending.py` is the only direct call site of `open_private_lock_stream`; `config.py` and `Agents/hook_permissions.py` pass it as a lock opener.
- `unlink_private_file` is also called from `Plugins/acquisition.py`, `Research_Workspace/paste_staging.py` and `Library/collections_offline_store.py`, so adding it to the vocabulary widens the census beyond this store.

Whether a backup should capture the receipt is the owner's call. Losing it loses the idempotency key, and a relaunch can then create a second charged job; the launch dialog already warns about that.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A reproduction with a real profile after a Studio launch shows the backup preview listing `studio-pending` as an unknown-owner item, and Create without the partial acknowledgement being refused.
- [ ] #2 After a Studio launch, with a receipt present and again after it is cleared (only the `.lock` left), a Complete backup of the profile succeeds. The receipt is either captured, with a restore round-trip, or excluded by a recorded owner decision that states the idempotency-key loss on restore.
- [ ] #3 The store's lock-file creation and its receipt removal have reviewed census rows, or the census records why they are boundaries; the task records whether the other `unlink_private_file` callers are in scope.
<!-- AC:END -->
