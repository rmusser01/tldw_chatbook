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
  - tldw_chatbook/Backup_Recovery/archive_writer.py
  - Tests/Architecture/test_backup_owner_inventory.py
  - backlog/docs/backup-recovery-owner-inventory.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4244 added the Studio pending-launch store (`PendingStore`). It keeps a private receipt, `<user data>/studio-pending/<sha256>.json`, holding the approved request, the idempotency key and the server's `optimization_id`, next to a `.lock` file that `_writer` creates and that `clear` never removes. So after the first Studio launch, the `studio-pending/` directory stays in the profile for good.

No backup participant declares that directory. Reading the code, the backup inventory then lists it as an unknown child of the profile root (`inventory._unknown_children`). An `unknown` owner makes `classify_entries` mark the inventory incomplete (`unsupported_owner`), and `archive_writer` refuses a coherent capture that is not complete (`incomplete_capture`).

The expected result: after any Studio launch, a Complete backup of that profile is refused. This was found by reading the code during the review of #4265 (a duplicate of #4263, closed), not by running a backup. It exists on dev since #4244, and #4263, which only adds the store's census rows, does not fix it.

A related gap: the census vocabulary (`PRODUCER_CALLS`) lists neither `open_private_lock_stream` nor `unlink_private_file`. As a result the store's lock file and its `clear` have no reviewed rows. `studio_pending.py` is the only caller of `open_private_lock_stream`.

The owner has to decide whether the receipt should be captured. Losing it loses the idempotency key, and a relaunch can then create a second charged job; the launch dialog already warns about that.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A reproduction with a real profile shows whether a Complete backup is refused after a Studio launch, and the refusal names `studio-pending`.
- [ ] #2 After a Studio launch, a Complete backup of the profile succeeds, and it either captures the pending-launch receipt or excludes it by a recorded owner decision that states the idempotency-key loss on restore.
- [ ] #3 The store's lock-file creation and its receipt removal have reviewed census rows, or the census records why they are boundaries.
<!-- AC:END -->
