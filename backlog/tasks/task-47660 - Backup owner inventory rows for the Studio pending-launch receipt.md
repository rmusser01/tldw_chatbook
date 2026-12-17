---
id: TASK-47660
title: Backup owner inventory rows for the Studio pending-launch receipt
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 16:04'
updated_date: '2026-12-17 16:04'
labels:
  - architecture-review-2026-10-25
  - ci
  - backup-recovery
dependencies: []
priority: high
references:
  - Tests/Architecture/test_backup_owner_inventory.py
  - backlog/docs/backup-recovery-owner-inventory.md
  - tldw_chatbook/Widgets/Library/studio_pending.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` is red on origin/dev 4b2bd65944: "Persistence producer census changed: 2 added". Both are in `tldw_chatbook/Widgets/Library/studio_pending.py`, added by PR #4244 (commit 6632313d2a, merged 2026-12-17 13:17Z): `PendingStore.read` (`open_private_binary`) and `PendingStore.save` (`atomic_private_write_text`). #4244's run skipped the architecture lanes, so the red reached dev. It fails the required "Architecture guard contracts" job for every PR that selects the full tier; it was first seen on Roleplay frame B3 (#3981) at the front of the merge queue, right after TASK-47650 repaired the other #4244 red.

The census asks for an owner review of every new persistence producer. This task gives the two calls their reviewed rows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The backup owner inventory test passes on dev with #4244's Studio code unchanged.
- [x] #2 Each new producer has a reviewed row whose classification and cohort say what the file holds and what it does to a backup; the Complete-backup refusal it causes is filed (TASK-47670).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the red on dev alone, and read what `PendingStore` persists.
2. Classify by the inventory's own rule for newly retained candidates, with the closest existing precedent.
3. Add the two rows; run the inventory test and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two rows were added to the main producer table of `backlog/docs/backup-recovery-owner-inventory.md`, in order with the other `Widgets/` rows. No code changes.

What the store keeps: one private JSON receipt per server, account and project, at `<user data>/studio-pending/<sha256>.json`, next to a persistent `.lock`.
- **Contents:** the approved launch request, the idempotency key, and the server's `optimization_id` once the server answers `dispatch_pending`.
- **No auth material:** the request schema admits only ids and allowlisted model settings.
- **Lifetime:** cleared on an accepted response, a server refusal, a changed approval, or the user's confirm or discard.
- **Calls:** `save` writes it with `atomic_private_write_text`; `read` opens it with `open_private_binary`.

Both rows are classified `unsupported`, which follows the inventory's rule: "Newly retained candidates stay unsupported pending specific owner review". The cohort is named, `studio.pending_launch`, as recent durable files got (`tamagotchi.config`). The doc calls `miscellaneous` a historical census bucket, not a home for new installed files.

The cohort text states the runtime effect, which I first got wrong.
- **The effect:** no backup participant declares `studio-pending/`, so it is an unknown profile child. That makes a Complete backup refuse after any Studio launch (`inventory._unknown_children` → `unsupported_owner` → `incomplete_capture`). This comes from reading the code; no live backup was run.
- **Status:** that bug exists on dev since #4244. This census repair does not fix it; TASK-47670 tracks it, along with the census vocabulary missing the store's lock and unlink calls.

Review (Opus, PR #4265) approved the classification and corrected three things in my first draft:
- the precedent: `_stage_pending_video` writes an anonymous temporary file, not durable data;
- the "outside backup / restore drops it" effect;
- the lifetime and dispatch-id wording.

The red exists on dev 4b2bd65944 (1 failed / 75 passed alone), and this change fixes it: 76 passed. Preflight is green.
<!-- SECTION:NOTES:END -->
