---
id: TASK-48343
title: Remap CalDAV credentials inside a real maintenance session
status: Done
assignee:
- '@claude'
created_date: 2026-12-22 11:40
updated_date: 2026-12-22 11:40
labels:
- backup
- calendar
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restoring or rolling back a backup that carries a CalDAV credential moves the calendar account to a new keyring slot. That step asks for ordinary storage admission, which is refused while recovery holds the profile, so the operation fails. Users with a CalDAV account cannot finish such a rollback, and cannot restore such a backup over their profile.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A rollback that must remap a CalDAV credential finishes as `rolled_back` through `replace` and `recover_replacement`, with the live account on a new `caldav:recovery_...` slot and the old slot untouched.
- [x] #2 Staging a replacement under a held maintenance session remaps a CalDAV credential the same way.
- [x] #3 Both work with an empty leftover WAL, and the copy they share handles a calendar database larger than 16 MiB.
- [x] #4 A staged copy that is linked, not private, or outside the held staging folder is still refused.
- [x] #5 The rollback still refuses a leftover WAL that could undo the remap, and does not follow a linked one.
- [x] #6 The recovery guide says which keyring entry to put back, and what leftover SQLite files beside the calendar do to Finish recovery.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the refusal on the real rollback path.
2. Check the forward staging route under a held session.
3. Add a streaming copy next to the staged credential read and write helpers and use it in the rewrite.

ADR required: no
ADR path: N/A
Reason: The rewrite joins the existing capture-scope contract; no change to storage, records or authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `_rewrite_caldav_db_refs` copied the staged calendar with `open_private_binary`, which takes ordinary storage admission. Recovery already holds the profile there, so admission refused it: `recovery_pending` on rollback, `maintenance_requires_owner_capability` while staging. The unit tests replace the capture scope with a null context, so they never met admission.

**The forward route was broken too.** `stage_restore(session=...)` runs the same rewrite through `remap_credential_copies`, and replacement plans always allocate a fresh slot. Every replacement restore or later rollback carrying a CalDAV credential therefore failed in staging, even with an unchanged keyring. An isolated restore only retains the credential and never reaches the rewrite.

**Fix.** `_copy_staged_credential_file` in `storage_sqlite_copies.py` applies the same path, link, owner and mode checks to the source before and after the copy. It streams with the copy that staging already uses, so the 16 MiB text limit does not apply. Without a held scope it returns False and the ordinary admitted path runs as before.

**Order.** This lands after TASK-48342. Without its guard, a working remap lets a restored WAL replay over the remapped row and point the account at the old slot. Its test cases for an empty WAL now run the real remap to `rolled_back` instead of stopping at a stub, and a calendar without a WAL is covered too.

**Also, from the reviews of both changes.** The WAL guard uses one no-follow stat, and the recovery guide names the keyring entry to put back. The guide also says what leftover SQLite files beside the calendar do to Finish, and to leave them alone. Moving them is safe only while the restored calendar is in place and recovery is still pending: earlier it makes Finish refuse, and putting them back after an undo replays them over the remapped account.

**Files.** `tldw_chatbook/Backup_Recovery/storage_sqlite_copies.py`, `tldw_chatbook/Backup_Recovery/credentials.py`, `tldw_chatbook/Backup_Recovery/rollback_credentials.py`, `Docs/Backup-and-Recovery.md`, `Tests/Backup_Recovery/test_rollback_credentials.py`, `Tests/Backup_Recovery/test_staged_credential_admission.py`, `Tests/Calendar/test_local_caldav_db_and_recovery.py`.
<!-- SECTION:NOTES:END -->
