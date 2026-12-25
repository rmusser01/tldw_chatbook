---
id: TASK-48717
title: Let a restore that created folders be rolled back
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 22:10
updated_date: 2026-12-24 23:30
labels:
- backup
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A restore into a place whose parent folders do not exist yet creates those folders. If such a restore is interrupted, choosing rollback moves every file back and is then refused, on this and every later attempt. Once a rollback has started, Finish recovery is no longer offered either, so the app stays locked behind an unfinished restore.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An interrupted restore that created one or more nested parent folders can be rolled back: the created folders are gone, the original files are unchanged and nothing is left pending.
- [x] #2 The same rollback finishes when it is itself interrupted after a created folder moved back, and tried again.
- [x] #3 Such a restore can also be rolled back, and aborted while abort is still offered, when it stopped before it changed anything. A restore that fails by itself takes its created folders back.
- [x] #4 A missing folder that the restore did not create, or one that could be on a disconnected drive, still counts as unproven.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Prove the fault through `replace` and `recover_replacement`, with a destination below one and two missing folders.
2. Fix it where all refusals come from: the state classifier in `journal.py`.
3. Cover the resumed rollback, abort, and a disconnected parent folder.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `_states` in `journal.py` calls a restored item "staged" only when its target is proved absent, and `_absent` refuses to prove that when the parent folder is missing, because the folder may be on a disconnected drive. Once a created folder had moved back to staging, everything that had been in it became "uncertain". `_originals_proof` then raised `rollback_originals_unverified` on every attempt. The same happened before anything was published: rollback was refused, and so was abort (`prepublication_originals_changed`). The automatic rollback of a restore that fails by itself was refused too.

**Fix.** `_states` now also accepts a missing parent folder when this operation created that folder, its recorded original is back in staging, and the folder is itself proved absent from its target. The outermost created folder still has to pass the unchanged `_absent`, so a disconnected drive, a link or another folder in its place, and a folder the restore did not create all stay unproven. Every refusal goes through this one function, so nothing else changed.

**Tests.** Six cases in `Tests/Backup_Recovery/test_replacement_recovery.py`, which already runs in the nightly backup job. All use `replace` and `recover_replacement` with a destination below two missing folders: rollback, automatic rollback, rollback resumed at two points, and abort and rollback before anything moved. The last one also checks a disconnected parent and a link under the created folder's name.

**Not covered.** A resumed rollback is admitted before `_states` runs. `_recovery_admission_aliases` may still refuse it when something below a created folder is registered as its own storage root. That is older than this change and was found by reading, not reproduced.

Files: `tldw_chatbook/Backup_Recovery/journal.py`, `Tests/Backup_Recovery/test_replacement_recovery.py`.
<!-- SECTION:NOTES:END -->
