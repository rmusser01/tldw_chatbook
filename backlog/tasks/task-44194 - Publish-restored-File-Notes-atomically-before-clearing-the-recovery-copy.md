---
id: TASK-44194
title: Publish restored File Notes atomically before clearing the recovery copy
status: Done
created_date: 2026-12-02 17:04
priority: high
references:
- tldw_chatbook/Notes/file_notes_service.py
- tldw_chatbook/Notes/file_notes_replica.py
- tldw_chatbook/Widgets/Library/library_file_notes_workspace.py
updated_date: 2026-12-02 19:01
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A note was deleted outside Chatbook. Restore it, then the process stops after exclusive destination creation and before all recovery bytes are written. Reopen and rescan. The empty or partial public file blocks retry. A normal rescan can replace the sole recoverable contents with that partial file and clear the deletion marker.

Reached through Library → File Notes → Restore → FileNotesService.restore_file → FileNotesReplica; the next folder rescan ingests the public file. Affected code is FileNotesService.restore_file (file_notes_service.py:1201,1220), restore_revision (1594,1613), FileNotesReplica._upsert_file (file_notes_replica.py:1075).

Evidence (measured). notes-restore-process.py used a real child process and disk-backed replica. The child exited 73 after actual exclusive file creation. Prior recoverable bytes 21, public bytes after exit 0, fresh-service retry returned exists, current replica bytes after scan 0, tombstone absent, deletion-history rows 0. ADR-126 already documents a CI reader observing the empty-file window. Explicit UI delete has a separate revision-preparation path.

Smallest improvement. Use the existing same-directory staged no-overwrite publication pattern for both restore paths. Flush complete bytes and publish atomically before changing the replica, preserve occupied targets, and make reopen/retry converge after interruption.

Related work. Searched File Notes restore, crash/retry, O_EXCL, external deletion, missing tombstones and empty/partial writes. Done TASK-34383 covers refusing an occupied path, TASK-34381 builds the revision read path and TASK-36383 addresses UI test timing. The ADR-126 CI observation did not add crash-safe publication.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Process exit on either side of publication leaves the exact restored bytes on disk or a recoverable original, including after a fresh service rescans.
- [x] #2 A separately created destination survives unchanged. Restoring from an externally deleted note or a retained revision preserves exact bytes and metadata policy.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/296-file-notes-disk-authority.md and backlog/decisions/351-file-notes-replica-retention.md
Reason: preserve existing disk authority, no-overwrite restore and retained revision policy.
1. Add process-exit regression cases on each side of publication for tombstones and revisions.
2. Stage complete bytes with existing restore creation permissions and atomically publish without overwriting, then update the replica.
3. Verify restart/rescan, competing destinations, durability handling and the focused File Notes suite.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
File Notes now flushes restored bytes into private staging and publishes to an absent destination before recording session/replica changes. Both restore sources retain normal creation permissions. POSIX hard-link and exclusive-rename paths preserve competing files, and Windows uses no-overwrite rename.
Real child exits reproduced the original failure for both tombstone and revision restores before the fix. Verified all four crash/scan outcomes and both competing-destination paths. The focused File Notes service and Library history suites passed (69 tests). Ruff check, format check, and git diff --check passed. Updated Docs/Architecture/notes-sync.md. ADR-296 and ADR-351 apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
