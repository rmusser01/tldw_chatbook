---
id: TASK-48423
title: Reopen the enhanced search index through a config without a restore record
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
- rag
priority: low
references:
- Tests/Backup_Recovery/test_projection_enhanced_recovery.py
- Tests/Backup_Recovery/test_projection_generation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The `fresh` case of `test_projection_enhanced_recovery.py` fails with `replacement_identity_unverified`. The test invents a restored profile without the record of a finished restore, and then starts a new process on it. The app refuses such a start on purpose. dce4aaffcb repaired the same mistake in `test_projection_generation.py`; this file was missed. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test shows that the app refuses to start on the incomplete restore
- [x] #2 A separately started process still reopens the same index without computing it again
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare with the repaired test
2. Use a second, registered config for the new process
3. Keep the refusal as an explicit check
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The case uses the approach of dce4aaffcb: the start on the invented profile must be refused, and a second registered config then reopens the same index. The two child processes have 120 s each instead of 25 s; `_run` still stops the whole tree when it hangs.

The light lane of CI runs a changed test file, but it installed the search packages only for a fixed list of files. This file was not on the list, so all 16 cases failed there. It is on the list now.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file: 16 passed. Linux, CI run 51430108957: 16 passed.
<!-- SECTION:NOTES:END -->
