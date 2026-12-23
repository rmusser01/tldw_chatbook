---
id: TASK-48426
title: Read retained media without asking for the whole archive limit
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- recovery
- linux
- bug
priority: high
references:
- tldw_chatbook/Backup_Recovery/recovered_media.py
- Tests/Backup_Recovery/test_recovered_media.py
- Tests/Backup_Recovery/test_temporary_media_capture.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Linux a backup that includes temporary media fails with `MemoryError` when the profile already holds media recovered from an earlier backup. The capture reads each retained file with a limit of 256 GiB, Python allocates a buffer of that size first, and Linux refuses it. macOS grants it, so the failure only shows on Linux: CI run 51421177367 found it with `test_public_temporary_capture_keeps_existing_deleted_reference_deleted`. The line dates from b5251e9a6e. ADR required: no. Reason: the limits stay as they are.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A backup with new and earlier recovered media works on Linux
- [ ] #2 A file above the limit is still refused, and a file that changes during the read too
- [ ] #3 A test fails on every platform if the read asks for the whole limit again
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Show the failure with a limit that every platform refuses
2. Read the size that was already checked against the limit
3. Confirm on Linux in CI
<!-- SECTION:PLAN:END -->
