---
id: TASK-43114
title: A backup blocked by unsaved work does not say what to save
status: To Do
assignee: []
created_date: '2026-11-30 03:10'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - backup-recovery
  - ux
dependencies:
  - TASK-41049
priority: medium
references:
  - tldw_chatbook/Backup_Recovery/unsaved_editors.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When unsaved work blocks a backup the screen shows only "Failed: capturing", and the attempt is not retried. Only **Continue in recovery mode** names unsaved work. Since TASK-41049 the check knows which screen or Settings category is unsaved or could not be read, and its labels hold no content. Seen in that task's live check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A backup refused over unsaved work names each place to save or discard, and says when a place could not be read
- [ ] #2 The message holds no content the user typed
- [ ] #3 Saving or discarding there and trying again works without restarting the app
<!-- AC:END -->
