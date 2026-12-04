---
id: TASK-43116
title: The backup check does not see a dialog with typed text over Library, Personas or Speech
status: To Do
assignee: []
created_date: '2026-11-30 03:10'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - backup-recovery
dependencies:
  - TASK-41049
priority: medium
references:
  - tldw_chatbook/Backup_Recovery/unsaved_editors.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41049 made Settings check every dialog above it. Over the other screens the check knows only `TTSProfileEditorModal`, so text typed into another dialog there is not counted and a backup can go ahead over it. `LibraryNotesCanvas`, `LibraryNoteWorkPane` and that modal are still read through their DOM ids, and `LibraryPromptsListCanvas` always answers unknown.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Text typed into any dialog over any screen reads as unsaved or unknown, shown red first
- [ ] #2 A dialog with no editable field does not block a backup
- [ ] #3 The owners named above answer through public methods, covered by the guard
<!-- AC:END -->
