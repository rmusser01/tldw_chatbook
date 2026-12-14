---
id: TASK-46517
title: Notes import Cancel can lose a click to each progress tick
status: To Do
assignee: []
created_date: '2026-12-13 10:18'
labels:
  - library
  - notes
  - ui
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While a Notes import runs, every real progress publish (`LibraryNoteImportController._apply_progress`, once per executor batch or folder) changes the snapshot. `LibraryNoteImportCanvas.sync_state` then recomposes the whole canvas and replaces "Cancel import". Textual makes a Click only when MouseUp lands on the very widget MouseDown did, so a Cancel click that straddles a progress tick is lost. A user stopping a long import may have to click more than once. TASK-46511 skipped only the recomposes for unchanged snapshots; it does not cover these changed ones.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A progress update during an import repaints the progress line without replacing the Cancel import button
- [ ] #2 A test shows a Cancel click between MouseDown and MouseUp survives a progress publish, and fails before the change
<!-- AC:END -->
