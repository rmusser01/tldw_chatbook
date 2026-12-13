---
id: TASK-46514
title: Notes import Check can still lose a click to an unchanged select-phase resync
status: To Do
assignee: []
created_date: '2026-12-13 09:41'
labels:
  - library
  - notes
  - ui
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-46511 stopped `LibraryNoteImportCanvas.sync_state` from recomposing on an unchanged snapshot in the checking, review, importing and receipt phases. Library refreshes (notes-tree pages, trash loads, entry reconciles) re-sync the canvas with an unchanged snapshot. A recompose then replaced the buttons, and Textual only makes a Click when MouseUp lands on the widget MouseDown did, so a click could be lost.

The select and destination phases were left alone. There, an unchanged sync goes to `_sync_destination_controls`. The folder layout composes no destination input (it exists only for `selection_kind == "files"`), so the call raises `NoMatches` and its `except` falls back to a full recompose. So Change selection, Clear and Check can still lose a click to a background refresh.

Skipping that recompose on an unchanged snapshot breaks `Tests/UI/test_library_notes_w4_import_keyboard.py::test_tab_from_the_selection_pane_cycles_the_three_actions`. After Select folder, focus then lands on "‹ Notes" (`#library-notes-import-back`) instead of `#note-import-body`. The focus-identity restore that the notes canvas runs as its follow-up resolves the body only when it runs after that accidental recompose.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An unchanged select- or destination-phase sync does not recompose the import canvas in either the files or the folder layout
- [ ] #2 After Select folder, focus still lands on the import body (the w4 keyboard test passes unchanged)
- [ ] #3 A test shows a click between MouseDown and MouseUp on Check survives an unchanged select-phase resync, and fails before the change
<!-- AC:END -->
