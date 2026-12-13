---
id: TASK-46518
title: Notes import receipt focus on Back is taken back by a late background focus restore
status: To Do
assignee: []
created_date: '2026-12-13 10:36'
labels:
  - library
  - notes
  - ui
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_files_sync_journey.py::test_import_once_checks_cancels_then_persists_a_reviewed_receipt[size1]` (60x20) fails intermittently at its `assert screen.focused is back` (after `back.focus()` and one pause): focus is on `note-import-body` instead of "‹ Notes". On dev it failed 3 of 16 repeat runs at -n 4 (TASK-46511 review, run with a temporary `bootstrap_profile` mark because the file fails locally with `RecoveryRequired: raw_source_selection_changed` otherwise); TASK-46511's branch did not change the rate (2 of 16, 1 of 32).

The likely cause, not yet proven: a background Library refresh captures focus on the import body, and its `_restore_library_notes_after_targeted_sync` follow-up runs after the user's own focus move, pulling focus back. A real user who moves focus right after an import could see it jump. No PR lane runs the file; only the serial nightly-deep run (`pytest ./Tests/`) can reach it, and that run has no parallel contention, so CI rarely shows the flake.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The writer that moves focus back to the import body is identified from a focus trace, not assumed
- [ ] #2 A focus move the user makes after the receipt appears is never undone by a background refresh's restore
- [ ] #3 The test passes 32 repeat runs at -n 4, and a test fails when the late restore is put back
<!-- AC:END -->
