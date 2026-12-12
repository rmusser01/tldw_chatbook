---
id: TASK-46314
title: Chatbook export reports success when it skipped notes it could not write
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - chatbooks
  - export
  - library
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a selected note cannot be written as a file, the Chatbook export leaves it out and still reports a plain success. The user finds out only when the note is missing from the bundle, possibly after they have relied on it as a backup.

On origin/dev 87e7233194, `ChatbookCreator._collect_notes` (`Chatbooks/chatbook_creator.py`) writes each note to `notes_dir / f"{sanitize_filename(note['title'])}.md"` (line 1516-1517). Any failure is caught by `except Exception` and only logged (`logger.error(f"Error collecting note {note_id}: {e}")`, line 1562-1563), and the note gets no manifest entry. The run still succeeds. The Library export canvas shows `✓ exported · N items · ...` (`Library/library_export_state.format_last_export_line`, line 491+), where N is read back from the written manifest. Nothing says that N is fewer than the user selected or which notes were dropped. The creator returns no skipped list, and only a selection that collected zero items is reported as a failure (`format_empty_export_error`, line 470-489, task-32232).

Titles that fail to write on dev include:
- a name component over 255 characters;
- a control character (Windows probe here: `a\x01b.md` raised OSError 22 and `a\x00b.md` raised ValueError);
- on Windows, a full path over 260 characters when long paths are off.

PR #4116 (TASK-34000.81) fixes reserved device names and caps the name at 255 bytes. Its own follow-up list keeps the skip for the other cases, so they still need this receipt.

Source: local review of PR #4116 (TASK-34000.81), 2026-12-12. This behaviour predates that PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the export writes fewer items than were selected, the canvas says so with both counts (for example "9 of 10 items") instead of a plain success mark
- [ ] #2 The user can see which notes were left out and why, without opening the log
- [ ] #3 An export that writes every selected item reads exactly as it does today
- [ ] #4 A test exporting one writable and one unwritable note fails on dev and passes with the fix
<!-- AC:END -->
