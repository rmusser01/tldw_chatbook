---
id: TASK-46334
title: Neutralize every echo of Chatbook bundle text in import messages through one helper
status: To Do
assignee: []
created_date: '2026-12-12 14:53'
labels:
  - chatbooks
  - import
  - security
  - hardening
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Chatbook import quotes text from the bundle (ids, file names, paths, titles, and exception text that may contain them) in its status errors, warnings and log lines. A bundle can therefore put terminal escape sequences or right-to-left override marks into that text. The impact is low (the user sees their own import's messages), but it matters more once the wizard shows warnings (TASK-46316).

On origin/dev 38248ac7bb (`Chatbooks/chatbook_importer.py`), these sites quote bundle text raw or only cut to length:
- conversation file name, `Conversation file not found: {conv_file.name}` (line 1484-1486);
- titles in `Failed to create conversation: {conv_name}`, `... note: {note_title}`, `... character: {char_name}` and `... media: {title}` (line 1849, 2817, 3166, 3424);
- attachment paths, `Skipped attachment outside chatbook archive`, `Attachment file missing from chatbook` and `Failed to read attachment file {relative}: {exc}` (line 2586-2597);
- the note id, `Note metadata not found for ID: {note_id}` (line 2724-2726);
- `Note file not found: {note_file}` (line 2737-2739), which also shows the temporary extraction path;
- character file name, `Character file not found: {char_file.name}` (line 3022-3024);
- item ids with raw exception text: `Error importing note {note_id}: {str(e)}` (line 2821), and the character, media and kept-briefing equivalents (line 3173, 3434, 3713). None of these is bounded.

Dev already has a third, length-only helper, `_bounded_error_text` (line 119-125, used 5 times).

Two open PRs add helpers with different policies:
- PR #4160: `Chatbooks/bundle_names.bounded_item_id` only cuts length;
- PR #4162: `Chatbooks/archive_paths.bundle_text_for_warning` replaces C0/C1 controls, DEL and bidi/format marks with `?`, then caps the length.

This waits for PRs #4160 and #4162 to land, so that their helpers are folded into one rather than joined by a fourth.

Source: PR #4162 security review, pass 3, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every user-visible or logged import message that quotes bundle-supplied text (ids, names, paths, titles, and exception text) goes through one helper that neutralizes control, bidi and format characters and bounds the length
- [ ] #2 `bounded_item_id` and `_bounded_error_text` delegate to that helper or are removed
- [ ] #3 A table test covers control, bidi and length cases at each message site
- [ ] #4 If practical, a guard or grep test flags a new raw interpolation of a manifest field into a `chatbook_importer.py` message
<!-- AC:END -->
