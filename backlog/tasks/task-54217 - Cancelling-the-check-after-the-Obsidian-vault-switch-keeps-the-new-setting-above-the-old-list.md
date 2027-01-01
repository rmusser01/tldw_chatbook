---
id: TASK-54217
title: Cancelling the check after the Obsidian vault switch keeps the new setting above the old list
status: Done
assignee: []
created_date: '2026-12-27 17:35'
updated_date: '2026-12-27 17:35'
labels:
  - library
  - notes
  - import
dependencies: []
references:
  - tldw_chatbook/UI/Library_Modules/library_note_import_controller.py
  - tldw_chatbook/UI/Library_Modules/library_notes_controller.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the review of **Import once**, **Obsidian vault** switches how the files are read and has them checked again. If that check is cancelled, the review comes back with the old list, but the switch shows the new setting. They no longer belong together: **Import selected items** does what the list says, and the switch says something else.

Reproduced on 2026-12-27 in the test app with a real database: a note with frontmatter tags and a `[[link]]` is listed with "keywords red · 1 link" while the switch is on. After the switch and **Cancel check**, the switch says off, its explanation says that frontmatter stays in the note and links stay text, and the list still says "keywords red · 1 link". What the import then does was not looked at.

Cause: `set_obsidian_mode` changes the state before `check()` saves it as `before`. A check that is cancelled or fails puts `before` back, which already has the new setting, next to the plan that was made with the old one.

Found by a review of TASK-49587, which left it alone because it is older. Nobody has reported it from use.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After the check that the switch started is cancelled, with **Cancel check**, Enter or Escape, the switch shows the setting that the list below was read with
- [x] #2 The same holds if that check fails
- [x] #3 What Import selected items then does matches the setting shown
- [x] #4 A switch whose check completes keeps its new setting, as now
- [x] #5 Tests pin #1 to #3 and are red on the code before the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Have `check()` take the new setting, so that the state it puts back is the one from before the switch.
2. Remove `set_obsidian_mode`, which only the switch called.
3. Test a check that completes, one that fails and one that is cancelled, and cancel one in the app with Enter and Escape.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`LibraryNoteImportController.check()` takes the new setting itself. It keeps the state from before the switch and puts that back if the check is cancelled or fails, so setting and list always belong together. `set_obsidian_mode` is gone: the switch was its only caller.

Tests: `test_the_vault_setting_shown_is_the_one_the_list_was_read_with` in `Tests/UI/Library_Modules/test_library_note_import_controller.py` has a check that completes, one that fails and one that is cancelled. It also pins that the plan, which Import selected items uses, is the old one again. `test_the_import_review_keeps_the_keys_on_the_control_in_use` in `Tests/UI/test_library_notes_import_escape_keeps_running.py` cancels the check in the app, with Enter on Cancel check and with Escape. Both are red without the fix.

Not run: an import after a cancelled check. #3 rests on the plan being the old one again.
<!-- SECTION:NOTES:END -->
