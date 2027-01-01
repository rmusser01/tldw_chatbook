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

### Follow-up (PR #4575)

Import, clicked right behind the switch, still ran the old list: the check began only when its worker did. `check()` now leaves the review when it is called and returns the rest to await, so the check begins at the press.

`test_a_vault_check_that_does_not_finish_keeps_the_switch_with_its_list` goes through the three cancels, a failure, an import behind the switch and the import after it, with a real database, for a list read with the switch on and off. This covers #3 directly. `test_a_second_press_of_the_vault_switch_keeps_the_reviewed_list` presses the switch a second time before and during the read. Both are red on `dev` at 75e8827813.

Checked in the real app on 2027-01-01 with a scratch profile: three cancels with a vault of 904 notes, and Import right behind the switch in one of 300, with no pause and with 0.15 s.

A local code review found that the new order could leave the page in checking for good: pick another path while a check still reads, check again, and the older check dropped what the newer one goes back to, so Cancel check did nothing. `check()` now lets go of the older one. `test_an_older_check_that_ends_late_leaves_the_newer_one_its_way_back` covers a cancel and a failure.

Known limit: if the app is busy and both clicks are already waiting, Import can still run first, with the list and the setting that were shown. Its message has a shorter way up the page than the one of the switch. Seen only with both clicks sent in one write.

`production-diagnostic-inventory.json`: one row, for a log call that only moved in by one level.
<!-- SECTION:NOTES:END -->
