---
id: TASK-56387
title: Shortened paths cut off the end of file names in wide characters
status: Done
assignee:
  - '@claude'
created_date: '2027-01-01 10:31'
updated_date: '2027-01-01 14:00'
labels:
  - library
  - notes
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Paths are shortened to a width counted in characters, but a Japanese or Chinese character or an emoji takes two terminal cells. A shortened path can then be almost twice as wide as its line, and the end of the file name is cut off. In a 29-cell line, a Japanese note path is shortened to 53 cells, so the end of the name and ".md" are not shown. Found by the review of TASK-53471.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A shortened path is never wider than its budget in terminal cells, and never longer than it in characters
- [x] #2 A file name in wide characters keeps its end, with the extension, and no character is split
- [x] #3 Plain ASCII paths are shortened exactly as before
- [x] #4 Import and add-from-files rows keep the folder and the extension of a long wide name within the row's width
- [x] #5 The real app shows the end of a Japanese file name in Folder files at 60x24
- [x] #6 A wide path in the Session Git trust prompt breaks at its separators, not inside a folder name
- [x] #7 A sync receipt still shows a path whole when it is within its 160-character limit
<!-- AC:END -->

## Implementation Plan

1. Check what unit each caller of elide_path_middle passes.
2. Write tests for wide names and show them red.
3. Measure the budget in cells, keeping the character limit that sync receipts rely on, and use the same measure in the import rows.
4. Run the helper, caller and CI-selected tests, and check a Japanese file name in the real app.

## Implementation Notes

`elide_path_middle` and the import rows now count a text as its cells or its code points, whichever is more, and cut between whole characters (`text_size`, `cut_to_size` in `Utils/Utils.py`).

- **Why both counts:** every caller passes a row width except the sync receipt, whose label is refused above 160 characters. macOS stores "é" as two code points in one cell, so a count in cells alone could pass that limit.
- **Flags:** Rich measures the two halves of a flag emoji apart. The Git panel already had a splitter that keeps them together; it moved to `Utils.py` as `grapheme_spans` and both use it.
- **Trust prompt:** `fold_path_lines` had the same fault and now measures cells.
- **Setup wizard:** the "Config file:" line on the Protect step folds by cells too (found in review).
- **Sync receipts:** the path is shortened only above 160 characters, so a wide path that was shown whole stays whole.

### Checks

- `Tests/Utils/test_elide_path_middle.py`: 22 passed; on `dev` code 14 of them fail.
- Old and new helpers gave the same result for 200,000 random ASCII paths.
- Real app at 60x24 and 100x30 with a Japanese file name, and with flags in the name: the path lines keep the end of the name and ".md".
- Helper, caller, layout, size and CI-selected tests: every failure also happens on `dev`. That is 37 in `test_library_notes_files_sync_journey.py`, 3 title-row tests in the Folder files screen and the Git push "happy path" test.
- `test_database_source_return_completes_hidden_note_load` fails at random: 3 of 10 runs here, 6 of 10 on `dev`.
- `test_import_once_checks_cancels_then_persists_a_reviewed_receipt` timed out once under load and passed when rerun.
- The app check opened a Japanese file one folder deep. A file three folders deep was not opened.

### Not covered

- `split_graphemes` needs rich 14.3 or later, and `pyproject.toml` names no minimum. Console and Library files already needed it.
- A sync receipt path of more than 160 wide characters is now cut to 160 cells, where it kept 160 characters before. The file name stays.
- Below 4 cells even ".md" is cut, as before.

### Files

- `tldw_chatbook/Utils/Utils.py`
- `tldw_chatbook/UI/Wizards/first_run_protect_state.py`
- `tldw_chatbook/Widgets/Library/library_note_import_canvas.py`
- `tldw_chatbook/Widgets/Library/library_file_notes_git_panel.py`
- `tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py`
- `Tests/Utils/test_elide_path_middle.py`
