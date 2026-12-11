---
id: TASK-34401
title: 'Shared file picker: directory, bookmark and typed-path text parses as markup'
status: Done
assignee: []
created_date: '2026-10-04 18:51'
labels:
  - bug
  - crash
  - file-picker
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-34400's sweep of the Roleplay code. Widgets/enhanced_file_picker.py, the import/export picker every screen opens, renders filesystem text through markup-parsing surfaces: breadcrumb buttons and tooltips (directory names along the path), bookmark and recent-location labels, toasts that quote typed paths, bookmark names and OSError text, the inline error line, and the dialog's border title (the caller's title). On Textual 8.2.8 a name containing '[/' (for example a directory named 'a[' followed by '/b]', or one named '[x=y]z') raises MarkupError while drawing, and render-time errors exit the whole app (TASK-32533's keep-alive covers only message handlers). TASK-34400 escaped Roleplay's three picker titles at the call site; if this task makes the border title literal, those escapes must be removed in the same change or a stray backslash shows. The Console staged-handoff strip was also outside TASK-34400's sweep.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A directory, file or bookmark name, or a typed path, containing markup-like text ('[/]', '[b]x', '[x=y]z', '[@click=app.quit]x') never raises and paints literally on every picker surface: breadcrumbs, tooltips, labels, toasts and the error line
- [x] #2 The picker title paints literally for every caller, and callers that pre-escape their titles (Roleplay's three since TASK-34400) are updated in the same change so no backslash shows
- [x] #3 Each surface has a regression test that fails on the pre-fix code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `Widgets/enhanced_file_picker.py` sends filesystem and stored text to markup-parsing surfaces (Button labels, tooltips, Label/Static, notify, border title).
2. Write mounted regression tests with real files under tmp_path (names legal on Windows and POSIX) and stored bookmark/recent names, reading what is painted; prove them red on dev.
3. Fix per CLAUDE.md's markup convention: `escape_markup(...)` for Button labels and tooltips, `markup=False` for notify and owned Label/Static, literal `Text` for the border title.
4. Remove the pre-escaping from Roleplay's three picker titles and update their test; shrink the markup census rows the fix removes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed every surface in `tldw_chatbook/Widgets/enhanced_file_picker.py` that painted file/directory names, typed paths, bookmark/recent names, error text or the caller's title as markup:
- breadcrumb Button labels (`_update_breadcrumbs`, and the unused-in-app `PathBreadcrumbs`) and breadcrumb tooltips: `escape_markup(...)`;
- the dialog border title: `Text(str(self._title))` (literal);
- recent and bookmark list labels (name, icon) and the hidden `#current_path_display` label: `markup=False`;
- the `#error-line` Static: `markup=False`;
- the eight toasts that quote paths, names or exception text (path bar errors, missing typed path, bookmark added/removed/jumped/invalid, gone bookmark): `markup=False`.

Roleplay's three titles (`personas_screen.py`: Persona Visual replace, reaction replace, expression upload) no longer pre-escape (TASK-34400), since the picker now paints titles literally; the now-unused `escape_markup` import is removed. `Tests/UI/test_roleplay_hostile_text_surfaces.py::test_roleplay_file_picker_titles_paint_untrusted_text_literally` now asserts the titles arrive unescaped. `scripts/markup_interpolation_census.tsv`: removed the five picker rows (8 occurrences) the fix clears, by hand rather than `--write` (that also rewrites unrelated stale rows and drops the header comment); `_update_multi_select_ui`'s row stays (it interpolates the caller's button copy and a count, not a name).

New `Tests/UI/test_file_picker_markup_names.py` drives the real `EnhancedFileOpen`/`EnhancedSelectDirectory` with real directories and files named `[b]x`, `[x=y]z`, `[@click=app.quit]x`, stored bookmark/recent names including `[/]`, and (POSIX only) a path whose components are `x[` and `]y`; it reads painted rows, rendered labels/toasts and the tooltip as Textual paints it, and checks no painted cell carries an `@click` action. `/` cannot be in one name, so `[/]` reaches the picker through stored text and titles on Windows.

Evidence (Windows, private-profile runner, base origin/dev 647f3e6484): with dev's picker and personas_screen, the new file failed 27 of 27 (1 POSIX-only case skipped) with non-literal paint (`'x' == '[b]x'`, `Not a directory: x`, `Added bookmark: x`) or `MarkupError: auto closing tag ('[/]')`, and the Roleplay title test failed 7 of 7 (titles arrived as `Replace \[...`); with the fix the new file passes (28 passed, 1 skipped; the listing test passes on dev too, as a guard). Picker-related files (the new file, the Roleplay surfaces file, `test_enhanced_file_dialog_mount.py`, `test_enhanced_file_dialog_bundle_css.py`, `test_eval_file_picker_dialog.py`, `test_file_picker_*.py`, `Tests/test_enhanced_filepicker.py`, `Tests/Scripts/test_check_markup_interpolation.py`, `test_markup_interpolation_widget_pins.py`) with `-n 2`: 294 passed, 5 failed, 1 skipped; the 5 fail on unchanged dev here as well (`test_confirm_coalesces_recent_and_last_dir_into_one_write`, `test_character_picker_narrow_rows_prioritize_marker_and_filename[50-True]`, both `test_sort_controls_preserve_highlight_and_file_filter` cases, and `test_click_from_old_painted_row_cannot_select_replacement`, which failed 3 of 6 on dev and 4 of 6 with the fix). `scripts/check_markup_interpolation.py` OK (523 pinned); size ratchets 266 passed; ruff gate passed.

No test of its own: the three exception-text toasts (path bar toggle/navigation errors, invalid bookmark path, whose text the tests cannot steer), the `PathBreadcrumbs` class (no caller) and the never-painted `#current_path_display` label; they take the same one-keyword fix as the tested sites.

Not covered: the vendored `Third_Party/textual_fspicker` pickers (`FileOpen`/`FileSave`/`SelectDirectory`, used directly by several Library controllers, Research and Artifacts) have the same kind of sinks in `base_dialog.py` (census rows `FileSystemPickerScreen._on_path_input_submit`, `action_bookmark_current`, `action_focus_path_input`); they are outside this task's picker.
<!-- SECTION:NOTES:END -->
