---
id: TASK-53471
title: Folder files path line can stay shortened for a wider pane and cut off the file name
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 21:45'
updated_date: '2026-12-30 21:45'
labels:
  - library
  - file-notes
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library ▸ Notes ▸ Folder files, the path line above an open file can stay shortened for a wider pane than the one it is painted in. At 60x24, after opening a file and pressing Manage, the line has 31 cells but keeps the text fitted to 50, so it reads "Daily …2026-09-14 morning pages" and the end of the file name is lost. Whether it happens depends on timing. The same code fits the exact path under "File details & path". It also makes an existing layout test fail at random, about 1 run in 13.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The path line and the exact path always show the file name for the width they are painted at, whatever order layout and deferred work run in
- [x] #2 A test that controls the order, not chance, fails before the fix and passes after it
- [x] #3 test_neither_folder_files_path_line_is_ever_folded_mid_token[size2] passes at least 20 runs in a row
- [x] #4 No size limit in Tests/Architecture is raised
- [x] #5 The real app shows the file name at 60x24 and 100x30 after opening a file and switching between Edit and Manage
<!-- AC:END -->

## Implementation Plan

1. Trace the fits against the layout passes and find why the last width is missed.
2. Write a test that holds layout back until every deferred fit has run, and show it red.
3. Elide when the line is painted instead of in a deferred callback, and delete the re-fit loop.
4. Run the layout, File Notes and Architecture tests, 20 runs of the unstable test, and the real app at both sizes.

## Implementation Notes

**Cause.** The lines were fitted in a `call_after_refresh` callback with four attempts per pane resize. A trace of 12 timings at 60x24 showed two faults:
- Opening a file changes the line's width several times (18 -> 50 -> 31 cells) and uses up the attempts. In 11 of 12 timings none were left when the final 31-cell layout ran.
- The callback runs no layout, so it can measure the old width. The line was then right only if some unrelated update came after the last layout. If none came, the text stayed wrong for good.

**Fix.** Both lines are now `_ElidedPath`, a `Static` that holds the whole path and elides it in `render()`. Textual renders a widget again whenever layout gives it a new size, so there is no refit to miss. The re-fit loop and its three counters are deleted.

**Why not `_FolderRowStatus`'s `on_resize` (TASK-38710).** A `region` read between a style change and its layout rebuilds the compositor map; the layout then sees no change and posts no `Resize`. Shown in a minimal Textual app: the width went from 60 to 40 with no event. Recorded in `lessons-textual.md`.

**Tests.** `test_path_lines_fit_the_pane_when_layout_comes_last` holds layout back with `batch_update()` until every deferred callback has run. On dev f56e9d40ee it is red ("50 -> 31 cells", painting "Daily …2026-09-14 morning pages"); with the fix it is green.
- `test_neither_folder_files_path_line_is_ever_folded_mid_token[size2]`: 20 of 20 runs passed.
- Real app in tmux, 60x24 and 100x30: 28 of 28 checks while switching Edit and Manage at different speeds, plus five live resizes.
- Red on dev as well, not touched here: the three title-row tests in the same file when run without a private profile (`raw_source_selection_changed`), and `test_notes_authority_round_trip_resets_only_transient_work_session` (random; 1 of 3 runs here, 2 of 3 on dev), one test in `test_outbound_credential_ciphertext_screen.py` and two in `test_tier2_screens_offload_guards.py`.

**Not covered.** `elide_path_middle` counts characters, not cells, so a name in wide characters (Japanese, emoji) can still lose its end. That is older, sits in a shared helper, and is proposed as separate work.

**Files.** `library_file_notes_workspace.py` (size limit lowered 10354 -> 10295), `test_library_notes_w5_folder_files_layout.py`, `test_module_size_ratchet.py`, `test_timer_path_static_update_inventory.py` (comment), `lessons-textual.md`.
