---
id: TASK-47516
title: Library crit8 polish-shell suite is red under the per-test config redirect and on no lane
status: To Do
assignee: []
created_date: '2026-12-15 02:52'
labels:
  - testing
  - library
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while working on TASK-47511 (base ec152eacfc, CI-like `RUN_NO_CONFIG_PATH=1`, 2026-12-15). `Tests/UI/test_library_crit8_polish_shell.py` runs in no PR lane (not in `scripts/ui_pr_gate_census.txt`), so nothing reports that it is red: 33 failed, 2 passed, every failure `RecoveryRequired: raw_source_selection_changed` at the app build. The light job runs it whole whenever a PR changes `Tests/UI/test_chunking_lab_screen.py` (one test imports `settle_lab` from it), so TASK-47511's PR is red on this file alone.

With every item marked `bootstrap_profile` (throwaway `-p` plugin), 30 pass and 5 stay red, for three separate causes:

- `test_get_started_survives_a_relaunch_before_the_first_library_visit` selects its own config with a bare `TLDW_CONFIG_PATH` redirect and cache resets (`raw_source_selection_changed`); per the TASK-38111 lesson it needs `select_config_source`, not the marker.
- `test_chunking_lab_escape_leaves_from_the_focused_sample_editor` replaces `tldw_chatbook.config.get_user_data_dir` before `_build_test_app()` (`config_directory_selection_changed`); TASK-47511 fixed the same order in the Chunking Lab fixtures by patching after the build.
- `test_a_notes_refresh_never_rebuilds_the_editor_the_reader_is_typing_in`, `test_a_title_tab_body_burst_lands_the_body_in_the_body_field` and `test_a_notes_refresh_at_the_tab_boundary_keeps_the_title` fail deterministically (3 of 3, serial) with `assert '' == 'hello'` / `'hello from jordan'` on `#library-note-body`: the typed body never lands. Cause not investigated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The file passes in CI-like mode on current dev, or each remaining red is triaged with its cause in the task notes
- [ ] #2 The file runs in a PR lane (census entry or lane), so a new red is reported
<!-- AC:END -->
