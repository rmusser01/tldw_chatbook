---
id: TASK-47516
title: Library crit8 polish-shell suite is red under the per-test config redirect and on no lane
status: Done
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
- [x] #1 The file passes in CI-like mode on current dev, or each remaining red is triaged with its cause in the task notes
- [x] #2 The file runs in a PR lane (census entry or lane), so a new red is reported
<!-- AC:END -->

## Implementation Plan

Folded into TASK-47511's branch (coordinator decision, 2026-12-15): that PR's light job runs this file whole.

1. Module `bootstrap_profile` marker; check no other test selects its own config.
2. The relaunch test: give it its own config the established way (`select_config_source` or the bootstrap profile's own config), keeping its meaning.
3. The Chunking Lab escape test: patch `config.get_user_data_dir` after the app build.
4. The three notes-typing reds: find the real cause; fix test-side if the test is wrong; stop and report if the product loses typed text.
5. Per-cause before/after counts CI-like; file whole 3x at -n 4; census it (whole if < 30 s serial, else nodes), floor, `Tests/CI`; light selection from ec152eacfc at 0 failed; ruff, ruff gate, preflight.

## Implementation Notes

Folded into TASK-47511's branch (`arch/bl-chunking-lab-reds`) by coordinator decision: that PR's light job runs this file whole. Test-only; no assertion removed or loosened. Each cause, CI-like (`RUN_NO_CONFIG_PATH=1`, -n 4):

- **Config redirect (28 nodes).** Base: 33 failed, 2 passed, all `raw_source_selection_changed` at the app build. A module `pytestmark = pytest.mark.bootstrap_profile` (the file had none; no other test selects a config of its own) cleared 28 of them: 5 failed, 30 passed.
- **The relaunch test selected its own config** (`TLDW_CONFIG_PATH` to a fresh path plus cache resets), refused under any profile. It now removes the bootstrap profile's own config (`app_config.get_cli_config_path()`), so run 1 still creates the profile and stamps the lifecycle, and the conftest restores the bytes afterwards (`_restore_bootstrap_profile_config`, TASK-36478), as TASK-47126's closeout test does. `select_config_source` would have meant rebinding `tldw_chatbook.app`'s and the factory's module-level config imports; the bootstrap config keeps the same flow with no rebinding. Every assertion is unchanged, including the one-stamp count read back from the file.
- **The Lab escape test patched `config.get_user_data_dir` before the build** (`config_directory_selection_changed`). Patching after the build, as TASK-47511 did for the Lab fixtures, was not enough here: the test's Escape composes the Library, whose collections wiring (`app_collections_wiring._wire_collections_capture_services`) calls its module-level import of the guarded getter and was refused (`config_source_not_installed`, 1 failed, 34 passed). The patch is now scoped (`monkeypatch.context()`) to the Lab's load, and a new assertion checks the Lab's session really took `tmp_path` as its profile.
- **Three Tab-order tests** (`..._never_rebuilds_the_editor_...`, `..._at_the_tab_boundary_keeps_the_title`, `..._title_tab_body_burst_...`) were written on 2026-09-10 for Title -> Tab -> Body. task-32642 AC#3 (#2702, 2026-09-15) put Keywords on the editor's Tab ring between them on purpose; `test_library_notes_wave_editor_keys.py` was updated then, these were not, because no lane ran them. A probe showed the burst's `hello` in `#library-note-keywords` with focus there. Not a product bug: the typed text lands in the focused field. Each test now takes the second Tab, asserts focus on Keywords on the way (pilot tests) and that Keywords is unchanged, and keeps its title and body assertions. The burst sends both Tabs inside the burst; Keywords has the same priority Tab binding, so the AC#1 claim is still tested.
- Ruff F flagged two unused imports already in the file (`StaticLibraryNotesScopeService`, `StaticLibraryNotesKeywordsService`); removed.

After: 35 passed. A `RecoveryRequired.__init__` recorder counted 0 refusals over the file. Whole file 3x at -n 4 CI-like: 35/35 every run (28.4 s, 27.9 s, 28.0 s; no EPERM lines). Serial at load 13-14: 35 passed in 83.9 s, over the 30 s budget, so the census gets one node per test function (32 entries, 0.3-5.8 s each); floor 3262 -> 3294.

On dev 0ce558242b (worktree detached there, this branch's four test files applied, then restored byte-for-byte): dev's own copy of this file gives 33 failed, 2 passed, all `raw_source_selection_changed`; with the fixes the four files give 101 passed (17 + 28 + 21 + 35). `Tests/CI`: 2459 passed, 2 skipped. Files: `Tests/UI/test_library_crit8_polish_shell.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`; the TASK-47511 lesson in `backlog/docs/lessons-testing-evidence.md` gained the scoped-patch case.

**Review round 1 (2026-12-15): load races in the newly laned nodes.** The reviewer saw two nodes race in mixed -n 4 runs of the four laned files (load 31-65). Both reproduced here with temporary 16x repeats at load 38-42: crit8 `test_skill_import_updates_the_rail_count_and_the_list_in_place` failed 9/16, Lab `test_local_shortcuts_do_not_steal_editor_text` failed 6/16.
- Skill import: the test waited for the rail's "Skills (3)", which updates synchronously, then asserted the list row, which arrives through its own browse request. It now waits (bounded) for the row, with the same message.
- Lab shortcuts: a probe showed `editor.focusable` False at the moment of `focus()`, with a Lab worker still running. `wait_until_ready()` returns when the load ends, but a render the load superseded may still be running, and only that render enables the sample region (`_refresh_session` returns early on a stale generation). So `focus()` was a no-op and r/p/s hit Run/Pin/Save; Save opened the LabDialog. The test now runs `settle_lab` first, waits for `editor.has_focus`, and waits for F6's `call_after_refresh` focus move instead of asserting it at once.
- Audit of the same two shapes in all four files: the retry test asserted `#lab-sample` enabled right after ready, which is the same superseded-render gap, so it now runs `settle_lab` first. Every other place that pressed keys right after `focus()` now waits for `has_focus`: three result tables, the Lab chunk table, the tags field twice, and the first-note body. After the fixes, the three nodes repeated 16x/16x/8x at load 39-46 gave 40 passed.
- The first mixed 5x loop (before the next fix) found a third race, 1 failure in 5 runs at load 47-52: `test_complete_workflow_viewports[size1]` asserted the save dialog closed after a fixed `pilot.pause(0.5)`. It now waits, bounded, for the dialog to open and then for the Lab to be back, with the same assertions and messages.
- Mixed loop on the final head (e43ab6618b), the four files in one `-n 4` invocation, 5 runs in a row: 101 passed each time (85.6 s, 80.2 s, 123.6 s, 96.7 s, 92.0 s; 1-minute load at start/end 23.9/34.5, 34.5/30.2, 30.2/43.5, 43.5/40.2, 40.2/41.2; no EPERM lines). Light selection re-run (the same 104 targets, CI-like, load ~45): 186 passed, 0 failed.
- The teardown error the reviewer saw once (`test_escape_does_not_reopen_a_notes_list_the_user_collapsed`, "Native app workers remain uncertain; config retirement refused" after `shutdown_default_executor` timed out at load ~40) did not reproduce in 10 mixed runs (load 24-52), the recorder run, or the light-job runs. Recorded as seen once under heavy load; it is the known 3 s executor-join class (see the TASK-38462 note in the lessons).
- A `RecoveryRequired` recorder over the four files (101 passed, load 29-38) saw one refusal, in `test_complete_workflow_viewports[size1]`. The app's deferred Collections wiring called its module-level import of the getter while the Lab fixture's replacement was in place, and the product swallowed it with a logged warning. No assertion depends on it. Filed as TASK-47517.

