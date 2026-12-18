---
id: TASK-47511
title: Chunking Lab UI suites fail at setup under the per-test config redirect
status: Done
assignee: []
created_date: '2026-12-15 02:04'
labels:
  - testing
  - chunking
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while working on TASK-47111 (base c44b958915, CI-like `RUN_NO_CONFIG_PATH=1`, 2026-12-15). Three Chunking Lab UI test files are red as a whole, and no PR lane runs them, so nothing reports it:

- `Tests/UI/test_chunking_lab_results.py`: 14 of 14 fail. `make_result()` builds a real engine `Chunker`, whose `ChunkerConfig` reads `[Chunking]` through the guarded config loader (`Chunking/_shims/config.py`), which refuses under the per-test config redirect with `RecoveryRequired("raw_source_selection_changed")`.
- `Tests/UI/test_chunking_lab_screen.py`: 26 errors at setup, all `raw_source_selection_changed` from its `lab_app` fixture's full-app build. Keeping the bootstrap profile is not enough: the fixture monkeypatches `tldw_chatbook.config.get_user_data_dir`, which the config-participant wrapper then refuses (`config_source_not_installed`, seen with `bootstrap_profile`).
- `Tests/UI/test_chunking_lab_recovery_flow.py`: 21 errors at setup, all `raw_source_selection_changed` (its own `lab_app` fixture).

On this base `Tests/Chunking` fails the same way (298 nodes); dev's TASK-45911 block enrolls `Tests/Chunking` in the bootstrap profile, but it enrolls no `Tests/UI` file, so the three UI files above most likely stay red on dev. The censused Chunking Lab files (`test_chunking_lab_sample_import_drafts.py`, `test_chunking_lab_edit_publication.py`) avoid it with `@private_profile_test`; TASK-47111's `test_chunking_lab_removal_window.py` uses `@private_profile_test` and `@pytest.mark.bootstrap_profile`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three files pass in CI-like mode on current dev, or each remaining red is triaged with its cause in the task notes
- [x] #2 Each fixed file runs in a PR lane (census entry or lane), so a new red is reported
<!-- AC:END -->

## Implementation Plan

1. Count each file's reds in CI-like mode (`RUN_NO_CONFIG_PATH=1`) on the base; check that no test selects a config of its own.
2. Add a module `pytestmark = pytest.mark.bootstrap_profile` to each file; re-run and give every remaining red its own cause (first `E` line), fixing the real cause without weakening an assertion.
3. Where the `lab_app` fixtures' `get_user_data_dir` patch is refused (`config_source_not_installed`), apply it after the app is built; count `RecoveryRequired` constructions with a temporary recorder to show no refusal is swallowed.
4. Lane each green file in `scripts/ui_pr_gate_census.txt` (whole if serial time < 30 s, else node entries), raise the floor in `scripts/check_ui_pr_gate_census.py`, run all of `Tests/CI`.
5. Run each file whole 3x at -n 4 CI-like; ruff, ruff gate, preflight, the PR's light-job selection.

## Implementation Notes

All three files now carry a module `pytestmark = pytest.mark.bootstrap_profile` (none selects a config of its own; the screen file only reads `TLDW_CONFIG_PATH` for an optional capture). The marker alone fixed the results file, not the other two: their `lab_app` fixtures replaced `tldw_chatbook.config.get_user_data_dir` before `_build_test_app()`. That uninstalls the guarded getter, so the app build refused (`config_source_not_installed` from `TTS/adapter_bootstrap.py`'s module-level import, 4 nodes) and `load_settings` refused the moved data dir (`config_directory_selection_changed`, 22 nodes). Both fixtures now patch after the build; the Lab reads `config.get_user_data_dir` lazily (`app_lifecycle.get_chunking_lab_coordinator`), so its store still lands under `tmp_path`. One node had a third cause: `test_forced_app_crash_recovers_committed_invalid_draft_and_result`'s child patched before its own build too and exited 1 before its checkpoint (stderr captured with a temporary probe: `config_source_not_installed`). It now patches after the build as well. No assertion changed.

CI-like (`RUN_NO_CONFIG_PATH=1`, -n 4), before -> after on this base (ec152eacfc):
- `test_chunking_lab_results.py`: 14 failed, 3 passed -> 17 passed
- `test_chunking_lab_screen.py`: 2 passed, 26 errors -> 28 passed
- `test_chunking_lab_recovery_flow.py`: 21 errors -> 21 passed (after the fixture fix alone, 1 failed: the crash child)

On dev 0ce558242b (worktree detached there, these three files applied, then restored): before 14 failed, 5 passed, 47 errors, all 58 `E` lines `raw_source_selection_changed`; after 66 passed. A temporary `RecoveryRequired.__init__` recorder (TASK-42472 recipe) counted 0 refusals over the 66 nodes on dev and over the 49 screen/recovery nodes on the base; its control (old fixture order, one node) recorded 1. Stability: each file whole 3x at -n 4 CI-like, 17/17, 28/28, 21/21 every run.

Laning: serial CI-like at load 15-17, results 11.7 s (censused whole), screen 82.0 s and recovery flow 57.1 s (one node per test function: 22 + 16 entries, 0.2-9.7 s each, the viewport workflow's three sizes 25.0 s together). Floor 3223 -> 3262 in `scripts/check_ui_pr_gate_census.py`; checker OK; all of `Tests/CI` 2459 passed, 2 skipped.

The PR's light-job selection (73 targets, CI-like): 153 passed, 33 failed. All 33 are in `Tests/UI/test_library_crit8_polish_shell.py`, which this branch does not change; the selection runs it whole because one of its tests imports `settle_lab` from the screen file. It is red the same way with the base's versions of the three files (33 failed, 2 passed, all `raw_source_selection_changed`) and on no lane. With the marker it still has 5 reds for three other causes, so it was filed as TASK-47516; the coordinator then folded TASK-47516 into this branch (its notes have the per-cause evidence), and the light job was re-run: 104 targets from ec152eacfc, 186 passed, 0 failed.

Files: `Tests/UI/test_chunking_lab_results.py`, `Tests/UI/test_chunking_lab_screen.py`, `Tests/UI/test_chunking_lab_recovery_flow.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`; lesson in `backlog/docs/lessons-testing-evidence.md`.

Review round 1 (2026-12-15): this branch's laned Lab nodes raced under load, and the fixes and evidence are in TASK-47516's notes. Shortcuts focused the editor before the render that enables it; the retry test asserted enabled right after ready; the viewport workflow used a fixed 0.5 s pause for the save dialog; several tests pressed keys right after `focus()`. TASK-47517 tracks the one swallowed `config_source_not_installed` refusal that the whole-test `get_user_data_dir` replacement causes in the app's deferred Collections wiring.

First lane run (#4258, 2026-12-17): the three `test_previous_choice_survives_reopen_without_completing_failed_batch` cases failed in UI Fast Lane (4) with `ModuleNotFoundError: No module named 'hypothesis'`. The test imports `_completed` inside its body from `Tests/Chunking/test_lab_state.py`, which imports `hypothesis` at the top; the lane does not install it, and collection never runs a function-level import, so the census check and local runs were green. `_completed` moved to `Tests/Chunking/lab_result_helpers.py` (product imports only), and `test_lab_state.py` imports it from there. Checked: the new module imports with `hypothesis` blocked by a meta-path finder; `test_lab_state.py`, `test_lab_recovery.py` and the three cases pass (102 passed, -n 4 CI-like). Lesson extended in `lessons-testing-evidence.md` (child-process entry).

Second lane run (#4258, 2026-12-17): `test_completed_preview_and_invalid_json_survive_reopen` failed once in UI Fast Lane (16) with the typed JSON lost. That is a product race, not a test one: a render reloaded the old draft before the editor's change was handled. Fixed and pinned under TASK-47537.
