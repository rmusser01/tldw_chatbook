---
id: TASK-47511
title: Chunking Lab UI suites fail at setup under the per-test config redirect
status: In Progress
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
- [ ] #1 The three files pass in CI-like mode on current dev, or each remaining red is triaged with its cause in the task notes
- [ ] #2 Each fixed file runs in a PR lane (census entry or lane), so a new red is reported
<!-- AC:END -->

## Implementation Plan

1. Count each file's reds in CI-like mode (`RUN_NO_CONFIG_PATH=1`) on the base; check that no test selects a config of its own.
2. Add a module `pytestmark = pytest.mark.bootstrap_profile` to each file; re-run and give every remaining red its own cause (first `E` line), fixing the real cause without weakening an assertion.
3. Where the `lab_app` fixtures' `get_user_data_dir` patch is refused (`config_source_not_installed`), apply it after the app is built; count `RecoveryRequired` constructions with a temporary recorder to show no refusal is swallowed.
4. Lane each green file in `scripts/ui_pr_gate_census.txt` (whole if serial time < 30 s, else node entries), raise the floor in `scripts/check_ui_pr_gate_census.py`, run all of `Tests/CI`.
5. Run each file whole 3x at -n 4 CI-like; ruff, ruff gate, preflight, the PR's light-job selection.
