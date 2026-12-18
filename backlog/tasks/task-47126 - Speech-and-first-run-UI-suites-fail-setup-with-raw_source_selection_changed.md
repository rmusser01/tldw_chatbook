---
id: TASK-47126
title: Speech and first-run UI suites fail setup with raw_source_selection_changed
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 18:05'
labels:
  - tests
  - ci
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while verifying TASK-47110. At c44b958915, the following files fail at their first config read: `Tests/UI/test_speech_playground_pane_lifecycle.py`, `test_speech_profile_navigation.py`, `test_speech_tts_settings_ownership_closeout.py`, `test_studio_tts_preferences.py`, `test_stts_settings_widget.py`, `test_first_run_wizard_stray_navigation.py` and `test_workspace_project_index_settings.py`. The error is `RecoveryRequired("raw_source_selection_changed")` from the guarded config loader (`Backup_Recovery/raw_participants.py:375`). The config participant was registered for the bootstrap profile, but `Tests/conftest.py::isolate_test_environment` redirects each test to `tmp_path/test_data/config/config.toml`. The same red reproduces with `RUN_NO_CONFIG_PATH=1`, the CI-like mode, and on Linux CI (#4214's light job, run 49247588640). No CI lane runs any of these files: none is in `scripts/ui_pr_gate_census.txt` or named in `.github/workflows/`. The light job runs a PR's changed test files in full, so any PR that touches one of them is blocked. The precedent fixes are TASK-45911, TASK-45970 and TASK-45973: keep the bootstrap profile (the `keep_bootstrap_profile` set, or the `bootstrap_profile` marker), or select an own source with `select_config_source` where a test re-selects config. `Tests/UI/test_first_run_wizard_live_contract.py` (46 reds, same signature) is left to TASK-34330, which owns that suite.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed file is green in a plain worktree run, or each remaining red is triaged with its cause in the task notes
- [x] #2 No file is admitted by weakening a storage, ACL or config-participant check
<!-- AC:END -->

## Implementation Notes

Fixed on arch/bl-five-views-removal (TASK-47110 review round 1). Each file got a module `pytestmark = pytest.mark.bootstrap_profile` with a comment naming the signature. The shared bootstrap config is restored after every such test (`_restore_bootstrap_profile_config`, TASK-36478), and none of these files re-selects config except the one node noted below. The counts are reds with `RUN_NO_CONFIG_PATH=1`, xdist `--dist loadfile`, before at dc0914ab6b and after the change:

| File | Before | After |
|---|---|---|
| test_speech_playground_pane_lifecycle.py | 110 | 0 |
| test_speech_profile_navigation.py | 34 | 0 (macOS; not laned, see below) |
| test_speech_tts_settings_ownership_closeout.py | 10 | 0 |
| test_studio_tts_preferences.py | 2 | 0 |
| test_stts_settings_widget.py | 1 | 0 |
| test_first_run_wizard_stray_navigation.py | 3 | 0 |
| test_workspace_project_index_settings.py | 3 | 0 |

`test_speech_profile_navigation.py` is not in a PR lane. #4257 laned it as newly green, and the merge queue's required check then failed twice on Linux CI. Ten tests failed at `repository.open()` with `ProfileRepositoryError: operation_failed` (run 50119454291); on macOS the file gave 36 passed. The file was taken back out of the lane on 2026-12-18, and the Linux failure is TASK-47545.

The marker does not apply to the three project-index reds: they are `@private_profile_test` children with causes of their own, fixed on the test side.
- `test_actual_settings_card_enable_build_clear_preserves_library[textual-dark-size0|textual-light-size1]` saved its screenshots into `.superpowers/sdd/...`. That directory is gitignored and exists only in its author's checkout, so every other run failed with `FileNotFoundError`.
- `test_mounted_legacy_management_clear_needs_no_upgrade_space` proved its small cache cap by expecting `service.status(key)` to raise `index_cache_limit`. Since 729a512a21 (2026-12-07), `status` reads without migrating, so it never raises.

Dev fixed both in 1696c15a63 (screenshots under `tmp_path / "screenshots"`; the cap probed through `service._store(key)`) before this branch was rebased onto 5bc953255f (2026-12-17). The rebase kept dev's versions, so this task adds only the module marker to that file.

**Round 2.** These closed the two reds that the marker left:
- `test_speech_tts_settings_ownership_closeout.py::test_first_time_audio_cpp_setup_lab_generation_and_console_handoff` selected a second config (`TLDW_CONFIG_PATH` plus cache resets), which the guarded loader refuses under any profile. Under the module marker it now starts from an empty copy of the bootstrap profile's own config (`config_module.get_cli_config_path()`), which `_restore_bootstrap_profile_config` restores after the test (TASK-36478), as other bootstrap tests that write config do. Every assertion is unchanged, including the persisted TOML read back from that file. Commit 6460d72062.
- `test_first_run_wizard_stray_navigation.py::test_navigation_resumes_once_the_wizard_leaves_the_stack` was a product race, fixed by TASK-47128 (commit cdf8291938).

With `RUN_NO_CONFIG_PATH=1` every listed file is now green (the "After" column above). No storage, ACL or config-participant check was weakened: the marker selects the existing bootstrap profile, and the one config-writing test writes to the profile that is restored after it.

**Round 3 (TASK-47110 review 3).**
- *Census:* the files that run within the census's 30 s per-entry budget whole (serial, `RUN_NO_CONFIG_PATH=1`) are laned whole: Studio TTS preferences, first-run stray navigation, STTS settings widget and the speech TTS settings ownership closeout. Speech profile navigation was laned whole too, then taken back out (TASK-47545, above). The playground lifecycle and project index settings files run over the budget, so only their TASK-47110 pins are laned, by node.
- *Speech profile navigation flakes:* the file flaked under load. One cause was a product race in `STTSProfileLibrary`, fixed under TASK-47110 (`_live` is now removal-aware). The other two were test-side waits that read a child before it was composed, now fixed. Afterwards it passed 6 of 6 loaded runs.

**Rebased onto dev 8be92076be, then 9408f19d0d (2026-12-18).** Dev fixed two of these files on its own, so the branch now keeps dev's versions:
- `test_speech_profile_navigation.py` was enrolled in `_T45911_FILES` by bdb72f57ff, and `test_speech_tts_settings_ownership_closeout.py` by c8077992c5. That conftest list keeps the bootstrap profile by file name, so this branch's module marker on those two files was redundant and is dropped. The marker stays on the other five.
- c8077992c5 also fixed `test_first_time_audio_cpp_setup_lab_generation_and_console_handoff` as Round 2 did: it writes its empty config into the bootstrap profile's config, read from `TLDW_CONFIG_PATH`. Dev's version is kept.
- 51766d09ad added the same Back-button wait as Round 3 to the single-flight test, and also waits for the request worker. Dev's version is kept.
- The branch's other waits stay: the blends heading, the profile table, and the composed Speech provider control.
- 76ac2f6639 guarded the profile library's page request with `self._pruning or self._closing`. Since TASK-47110's removal-aware `_live` already folds in both flags, the guard is trimmed back to `if not self._live:`. Dev's test for it, `test_profile_library_page_request_is_inert_once_removal_has_begun`, still covers both flags.
