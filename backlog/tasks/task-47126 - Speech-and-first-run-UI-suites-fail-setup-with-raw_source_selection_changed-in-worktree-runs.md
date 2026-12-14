---
id: TASK-47126
title: Speech and first-run UI suites fail setup with raw_source_selection_changed in worktree runs
status: To Do
assignee: []
created_date: '2026-12-14 18:05'
labels:
  - tests
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while verifying TASK-47110. At base c44b958915, in a plain worktree run under the scratch-profile runner (`.worktrees/_arch-sdd/run.sh`, xdist -n 4), 99 nodes in seven files failed identically with and without TASK-47110's product change: `Tests/UI/test_first_run_wizard_live_contract.py` (46), `test_speech_profile_navigation.py` (34), `test_speech_tts_settings_ownership_closeout.py` (10), `test_first_run_wizard_stray_navigation.py` (3), `test_workspace_project_index_settings.py` (3, private-profile children), `test_studio_tts_preferences.py` (2), `test_stts_settings_widget.py` (1). 85 of them stop before any assertion with `RecoveryRequired("raw_source_selection_changed")` from the guarded config loader (`Backup_Recovery/raw_participants.py:375`): the config participant was registered for the bootstrap profile and the per-test redirect in `Tests/conftest.py` selects `tmp_path/test_data/config/config.toml`. This is the admission signature the conftest's keep-bootstrap-profile list already documents for other suites. `Tests/UI/test_speech_playground_pane_lifecycle.py` run whole is 110 failed / 34 passed: 107 nodes stop in the pane's `compose` config read with the same error (also with `RUN_NO_CONFIG_PATH=1` for the two nodes tried), and 3 time out (`test_unrelated_catalog_failure_does_not_detach_in_flight_profile_voice_token`, `test_configuration_change_detaches_cancellation_resistant_profile_voice_gate`, `test_configuration_change_for_unrelated_provider_does_not_detach_profile_voice_token`, reproduced at base). TASK-47110's new node there patches `_cli_setting` to stay off the loader. The rest were 6 `ProfileRepositoryError: operation_failed`, 4 `assert False` at `test_first_run_wizard_live_contract.py:186` and 1 axis-dict mismatch at `test_studio_tts_preferences.py:580`; their causes were not qualified. Whether CI's lanes run these files was not checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed file is either green in a plain worktree run or each remaining red is triaged with its cause in the task notes
- [ ] #2 No file is admitted by weakening a storage, ACL or config-participant check
<!-- AC:END -->
