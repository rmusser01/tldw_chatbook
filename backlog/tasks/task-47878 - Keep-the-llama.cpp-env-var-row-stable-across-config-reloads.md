---
id: TASK-47878
title: Keep the llama.cpp env-var row stable across config reloads
status: Done
created_date: 2026-12-19 21:21
labels:
- settings
- providers
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Env var row read 'No credential required · not used' then later 'LLAMA_CPP_API_KEY · not set': a keyless save deletes api_key_env_var (Chat/provider_setup_persistence.py:1315) but a reload merges the template's api_key_env_var back (config.py:3976-4000; default_config.toml:1186-1187).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The row reads the same before and after a config reload for a keyless llama.cpp setup
- [x] #2 Env-var detection via the registry's candidates still works
- [x] #3 Regression test covers save then reload
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace and record the cause, then a failing test: keyless llama.cpp save, reload, Settings' Env var value read before and after must match; the untouched template still names and reads LLAMA_CPP_API_KEY (AC#2).
2. Fix at the reader: `SettingsScreen._provider_credential_env_var` returns "" when the table's `credential_source` is "none" (net-zero lines; settings_screen.py has a size ratchet). Rejected: commenting the template line (breaks registry env detection and byte pins), writing an empty name on save (churns many exact section pins), fixing the config merge (config.py at budget).
3. Update settings.md's Env var paragraph.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Cause traced on base 64e6b4b137: a keyless save writes `credential_source = "none"` and deletes `api_key_env_var` (`Chat/provider_setup_persistence.py:1315-1316`); the next load merges the shipped template's `api_key_env_var = "LLAMA_CPP_API_KEY"` back (`config.py:3976-4000`, `_merge_user_config_over_shipped_defaults`; `Config_Files/default_config.toml:1186-1187`), and Settings' Env var field reads that key unconditionally (`UI/Screens/settings_screen.py:15273`, `_provider_credential_env_var`). The credential check already ignores the name under "none" (`resolve_provider_credential`), so only the row changed.
Fix at the reader, net-zero lines in the ratcheted settings_screen.py (35046): `SettingsScreen._provider_credential_env_var` returns "" for a table whose `credential_source` is "none", so the Env var row reads the same before and after a reload (the merge still restores the template's name in memory; nothing reads it under "none").
- AC#2: an untouched template table still names and reads `LLAMA_CPP_API_KEY` (`provider_credential_source` gives `env:LLAMA_CPP_API_KEY` with the variable set); the registry candidates and the config merge are unchanged.
- Rejected: commenting out the template line (breaks registry env detection and the template byte pins), writing an empty name on keyless save (churns many exact section-value pins), changing the merge in config.py (at its size budget).
- Test: `Tests/Wizards/test_first_run_setup_integration.py::TestWizardAtomicProviderHandoff::test_keyless_llama_cpp_env_var_row_reads_the_same_after_reload` (real TOML save then `_reload()`); red on base with `'' == 'LLAMA_CPP_API_KEY'` after reload.
- Docs: `Docs/User_Guide/settings.md` (Env var paragraph: it said the name shows again after a restart).
- Settings provider suites: 13 reds in `test_settings_provider_switch_atomic.py`, `test_settings_provider_keyboard_journeys.py` and `test_settings_provider_test_draft.py::test_t_hotkey_does_not_run_test_while_input_focused` fail identically on base sources (`RecoveryRequired: raw_source_selection_changed`, same 13 node ids); `test_settings_provider_key_check.py`'s two reds passed re-run alone.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
