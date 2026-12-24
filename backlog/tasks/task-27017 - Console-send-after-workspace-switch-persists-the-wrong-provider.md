---
id: TASK-27017
title: Console send after workspace switch persists the wrong provider
status: Done
assignee: []
created_date: '2026-09-01 19:04'
labels:
  - console
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deterministic red on dev, found while baselining the tray recompose work and re-verified at 3f30fb686: test_console_send_after_workspace_switch_persists_to_selected_workspace expects the selected workspace's session to carry provider llama_cpp and gets openai -- 0 passed / 5 failed of 5 alone with -p no:randomly, identical on pristine dev and feature branches, so it is a real behavioural drift in session-settings provider derivation after a workspace switch, not a flake and not test infrastructure. Recorded on TASK-25715's ledger as finding 5; this task gives it an owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes, or the intended provider-derivation behaviour after a workspace switch is re-decided and the test updated to pin it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the test alone on current origin/dev and record how it fails.
2. Trace the openai-vs-llama_cpp symptom through dev's history (the test's fixture and the product's provider source for new sessions).
3. If it still fails, fix the cause it now fails on, following the precedent its sibling tests set; otherwise report it stale.
4. Repeat the test with the fix to separate a real failure from machine-load timing.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The filed symptom (openai instead of llama_cpp) is stale, and was a test-fixture drift, not a product one. 1df0c4cb4f (2026-07-27) removed `chat_api_provider_value` from tldw_chatbook entirely (grep at 3f30fb686, the sha this task was re-verified on, finds no reference), so the test's `app.chat_api_provider_value = "llama_cpp"` set an attribute nothing read, and the Workspace B session took the saved config default, openai. 149acda36b (PR #2707, TASK-32817 AC #5, 2026-09-18) re-decided the fixture: capture-gateway consumers persist provider defaults before mount (`_configure_native_ready_console`), because new sessions read saved defaults (`console_runtime._default_session_settings_for_app` -> `default_console_session_settings(_provider_config_for_app(app))`). Its red log is Docs/superpowers/qa/2026-09-18-console-capture-gateway/workspace-default-consumer-red.txt.

On origin/dev 647f3e6484 the test still failed, for a different reason: since e7e70c2278 (TASK-39147, 2026-11-07) `_build_console_send_test_app` saves config at setup, and under the per-test profile redirect that save fails closed in config admission (`RecoveryRequired`, assert at test line 222) before the test body runs. Fix: the per-node `bootstrap_profile` marker, the same fix this file's other config-saving tests got for the same failure (5149234414, TASK-33628.2; e834b627e1, TASK-33620.15.1). Product code unchanged.

Verified (Windows, private-profile runner, base 647f3e6484): unmarked, 2 of 2 runs fail at setup with RecoveryRequired. Marked, the provider assertion (`active_session.settings.provider == "llama_cpp"`) and the workspace assertions passed in 6 of 6 runs. The whole test passed in 2 of them. The other 4 failed later, at `_wait_for_reply`'s 4 s budget, with the reply still "Generating..." while machine CPU was at 99% from other sessions. Repeating the node inside one process fails by design (the shared bootstrap data home already holds "Workspace A"). The file's other marked tests fail in the same load-timing way with and without this test selected (5-6 of 14), so the marker does not cause them.

Probe (not committed): with `_wait_for_reply`'s budget temporarily raised from 80 to 1200 polls, the marked test passed 1 of 1 (call 27 s at 99% CPU), so the send completes and the 4 s failures are load timing.

Review fix (rebased onto dev `dbac09a11f`): switched the node from `@pytest.mark.bootstrap_profile` to `@private_profile_test` (taking `request`, matching sibling tests in `Tests/UI/test_console_native_chat_flow.py`) so its config writes and `ws-a`/`ws-b` workspace registry mutations stay isolated in a per-test profile instead of polluting the shared bootstrap `tldw_chatbook_workspaces.db` across tests or repeated runs. Verified passing cleanly at the test's unmodified 4 s `_wait_for_reply` budget: 2/2 passed alongside `test_console_successful_send_does_not_leave_empty_send_tooltip` (39.83s) and 1/1 passed on immediate repeat (22.79s).

Rebased onto dev `3386f816d3`: `test_console_send_after_workspace_switch_persists_to_selected_workspace` moved during the `test_console_native_chat_flow.py` split into `Tests/UI/test_console_native_chat_flow_workspace.py`; applied `@private_profile_test` + `request` there and verified all 61/61 tests in `Tests/UI/test_console_native_chat_flow_workspace.py` pass cleanly.

Files: Tests/UI/test_console_native_chat_flow_workspace.py (`@private_profile_test` decorator + `request` parameter).
<!-- SECTION:NOTES:END -->
