---
id: TASK-47853
title: Say when a context-window override stops applying after an endpoint change
status: Done
created_date: 2026-12-19 21:11
labels:
- providers
- ux
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-21 17:56
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A Context window override of 262,144 set for llama.cpp disappeared ('unknown here') after the Endpoint changed, with no message. Dropping it may be correct for a different server, but it happened silently. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Changing the endpoint keeps the override (it is saved per model, so the same model keeps it on any endpoint), and when the new server's model has none the row says the override is saved for the old model (updated 2026-12-21: the override is never cleared on an endpoint change; the trace below shows it is keyed by model, and the live "disappearance" is a differently named model)
- [x] #2 Regression test covers the endpoint change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a Pilot test: llama_cpp + saved model + saved 262,144 override, edit the Endpoint (and Save), staged and saved overrides.
2. Record the cause from the trace and the probe.
3. Keep the per-model override (it is already kept for the same model) and tell the user when the model shown after an Endpoint edit is not the one the override is saved for.
4. Regression tests: the endpoint edit keeps it; the new server's model says where it is saved; a plain model change says nothing new.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: a Context window override is saved per model, `model_capabilities.models.<model>.context_window` (UI/Screens/settings_context_memory.py `model_context_window_state`, read by model id only, and `model_context_window_save_entry`); the endpoint is not part of the key, and nothing clears it on an endpoint change. A Pilot reproduction (llama_cpp, saved model qwen-27b, saved and staged 262,144, Endpoint edited from :8080 to :9931, then Save) kept the override every time: "saved in config", 262144. The live "unknown here" follows a model change: a llama.cpp server serves its model under its own name, and the row for that name read "unknown here · the Console reads it from the server" (settings_context_memory.py:123, settings_screen.py `_context_window_row_copy`) with nothing saying the override was still saved, for the old name.

- Fix: an Endpoint edit remembers the override the card showed (`endpoint_edit_override`, settings_context_memory.py); while the card then shows another model of the same provider with no window, the Context window row adds "· the 262,144 override is saved for qwen-27b, not this model". Returning to that model shows "saved in config" again. A model change without an Endpoint edit says nothing new.
- Decision: overrides stay per model rather than becoming per endpoint. The same model behind another URL is the same window, and a per-endpoint key would drop the user's value exactly when they move a server.
- Relation to TASK-47843's window cache: the Console's probed window is cached per endpoint (`CONSOLE_SEND_OUTCOMES.window_for(provider, model, endpoint)`), the override per model; unchanged here.
- Size: settings_screen.py +7 (the import, the remembered state, the capture in the endpoint handler and the row note), within the stream's final settings_screen.py pin (TASK-47850's 2026-12-26 entry).
- Docs: Docs/User_Guide/settings.md (Advanced ▸ Context window).
- Tests: Tests/UI/test_settings_context_window_endpoint_change.py (3). Negative control: with the note disabled, the new-model test fails with the bare "unknown here · the Console reads it from the server", the live symptom.
- Verification (2026-12-21, fix/console-ux-A2-reasoning): the 3 tests pass.

A2 review round 1 (2026-12-21): the remembered override outlived Revert, Save and a provider switch, so the note could name an Endpoint edit that no longer existed. Decision: one guard where the row is built: when no Endpoint edit is staged (`_provider_draft_value("endpoint") is None`), the remembered override is forgotten. Revert and Save pop the provider draft and a provider switch clears its endpoint key (`_clear_provider_auxiliary_draft_keys`), so all three route through it. Test: test_revert_forgets_the_note_with_the_endpoint_edit (Pilot: Revert ▸ Discard changes, then the new model reads the bare "unknown here" line); it failed first with the stale note. settings_screen.py +2, within the stream's final pin (TASK-47850's 2026-12-26 entry). Docs: Docs/User_Guide/settings.md (Context window).
Verification for review round 1: TASK-47851's review round 1 entry (one run covered the round).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
