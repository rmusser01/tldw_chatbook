---
id: TASK-47851
title: Give reasoning models a default reply budget that leaves room to answer
status: Done
created_date: 2026-12-19 21:10
labels:
- providers
- agents
priority: high
assignee:
- '@claude'
updated_date: 2026-12-21 17:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Max tokens defaults to 4096 for every model; a llama.cpp reasoning model spent all of it on reasoning_content and returned no reply (finish_reason length). The server advertises reasoning support (chat_template_caps supports_reasoning_effort, reasoning_content deltas). Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A model known to reason (server-reported capability or observed reasoning output) gets a default Max tokens large enough to think and answer, bounded by the known context window
- [x] #2 An explicit user Max tokens is never overridden
- [x] #3 Regression tests cover reasoning and non-reasoning defaults
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the 4096: default_config.toml [api_settings.llama_cpp] max_tokens = 4096 -> the Console default chain's PROVIDER_SCALARS layer (console_session_settings._console_default_layers / build_default_console_session_settings) -> the send selection (console_chat_controller.build_console_provider_selection_from_settings) unchanged.
2. Know when a model reasons: the /props reads record supports_reasoning_effort/levels and the server window by endpoint (TASK-47850's store); the store's thinking funnel (replace_message_thinking) records provider/model pairs seen thinking.
3. At the send selection, replace only the provider table's template 4096 (PROVIDER_SCALARS layer) for a self-hosted model known to reason with 32,768, at most half the known window, never below the factory value. A chat, model-default, saved-default or Console Behavior value is never touched.
4. Fit TASK-47844's copy: the length-stop error names the budget the request carried, so 'raise Max tokens' says above what.
5. Tests: reasoning (probe, observed) and non-reasoning defaults, window bound, every explicit layer, hosted untouched; copy with the budget.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the shipped template's `[api_settings.llama_cpp] max_tokens = 4096` (tldw_chatbook/Config_Files/default_config.toml:1195, the same 4096 every provider table carries) enters the Console default chain as the PROVIDER_SCALARS layer (Chat/console_session_settings.py:1229) and the send selection carried it unchanged (Chat/console_chat_controller.py `build_console_provider_selection_from_settings`, `max_tokens=settings.max_tokens`). Nothing knew the model reasons, so a Qwen 27B reasoning model spent all 4,096 in reasoning_content.

- `reasoning_reply_max_tokens` (Chat/console_provider_support.py), called from the one selection builder (direct and agent routes): while Max tokens is exactly the factory 4,096 AND it comes from the provider table (the layer resolver says PROVIDER_SCALARS) AND the provider is self-hosted AND the model is known to reason, the send carries 32,768, at most half the known window (the `/props` n_ctx recorded with TASK-47850's server store, else a verified window in `CONSOLE_SEND_OUTCOMES`), never less than 4,096.
- Known to reason: the server's `/props` reports `supports_reasoning_effort` (TASK-47850's store, now also holding the window), or this process saw the (provider, model) stream displayable thinking (`note_reasoning_observed`, called from the store's one thinking funnel `replace_message_thinking`; 256-pair cap).
- AC#2: a Max tokens set on the chat, as a model default, as a saved Console default or in Console Behavior is sent as is, even 4,096 (tests pin every layer). Ceiling (decision): a hand-edited 4,096 in the provider table is indistinguishable from the template's and is replaced too, as first_run_setup_state's `_TEMPLATE_DEFAULT_*` precedent treats template values.
- Hosted presets are never touched (they have their own output caps).
- Fit with TASK-47844: `ChatReplyBudgetExhaustedError(budget=)` names the budget the request carried ("used its whole 32,768-token Max tokens budget thinking. Raise Max tokens above 32,768 ..."), passed at the gateway's two raise sites and the generic local transport's two; without a known budget the copy is unchanged. The direct route caps an unverified window's reply, so the copy names the wire value, not the setting.
- Tests/conftest.py's ledger reset now also clears the two process-wide reasoning stores (TASK-47850's and this one's).
- Size pin: console_chat_controller.py 29252 -> 29259 (+7, owner decision 2026-10-04).
- Docs: Docs/User_Guide/settings.md (the max-tokens paragraph).
- Tests: Tests/Chat/test_reasoning_reply_budget.py (17). Before the fix: the reasoning-server and window cases failed (`4096 == 8192`, AttributeError on the budget constant).
- Verification (2026-12-21, fix/console-ux-A2-reasoning on cea07dab0e): 13 related files at -n 3, 514 tests, 3 red: test_a_stream_stall_has_its_own_category (TASK-47852's deliberate copy change, updated there), and test_only_the_builder_constructs_a_selection_from_session_settings and test_only_fireworks_restricts_reasoning_effort_levels, both red on base cea07dab0e.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
