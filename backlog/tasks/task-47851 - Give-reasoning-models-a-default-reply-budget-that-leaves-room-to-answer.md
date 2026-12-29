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
- [x] #2 An explicit user Max tokens is never overridden, even one equal to the shipped 4,096: a chat tells the value it set from an inherited one by presence, not by value (a 4,096 hand-edited into `[api_settings.<provider>]` cannot be told from the template's and is the documented exception). Corrected in A2 review round 1: the old wording was ticked while a chat set to 4,096 was sent 32,768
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
- AC#2: a Max tokens set as a model default, as a saved Console default or in Console Behavior is sent as is, even 4,096. (This said "on the chat ... tests pin every layer"; the chat layer was decided by value, so it was wrong; see review round 1 below.) Ceiling (decision): a hand-edited 4,096 in the provider table is indistinguishable from the template's and is replaced too, as first_run_setup_state's `_TEMPLATE_DEFAULT_*` precedent treats template values.
- Hosted presets are never touched (they have their own output caps).
- Fit with TASK-47844: `ChatReplyBudgetExhaustedError(budget=)` names the budget the request carried ("used its whole 32,768-token Max tokens budget thinking. Raise Max tokens above 32,768 ..."), passed at the gateway's two raise sites and the generic local transport's two; without a known budget the copy is unchanged. The direct route caps an unverified window's reply, so the copy names the wire value, not the setting.
- Tests/conftest.py's ledger reset now also clears the two process-wide reasoning stores (TASK-47850's and this one's).
- Size pins: see the 2026-12-26 entry below (the pin this line named was superseded by the rebase onto P0).
- Docs: Docs/User_Guide/settings.md (the max-tokens paragraph).
- Tests: Tests/Chat/test_reasoning_reply_budget.py (17). Before the fix: the reasoning-server and window cases failed (`4096 == 8192`, AttributeError on the budget constant).
- Verification (2026-12-21, fix/console-ux-A2-reasoning on cea07dab0e): 13 related files at -n 3, 514 tests, 3 red: test_a_stream_stall_has_its_own_category (TASK-47852's deliberate copy change, updated there), and test_only_the_builder_constructs_a_selection_from_session_settings and test_only_fireworks_restricts_reasoning_effort_levels, both red on base cea07dab0e.

A2 review round 1 (2026-12-21):
- MAJOR, fixed: a chat set to 4,096 was sent 32,768. The THIS_CHAT layer was decided by value equality with the default chain, so a chat's own 4,096 read as the provider table's. Decision: record presence. `ConsoleSessionSettings.explicit_fields` names the generation fields the user set on this chat; `committed_explicit_fields` (Chat/console_settings_apply.py) adds a dirty field the user typed or picked and drops one that went back to Inherit, and `commit_console_settings_live` (the one commit both surfaces use) stores it. The resolver counts a field in `explicit_fields` as THIS_CHAT whatever its value. A re-derive (a new provider/model pair, Use saved defaults) starts from the defaults snapshot, so it drops the marks.
- Persistence, no schema change: a sibling metadata key `console_generation_explicit_fields` next to the strict v1 `console_generation_settings` snapshot (omitted when empty), so older builds still parse v1 unchanged; restore (`hydrate_console_generation_settings`) reads it back.
- The field now says what is sent: an inherited Max tokens on a known reasoner shows Source "auto · 32,768" and the help line "Sends 32,768 for this reasoning model; a value you type is sent as typed." (The 18-cell Source column cannot hold the whole phrase, so the help line carries the rest.) A typed value equal to the default reads "edited *".
- Size: console_session_settings.py +15 (pinned below), console_chat_store.py +2 and console_settings_modal.py +4, both under their unchanged pins.
- Tests: Tests/Chat/test_reasoning_reply_budget.py (+4: a chat's 4,096 is sent as 4,096; Apply records a typed field and keeps it on a later untouched Apply; the marks survive a save and restore with v1 unchanged; the row learns the budget) and Tests/UI/test_console_settings_reasoning_max_tokens.py (mounted: inherited shows auto · 32,768, a typed 4,096 is the chat's own, a chat that set 4,096 reads "this chat"). The chat-4,096 test failed before the fix (32768 != 4096).
- Docs: Docs/User_Guide/settings.md, the max-tokens paragraph ("even 4,096 (tests pin every layer)" replaced).
- Verification (2026-12-21, fix/console-ux-A2-reasoning on 53fd57d46c, the whole review round): 19 affected files at -n 3: 2,115 passed; the 23 reds in Tests/UI/test_console_thinking_disclosures.py (RecoveryRequired raw_source_selection_changed from the transcript's config read) are the same 23 on base cea07dab0e, and test_console_context_window's 5 were the URL change, updated (53 pass). 16 more files that touch `/props` or the settings snapshot: 1,312 passed, 5 red, all 5 red on base. Size ratchets 297 passed; ruff --select F clean; ruff_gate exit 0; markup check OK; preflight passes after a reviewed `--write` of the diagnostic inventory (console_provider_support.py's one debug call was only re-wrapped, same text and argument).

A2 review round 2 (2026-12-21):
- Minor, fixed: the v1 `console_session_settings` snapshot did change: its four writers (console_chat_store, chat_persistence_service, console_chat_fork, console_persona_assignment) spread `asdict(settings)`, which now carried `explicit_fields`. They all write `console_settings_v1_values(settings)` (console_session_settings.py), the v1 fields only (`_V1_FIELD_NAMES`), and the v1 parser is exact again over those fields, as older builds are. Test: test_the_written_v1_snapshot_keeps_its_exact_shape (through `update_conversation_console_session_settings` on a real DB; failed with the old asdict writer). Tests/Chat/test_local_server_discovery.py built its v1 body with asdict and now uses the helper.
- Minor, documented: a chat saved before this change has no record of which fields it set, so a stored 4,096 reads as inherited and gets the reasoning default. Comparing values stays the rule for those chats, since old snapshots store every resolved value and presence cannot be inferred. Docs/User_Guide/settings.md says to set Max tokens again on such a chat to keep a 4,096 cap.
- Size: console_session_settings.py +10 (pinned below).
- Verification (2026-12-21, review round 2 on 9def8035ca): 24 affected files at -n 3 (reasoning, gateway, window, hydration, metadata, persistence, fork, persona assignment, workspace pin, settings snapshot, turn grouping, live tail, Chat settings): 2,881 passed, 2 red, both red on base cea07dab0e (test_settings_active_compaction_close_anyway_keeps_provider_work_running_and_reopens_fresh, test_skip_pin_preserves_the_approved_match_for_reading). Size ratchets pass; ruff --select F clean; ruff_gate exit 0; markup check OK; preflight passes.
PR #4333 merge-gate review fixes (2026-12-26):
- Important 1, fixed: the auto budget was held to half the window only while a window record was fresh (the 60 s send-outcome record, or a llama.cpp `/props` n_ctx), so a vLLM reasoner's follow-up after that record expired, or a model whose window came from a saved Context window override, was sent 32,768. The selection now marks an auto budget (`ConsoleProviderSelection.max_tokens_auto`, carried by `_detached_selection`), and `resolve_for_send` holds it to the window it attaches (`reasoning_budget_within`, console_provider_support.py): half that window, never under 4,096. A value the user set is never touched. Chat settings' Max tokens row applies the same bound with the window its Model row shows once that window is known, so the field still names what is sent. Tests (Tests/Chat/test_reasoning_reply_budget.py): test_a_follow_up_send_keeps_the_bound_after_the_window_record_expires (before: 32,768 sent; after: 16,384), test_a_saved_context_window_override_bounds_the_auto_budget (before: 32,768; after: 16,384), test_the_gateway_never_bounds_a_value_the_user_set (passes before and after: the guard against over-reach); Tests/UI/test_console_settings_reasoning_max_tokens.py::test_the_field_names_the_budget_a_known_window_bounds (before: "auto · 32,768"; after: "auto · 16,384"). Decision: the user override reaches the send as the "model catalog" window `cached(target)` returns (the Settings override is a model-capabilities entry); `prepare_chat_request`'s `context_window_override_tokens` has no production caller, so nothing else needed the bound. Docs/User_Guide/settings.md says which window bounds it.
- Important 2, fixed: Backup_Recovery's metadata allowlist (`_metadata`, Backup_Recovery/mobile_content_settings.py, the only such allowlist in Backup_Recovery and DB) refused a chat carrying `console_generation_explicit_fields` with `unknown_conversation_metadata`. It now accepts the key only beside a valid v1 snapshot and only as its writer stores it: a non-empty, sorted, duplicate-free list of known field names; anything else raises `invalid_generation_explicit_fields`. Tests (Tests/Backup_Recovery/test_mobile_content_settings.py): test_a_chats_own_generation_fields_carry_through_consolidation (before, on 6a0eedd8a1 with the corrected seed: a `native_content_invalid` blocker; after: passes), test_the_generation_negative_controls_differ_only_in_the_fields_record (before: `unknown_conversation_metadata`; after: passes), and seven malformed values added to test_unknown_native_metadata_never_becomes_accepted_defaults (no v1 key, an unknown name, unsorted, duplicated, a number, empty, a string).
- Minor 5, fixed: the `reasoning_max_tokens_default` wrapper is gone; the one function is public under that name.
- Verification: see TASK-47850's 2026-12-26 entry.

PR #4333 review round 2, 2026-12-27:
- The Max tokens row bounded the auto budget by a verified window only, while the gateway also bounds it by an estimated one and then applies `estimated_window_reply_cap`, so before confirmation it could name more than was sent. `reasoning_max_tokens_default` now applies the same two functions (`window_verified=False`); an estimate of unrecorded standing is still left to the send. Test: Tests/UI/test_console_settings_reasoning_max_tokens.py::test_an_unverified_window_bounds_the_named_budget_as_the_gateway_does (failed first).
- Docs: Docs/User_Guide/settings.md (the max-tokens paragraph).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
