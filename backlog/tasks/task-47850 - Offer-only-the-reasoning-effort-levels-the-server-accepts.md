---
id: TASK-47850
title: Offer only the reasoning-effort levels the server accepts
status: Done
created_date: 2026-12-19 21:09
labels:
- providers
- ux
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-21 17:18
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Providers & Models offered none/low/medium/high/xhigh for llama.cpp while the server's /props chat_template_caps listed reasoning_effort_levels low/medium/xhigh and rejected minimal/high/max. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the server reports accepted reasoning-effort levels, the selector offers only those (plus Inherit; None, the thinking-off switch: it is sent as enable_thinking=false, which skips the template's level check, so it is not a level the server lists; and High where the server lists xhigh but not high, labelled "High (sent as xhigh)" and sent as xhigh, the level llama.cpp's Qwen3.8 template treats it as)
- [x] #2 When nothing is reported, today's list is unchanged
- [x] #3 Regression test covers both cases
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the offered list: reasoning_effort_values_sent (Chat/console_provider_support.py) filters the static REASONING_EFFORT_SELECT_OPTIONS through _TEMPLATE_SAFE_EFFORTS; nothing reads chat_template_caps.reasoning_effort_levels.
2. Record the levels a server's /props reports, by server root, from both /props reads in Chat/console_context_window.py (the send-time reasoning metadata read and the window probe the chat-open warm runs).
3. reasoning_effort_values_sent takes the endpoint; with reported levels it offers only those (None, the thinking-off switch, stays); without, the list is unchanged. Settings and Chat settings pass their endpoint.
4. The local wire builders drop a level the server reported it rejects, so the editors' 'not supported here, so it is not sent' stays true.
5. Tests: both cases through reasoning_effort_values_sent fed by a real /props read; the wire drop.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the offered list is `reasoning_effort_values_sent` (Chat/console_provider_support.py:430 on base), which filters the static `REASONING_EFFORT_SELECT_OPTIONS` (UI/Screens/settings_screen.py:1052) through `_TEMPLATE_SAFE_EFFORTS` (console_provider_support.py:130, {low, medium, high, xhigh, none}). Both `/props` readers (Chat/console_context_window.py `read_local_reasoning_metadata` and `ContextWindowCache._fetch_capacity`) read only the tool flags and n_ctx; nothing read `chat_template_caps.reasoning_effort_levels`, so llama.cpp got none/low/medium/high/xhigh and a saved "high" went on the wire.

- Both `/props` reads now record the template's reported levels (and whether it reports reasoning) by server root (`record_server_reasoning_caps`, a 64-entry process store in console_provider_support). A read without levels forgets earlier ones (a restarted server may run another template). The chat-open warm (TASK-47843) runs the window probe, so the levels are known once a chat on that server is opened, not only after a send.
- `reasoning_effort_values_sent(..., endpoint=)` keeps only reported levels. Settings ▸ Providers & Models passes the card's (draft-aware) endpoint, Chat settings its Endpoint field or the provider's configured URL. With no endpoint, or a server that lists nothing, the list is unchanged.
- The send selection (`build_console_provider_selection_from_settings`, the one funnel for direct and agent routes) drops a saved level the server rejects (`server_accepted_effort`, debug log names the level only), so the editors' "not supported here, so it is not sent" stays true.
- Decision: "none" stays offered and sent. It is the thinking-off switch (`enable_thinking=false`), which short-circuits the template's level validation (live-verified note at console_provider_support.py:125). AC #1 updated with this reason.
- Ceiling: endpoints are matched by a normalized URL, so `localhost` and `127.0.0.1` for one server are two keys; a miss shows today's list.
- Size pins: see the 2026-12-26 entry below (the pins this line named were superseded by the rebase onto P0).
- Docs: Docs/User_Guide/settings.md (the Model defaults row).
- Tests: Tests/Chat/test_server_reasoning_effort_levels.py (13): the chat-open probe and the send-time read narrow the list; five "nothing reported" shapes keep it; a later report without levels forgets; the send selection drops "high", keeps "xhigh"/"none", and another server is untouched; Settings' model-default selector. Before the fix: 9 failed (TypeError on `endpoint=`, and `'high' == None` on the send).
- Verification (2026-12-21, fix/console-ux-A2-reasoning on cea07dab0e): with test_strata_providers, test_console_settings_hidden_fields, test_model_config_field_labels, test_settings_kimi_zai, test_console_context_window, test_deepseek_explicit_mode and test_local_reasoning_gateway at -n 3: 270 passed, 8 failed. The 6 test_settings_kimi_zai reds raise RecoveryRequired raw_source_selection_changed and fail identically on base; the 2 context-window reds pass serially.

Diagnostic inventory (reviewed 2026-12-21): the one changed row is Chat/console_provider_support.py, 6 -> 7 calls. It is the new logger.debug in server_accepted_effort, which logs only the dropped effort level (a setting value such as "high"), with no prompt, key or model output. Docs/security/production-diagnostic-inventory.json was regenerated with --write.

A2 review round 1 (2026-12-21):
- MAJOR, fixed: the `/props` store was keyed by server root while a llama.cpp router answers per model, so one model's levels narrowed another's. `_SERVER_REASONING` is keyed (root, model); a read that names no model is stored under (root, "") and is the fallback for a lookup with no exact entry. Both writers pass the model (the window probe's `?model=`, the send-time read), and the send-time read now asks `/props?model=<m>&autoload=false` for llama.cpp, Strata and PolyStrata (Chat/console_gateway_reasoning.py). The send selection filters with the send's own model.
- Model swap: the editors read the store when they build the list; a settings write that changes the target runs the existing window warm, which reads the new model's `/props`, so the list and the next send use that model's levels. Decision: the send-time read stays in the background (task-33081: sends never wait on it); a send before the warm answers carries the chosen level unfiltered, as before any report.
- MAJOR, fixed: "high" was dropped where the server lists xhigh but not high. llama.cpp's Qwen3.8 template treats the two alike, so `server_sent_effort` keeps High and sends xhigh; the editors label it "High (sent as xhigh)" (Chat settings) and "high (sent as xhigh)" (Settings, whose choice labels are lowercase). Re-verification against the walkthrough server was not possible: on 2026-12-21 nothing listened on 0.0.0.0:9931 or 127.0.0.1:9931 (curl 000, no listener), so no `/props` was read and no chat request was sent. The `_TEMPLATE_SAFE_EFFORTS` comment says so.
- Size pins: see the 2026-12-26 entry below.
- Tests: Tests/Chat/test_server_reasoning_effort_levels.py (high kept and sent as xhigh; the Settings label; a two-model router keeps each report apart; a model swap uses the new model's levels; the send-time read names the model), Tests/UI/test_console_settings_reasoning_max_tokens.py (the Chat settings label), Tests/Chat/test_console_provider_gateway.py (the send-time URL now carries ?model=), and Tests/Chat/test_console_context_window.py, whose tests told the two reads apart by the old query-less URL: the four that count window probes take the reasoning read out (`_window_probe_only`), and the single-flight test counts both consumers (2 requests for three sends). Negative controls: a root-only lookup fails the three router/swap tests; removing the alias fails six; removing the Chat settings note fails its label test.
- Docs: Docs/User_Guide/settings.md (the Model defaults row).
Verification for review round 1: TASK-47851's review round 1 entry (one run covered the round).

A2 review round 2 (2026-12-21):
- MAJOR, fixed (a round 1 regression): both `/props` reads record under the model the gateway resolved (a blank-model llama.cpp chat sends `?model=<first /v1/models id>`), while the send selection and the editors looked up the chat's blank model, so a blank-model chat lost the effort filter and the reasoning budget. Decision: `note_server_default_model` remembers, per server, the model a send naming none resolved to (called where llama.cpp resolves it, console_provider_gateway.py); `_report_key` maps a blank lookup to it, and every lookup (`server_reasoning_report`, so the send filter, the budget and both editors) goes through it. Writers keep the key the read named on the wire, so a no-model read is never filed under another model. Test: test_a_chat_with_no_model_reads_the_report_its_send_recorded, through `resolve_for_send` with a blank model; it failed first ('high' sent).
- Minor, fixed: a per-model "no reasoning" dropped its key, so the lookup fell back to a no-model read's report. It is now stored as that model's own negative entry; the no-model fallback applies only to a model with no entry. Test: test_a_model_that_reports_no_reasoning_never_reads_the_no_model_report (failed first: 32768 for "small").
- Minor, fixed: test_overlapping_sends_share_one_reasoning_metadata_refresh counts the reasoning reads through a call-through wrapper and the window probe as the rest: one of each. Negative control: with the in-flight share disabled it fails.
- Size pin: console_provider_gateway.py +2 (the import and the note; owner rule 2026-10-04); the final pin is below.
Verification for review round 2: TASK-47851's review round 2 entry.

A2 review round 3 (2026-12-21):
- Minor, fixed: a blank-model chat's send selection is built before its resolve, so it reads the model a warm resolved, and the warm skipped a chat whose target was unchanged, so after a router reload the next send read the old default model's report. The warm now always re-resolves a chat with a blank Model (`_warm_once`), and that resolve notes the model (the one note site, the gateway's blank-model llama.cpp resolve, which every send and warm goes through). Cost: a `/health` and `/v1/models` GET per open or settings write of a blank-model chat; a fresh window is still not re-probed. Test: test_a_blank_model_chats_send_reads_the_report_its_warm_resolved (runtime warm, then a reload and reopen); it failed first at the reload.
- Minor, fixed: an unread router model read the no-model report (an unknown 8k model was sent 32,768). Decision: that fallback stands only for a one-model server: the blank-model resolve's `/v1/models` listed exactly one model, or no listing is known and no `/props` read answered `"role": "router"` (`_SERVER_ONE_MODEL`; a known listing wins over the router signal). Otherwise the model keeps the factory budget and the full level list until its own read: one under-budgeted send is the lesser harm. Test: test_the_no_model_report_stands_only_for_a_one_model_server (plain, one listed, router role, two listed), replacing round 2's test, which asserted the unread model got the no-model report.
- Minor, fixed: the editors named the server by the Endpoint text as typed, the send by its normalized URL, so a scheme-less `127.0.0.1:8080` missed. `_server_root` now normalizes with `normalize_llamacpp_base_url`, so every caller agrees. Test: test_a_scheme_less_loopback_editor_reads_the_sends_report (failed first).
- Docs: Docs/User_Guide/settings.md (the max-tokens paragraph).
- Verification (2026-12-21, review round 3 on 4e4e5c7bd5): the round 2 file set at -n 3: 2,886 passed, 2 red, the same two that are red on base cea07dab0e (see TASK-47851's round 2 entry). Size ratchets pass; ruff --select F clean; ruff_gate exit 0; markup check OK; preflight passes.
PR #4333 merge-gate review fixes (2026-12-26):
- Minor 3, fixed: the send resolved a server for llama.cpp only, while the editors read the configured URL for every provider, so a llamafile chat with no Endpoint filtered nothing at send time but showed the server's levels in Chat settings. One resolver, `console_send_endpoint` (Chat/console_provider_endpoints.py), now names the server for the send selection (console_chat_controller.py), Chat settings' effort options and Max tokens row (console_settings_field_row.py) and Settings' model-default effort options (settings_screen.py): the chat's Endpoint, else a custom entry's URL, llama.cpp's override chain, or the provider's configured then built-in endpoint, as the gateway resolves them. Test: Tests/UI/test_console_settings_reasoning_max_tokens.py::test_chat_settings_and_the_send_read_one_server_for_llamafile (before: ('high', 4096) sent, the editor showed xhigh; after: passes).
- Minor 4, fixed: AC #1 now states the High -> xhigh alias; the size-pin lines in this stream's notes named pins the final diff does not carry and now point here.
- Minor 6, fixed: the history the `_TEMPLATE_SAFE_EFFORTS` comment carried moves here: on round 1 that llama.cpp b10430 + Qwen3.8 server's `/props` listed only low/medium/xhigh, which is why `server_sent_effort` sends "high" as "xhigh"; the walkthrough server's `/props` (0.0.0.0:9931) could not be re-read on 2026-12-21, it was not running. Source comments that cited "A2 review round N" (console_provider_support.py, console_gateway_reasoning.py, console_generation_settings_metadata.py, console_session_settings.py, console_settings_apply.py, console_turn_grouping.py, console_settings_modal.py, console_settings_field_row.py, settings_screen.py, console_provider_gateway.py) state the code's reason instead; test docstrings name the task whose review round they pin.
- Final A2 size pins against the P0 base f76079a02f (owner rule 2026-10-04, exact): console_chat_controller.py 28,980 (the stream's +15 is gone: the send's endpoint resolution moved to console_send_endpoint); settings_screen.py 34,926 -> 34,958 (+32: the stream's +30, then +2 this round); console_transcript.py 8,536 (+5: TASK-47854 +3, TASK-47855 +2); console_provider_gateway.py 8,377 -> 8,386 (+9, against the P0 head fab9094d5a); console_session_settings.py 4,355 -> 4,380 (+25); console_chat_store.py 22,446 -> 22,450 (+4) and console_settings_modal.py 6,179 -> 6,183 (+4), both under their unchanged pins (22,479 and 6,195).
- Verification (2026-12-26, worktree on 6a0eedd8a1 plus these fixes): the six new tests failed first on the unfixed code (a2fix-red4: 6 failed, 17 passed). The 29-file set (reasoning, gateway, window, selection core, turn context, persistence, guidance readiness, Chat settings, Settings, the four architecture ratchets) at -n 3: 3,115 passed, 24 failed; all 24 also fail on a `git archive` copy of the P0 base f76079a02f (turn custody doubles without `store` (17), selection-core site census (1), guidance display-pair counts (2), `open_recovery_validation` (1), `raw_source_selection_changed` in the persistence regressions (3)), so none is this stream's. Six mobile consolidation tests that failed on 6a0eedd8a1 but pass on the base were this stream's: their seed spread `asdict(settings)` into the v1 body, which now carries `explicit_fields`; the seeds write `console_settings_v1_values` like the production writers, and pass. ruff --select F clean; ruff_gate exit 0; markup check OK; preflight passes.
PR #4333 review round 2, 2026-12-27:
- llama.cpp with `TLDW_CONSOLE_LLAMA_CPP_BASE_URL` or `[console] llama_cpp_base_url_override`: Chat settings passed its Endpoint field, which shows the configured `api_url` as a default, to `console_send_endpoint` as the chat's own, so it read another server than the send. It now passes only the Endpoint the chat sets (`_chat_endpoint`: a typed edit, else the chat's saved `base_url`), and `console_send_endpoint` applies the send's own fallbacks. Test: Tests/UI/test_console_settings_reasoning_max_tokens.py::test_an_endpoint_override_is_the_server_chat_settings_reads (failed first).
- The gateway pin's A2 comment is dated 2026-12-26.
- Verification (2026-12-28, aa9295835e plus these fixes): the two new tests fail on a `git archive HEAD` copy and pass here; Tests/UI/test_console_settings_reasoning_max_tokens.py alone 8 passed; size ratchet 223 passed; the other three architecture files 96 passed; with test_reasoning_reply_budget, test_server_reasoning_effort_levels, core-first and model-change at -n 3: 113 passed, 3 failed, the same 3 (test_server_reasoning_effort_levels) that fail on the HEAD copy. ruff --select F clean; ruff_gate exit 0; markup check OK; preflight passes.
- F4 Settings' model-default effort list had the same fault: it passed the saved URL to `console_send_endpoint` as a chat's own Endpoint. It now passes only an unsaved edit. Test: Tests/Chat/test_server_reasoning_effort_levels.py::test_the_settings_selector_reads_the_server_an_override_sends_to (failed first). That file's three other Settings tests failed with `RecoveryRequired` without the `bootstrap_profile` marker; they carry it now. Size pin: settings_screen.py 34,958 -> 34,961.
- Chat settings' Apply storing the configured URL on a chat is on dev already: TASK-56389.
- All 24 tests of that run's red list also fail on the stack's dev base 548cf60297 and on fab9094d5a (24 failed each, the same set), so they were red on dev and neither P0 nor A2 caused them.
- Verification of the Settings fix (2026-12-28, ed1cc56e29 plus it): the new test fails on a `git archive HEAD` copy and passes here (file alone 26 passed); the four architecture files pass; Tests/UI settings model-default rows, hidden-field blank, Kimi/Z.ai and field-label files at -n 3: 52 passed, 6 failed, the same 6 (test_settings_kimi_zai) that fail on the HEAD copy.
PR #4333 review round 3, 2026-12-28 (rebased onto dev 51c7766b23):
- Important, fixed: round 2 made Chat settings read the server a chat reaches before Apply (its own Endpoint, else the llama.cpp override). Apply stores the Endpoint field's URL even while it shows the configured default (TASK-56389), so the applied chat sends there: with the override on :9931 and `api_url` :8080, a level picked from :9931's list was filtered by :8080 at send, and the Max tokens row named :9931's budget. For a provider pick this was worse than before round 2. The effort list and the Max tokens row now read the server Apply stores (`_applied_endpoint`: the field, else its default), as before round 2; the round-2 window cap on the Max tokens row stays, as does the F4 change. TASK-56389 gains the provider-pick case and an AC that these two rows follow the send once Apply stops storing an unedited default. Test: `test_chat_settings_reads_the_server_apply_stores` (two servers with different levels and windows; the list, the row and Apply's draft name the same one) replaces round 2's override test. User Guide settings.md says which server is read and that an applied llama.cpp chat stops following the override.
- Review of that fix (Minor, fixed): `_applied_endpoint` fell back to the configured URL when the field was cleared, but Apply stores a cleared field blank and the send then reads the override. It now returns the field as it reads, and the default only while the field is not mounted. (Nit, fixed: a typed Endpoint re-listed the Max tokens row but not the effort list; it now re-lists both.) Test: `test_an_edited_endpoint_is_the_server_chat_settings_reads` (cleared: Apply stores blank and both rows read the override; typed: both read the typed server); red before.
- Nit, fixed: the console_transcript.py pin is 8,534 (dev 8,529 +5), exact.
- Nit (F4 list after Save with an override set), no change: settings.md already states it.
- P0's `test_the_warm_keeps_no_raw_key_and_a_bounded_memory` (PR #4319 review, 2026-12-26) counts window probes but lacked this stream's `_window_probe_only` fixture, so on this stack it counted the reasoning read's same `/props` request and failed (each model twice). It takes the fixture now, as the other four probe-counting tests do.
- Verification (2026-12-28, code of 8dc7d55e47 on dev 51c7766b23): preflight, `ruff check --select F`, `ruff_gate.py` and the markup check pass. The CI light tier's 33 targets plus `Tests/UI/test_console_settings_reasoning_max_tokens.py`, each run alone: 32 of 34 pass. The other two are red on a `git archive` copy of dev 51c7766b23 too, run alone the same way: `test_console_agent_bridge.py::test_builtin_child_binds_its_own_native_continuation_under_custom_parent`, and `test_local_server_discovery.py` (5 of 1187 fail on both with `RecoveryRequired: raw_source_selection_changed` while the first config load registers a different test's config path).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
