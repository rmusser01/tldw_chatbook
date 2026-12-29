---
id: TASK-48414
title: Treat a tool call nested too deeply to decode as an unparsed call, not a run
  error
status: Done
created_date: 2026-12-23 14:54
assignee:
- '@claude'
labels:
- agents
- console
priority: medium
updated_date: 2026-12-23 17:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A model's tool call carries its arguments as JSON. When that JSON nests deeper than the decoder's recursion limit (about 9,979 levels on Python 3.12), decoding raises RecursionError instead of a decode error. Every caller of the fenced-call parser (the split of a reply, the fence cut, the stream gate, the loop, the Console request checks) and the native tool-call parser let that error escape, so the run ends as RUN_ERROR 'unexpected provider error (maximum recursion depth...)' and the user loses the turn, blamed on the provider. Present since cea07dab0e; found in the TASK-48402 review round 9. A call too deep to decode should never fail with a RecursionError: a lenient path treats it like any other malformed call and goes on, and a strict path refuses it with the same typed invalid-reply error as malformed JSON.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A fenced tool call whose JSON nests too deeply to decode is left as text, the same as a fence with bad JSON, and never raises
- [x] #2 A native tool call whose arguments nest too deeply to decode is handled like one with malformed arguments, and never raises
- [x] #3 A run whose model writes such a call, fenced or native, never fails with a RecursionError: lenient paths go on, and strict paths refuse it with the same typed invalid-reply error as malformed JSON
- [x] #4 Every site that decodes tool-call JSON during a run was checked; a lenient site treats a too-deep call as malformed and the run goes on, and a strict site refuses it with the same typed error it gives malformed JSON, never a RecursionError
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first, red at 1f74a57a68: the split of a fence nesting 20,000 brackets returns the text and no call (Tests/Agents/test_tool_protocol.py); a run through AgentService whose model writes such a call, fenced and native, does not end RUN_ERROR (Tests/Agents/test_agent_service.py).
2. Catch RecursionError where model-written tool-call JSON is decoded: parse_fenced_tool_call (both decode steps), native_tools.parse_native_tool_calls, and any other run-path site the grep finds.
3. Grep every json.loads / raw_decode of model output on the run path and record each site checked, fixed or not.
4. Mutation: each catch removed turns its test red.
5. Pin by the fix's own lines if a pinned file grows; notes; Done.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RecursionError is a RuntimeError, not a ValueError, so every decode guarded by `except ValueError` / `json.JSONDecodeError` let a call nested past the decoder's limit (about 9,978 levels on 3.12) escape. It is now caught at each decode of tool-call JSON on the run path, in place: 9 lines changed, none added, so no size pin moves.

Fixed (lenient: the call is treated as malformed and the run goes on):
- agent_runtime.parse_fenced_tool_call, the payload decode. This is the root for every fenced caller: split_visible_text_and_tool_call, text_beside_tool_fence, strip_trailing_open_fence, StreamGate, the loop, and the Console request checks that go through the split.
- native_tools.parse_native_tool_calls: arguments become {}, like malformed JSON.
- history_projection._decode_arguments and the fence-body decode in _segment_assistant_content. A provider fallback catches only ProjectionError, so the switch failed the run.
- LLM_API_Calls chat_with_anthropic and chat_with_google, where history tool_calls are converted, plus Google's tool-result decode. The run keeps the raw arguments string in history, so a deep native call from one turn failed the next turn's request on these providers.

Fixed (strict: refused with the same typed error malformed JSON gets):
- hosted_chat.ProviderPayloadValidators.normalize_call_batch: ChatBadRequestError.
- console_tool_call_stream._ToolCallAccumulator.validated_native_calls: ChatProviderError.

Checked, not changed:
- parse_fenced_tool_call's second decode (the raw_decode walk). It re-reads values one level shallower than the payload the first decode already accepted, so RecursionError cannot reach it. A probe over depths 9900-10049 found no raise and found that parse succeeds exactly where json.loads does. The plan named both steps; only the reachable one changed.
- Already safe: hosted_chat's response-side call decode (strict_json_loads), agent_service:1809 and goal_iteration (already catch RecursionError), and the checkpoint restore at agent_runtime:2366, whose arguments strict_json_loads validated at depth 128.
- Contained: tool_arg_coercion._decode_to_type (inside tool_catalog's best-effort `except Exception`), and the MCP and hooks_v2 re-decodes of json.dumps(args). These round-trip arguments that already decoded, and a provider that raises during invoke becomes a tool error (probed: the run ends done).
- Out of scope: canvas, library_rag and local_tool_provider decodes, which parse a tool's own output, not model-written calls.
- Not changed, possible follow-up: a whole provider body nested too deeply, as in Anthropic non-streaming tool_use input or Gemini functionCall args, which arrive as nested objects. That is an unreadable-reply decode at the transport, not a tool-call decode. It already fails the same way as malformed JSON: the reviewer's round-10 probe shows both raise ChatProviderError for Anthropic and for Gemini.

Tests: a split of a 20,000-bracket fence, a service run (fenced and native) that ends done, a projection in both directions, the llama.cpp accumulator, the hosted validator, and Anthropic and Google history conversion. All were red at 1f74a57a68, and each catch removed alone turns its test red. Anthropic and Google test files fail whole-file on this machine at base (RecoveryRequired raw_source_selection_changed in load_settings; 69 failed / 4 passed at cea07dab0e), so their two new tests were run through a scratch wrapper that stubs load_settings.

Files: tldw_chatbook/Agents/agent_runtime.py, native_tools.py, history_projection.py; tldw_chatbook/Chat/console_tool_call_stream.py; tldw_chatbook/LLM_Calls/LLM_API_Calls.py, hosted_chat.py; Tests/Agents/test_tool_protocol.py, test_agent_service.py, test_history_projection.py; Tests/Chat/test_anthropic_native_tools.py, test_google_native_tools.py, test_console_provider_gateway.py; Tests/LLM_Calls/test_hosted_chat.py.

**Review round 10 (2026-12-23).**
- Gemini streaming (Minor). chat_with_google decodes each SSE event with `except json.JSONDecodeError`. Gemini sends functionCall args as a nested object inside the event, so an event nested too deeply raised RecursionError. Only the outer `except Exception` caught it, which emitted "Stream iteration error: maximum recursion depth..." and lost the rest of the reply; a malformed event, by contrast, is skipped. The event decode now also catches RecursionError, so the event is skipped and the stream goes on. Test: Tests/Chat/test_google_native_tools.py::test_streaming_call_nested_too_deeply_is_skipped_not_fatal (a deep event, then the text 'after', which must arrive with no error chunk). It is red at f5866b1b4e and when the catch is removed. One line changed, none added.
- Left alone: Anthropic's stream event decode (LLM_API_Calls.py:2271). Anthropic streams tool input as input_json_delta string pieces (partial_json), so each event is shallow and a deep call cannot reach that decode. Cohere's stream decode (:3138) is left for the same reason: tool-call-start and tool-call-delta carry arguments as strings.
- AC #3 and the description now say what was built: a strict path refuses a too-deep call with the same typed error as malformed JSON, and that is a run error. Before, they said the run never ends in an error.
- Anthropic and Google test files. Both were red whole-file on dev too (acb876154a: 69 failed / 4 passed, all RecoveryRequired raw_source_selection_changed). No CI lane names them: the only `.github` mention is a comment in nightly-deep.yml. Cause: they call the real dispatcher, which reads provider config through recovery admission, and the per-test profile redirect changes the config source chosen at collection. Fix: `pytestmark = pytest.mark.bootstrap_profile`, the opt-in Tests/conftest.py documents for such suites, as Tests/Chat/test_cohere_native_tools.py does. The marker skips nothing. It keeps the collection-time profile, and _restore_bootstrap_profile_config gives back the shared config bytes after each test. The files test provider payloads and parsing with HTTP mocked; they assert nothing about profile selection, and the only config they touch is one monkeypatched get_cli_setting. So the marker removes an environment red and hides no check.
- Real files, fresh runner, with the marker: 3 failed / 73 passed at 1f74a57a68 code (the two round-9 tests and the new stream test); 1 failed / 75 passed at f5866b1b4e code (the stream test); 76 passed with the fix. The round-9 stub-wrapper evidence is kept in the scratch logs; it is no longer needed to run these tests.
**PR #4418 review round 2, 2026-12-26.** (Minor) P0's cut-off check broke this task's rule. `_ToolCallAccumulator.calls()` (Chat/console_tool_call_stream.py) decodes each call's arguments when the stream stopped on Max tokens, and caught only ValueError. validated_native_calls calls calls() first, so its own RecursionError catch never ran for a length-stopped stream: arguments nested 100,000 deep, far under the 8 MB cap, raised RecursionError, which reached the generic adapter-error path instead of "Stopped at Max tokens while writing ...". The catch is now (RecursionError, ValueError); one line changed. Tests: a 'cut-off-deeply-nested' row in Tests/Chat/test_console_provider_gateway.py::test_a_tool_call_cut_off_at_max_tokens_stops_instead_of_running_empty (generic route) and in Tests/Chat/test_local_reasoning_prefill.py::test_direct_llama_tool_call_cut_off_at_max_tokens_names_the_tool (direct llama.cpp route). Red on a git archive of ab8ece68bc with the new tests: both nested rows failed (the generic route returned the 502 adapter error instead of 400; the direct llama.cpp route let RecursionError out).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
