---
id: TASK-47844
title: Report a reasoning model that used its whole reply budget thinking, instead
  of an 'empty response' stuck error
status: Done
created_date: 2026-12-19 20:38
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a local OpenAI-compatible server (llama.cpp) a reasoning model spent the default 4,096 Max tokens on reasoning_content and returned finish_reason length with empty content. The agent runtime counted it as an empty turn, retried once (a second full generation, about 6 minutes in total) and then reported 'Agent run stuck: 2 consecutive empty responses ... deterministic fault', naming neither the cause nor the fix. Hosted presets already raise 'reached the max-tokens limit before writing a reply. Raise Max tokens and try again.'; the local path has no such guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reply that ends with finish_reason length and no visible content or tool call on the local OpenAI-compatible path (streaming and non-streaming) stops the run at once with a message that says the Max tokens limit was reached while the model was thinking and names the fix (raise Max tokens, Ctrl+O; or lower reasoning effort)
- [x] #2 Such a reply is not retried as an empty turn
- [x] #3 Ordinary empty replies keep the existing empty-turn handling (existing tests stay green)
- [x] #4 Regression tests cover streaming and non-streaming length-exhausted replies
- [x] #5 A tool call cut off by Max tokens partway through its arguments stops the run with copy naming the tool and Max tokens, on every route, instead of running with empty arguments
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Give the hosted guard's error (TASK-33504) a type in Provider_Contract, `ChatReplyBudgetExhaustedError(ChatProviderError)`, status 400, its sentence naming the thinking and both fixes (Max tokens, Reasoning effort, Ctrl+O), marked as a finished Console sentence; the hosted engine raises it.
2. Raise it on every Console route to a local OpenAI-compatible server: the shared transport `_chat_with_openai_compatible_local_server` (streaming and non-streaming, every provider sharing it) and the gateway's direct llama.cpp path (`stream_llamacpp_chat`, `complete_llamacpp_chat`), only for finish_reason "length" with no visible content and no tool call.
3. Keep its sentence through the generic route's error copy (`safe_provider_error_copy`) and keep `is_refused_stream` from treating it as a refusal to stream (which would re-send the request without streaming).
4. Regression tests first: transport (SSE, whole-JSON stream, non-streaming; truncated reply, tool call and ordinary empty unchanged), Console gateway on both routes (one request, copy, not transient), runtime (raise ends the run without a retry).
5. Raise the gateway's size budget by the change's own lines with a dated comment; update Docs/User_Guide/settings.md's max-tokens paragraph.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A local OpenAI-compatible reply that stops on finish_reason `length` with no content and no tool call now raises the hosted guard's error, `ChatReplyBudgetExhaustedError`. The run ends on that error at once: the reply is never counted as an empty turn, never retried, and never re-sent without streaming.

**Cause.** Nothing on the local paths read `finish_reason`. The empty reply reached the runtime's empty-turn check (`Agents/agent_runtime.py` `_phase_settle_text_turn`, the `not turn.text.strip()` branch near :3032). `EMPTY_TURN_LIMIT = 2` (:1082) allows one retry, which is a second full generation, and then reports "stuck". Only hosted presets checked the length stop (`LLM_Calls/hosted_provider_engine.py`, the TASK-33504 guard near :1500), and even that sentence could never reach the Console on the generic route. There, `safe_provider_error_copy` flattens every worker error into "Provider error from X: category. Status: N." (`Chat/console_provider_gateway.py` near :1535).

**Fix.**
- `Provider_Contract`: TASK-33504's error now has a type, `ChatReplyBudgetExhaustedError(ChatProviderError)`. It is a 400, so `Agents/model_retry` treats it as not transient. Next to it is `length_stop_facts(payload)`, a helper that reads one completion or stream chunk and reports (stopped on length, carried content or a tool call). The hosted engine raises the new type.
- Copy. `message` is neutral, because summarizers and other callers read it too: "...reached the max-tokens limit before writing a reply: the model used its whole Max tokens budget thinking. Raise Max tokens or lower the reasoning effort, then try again." The Console gets `console_copy`, which names the place to change it: "...lower Reasoning effort (Chat settings ▸ Model and generation, Ctrl+O), then send again." The class sets `gateway_sentence`, so `describe_stream_failure` and `console_failure_copy` pass the sentence through unchanged.
- Raised on every Console route to a local server:
  - `LLM_API_Calls_Local._chat_with_openai_compatible_local_server`, which is shared by llama.cpp, vLLM, Ollama and the other local providers. It covers SSE, a whole-JSON body on a streaming request, and the non-streaming path.
  - The gateway's direct llama.cpp path: `stream_llamacpp_chat`, but only when no content was emitted and no stream error occurred, and `complete_llamacpp_chat`, but only when it produced no text and no tool call.
- `safe_provider_error_copy` keeps this error's `console_copy`. `refused_stream.is_refused_stream` excludes it; otherwise the 400 would trigger a non-streaming re-send, a second full generation.
- Ordinary empty replies, and replies the limit cut off after content had started, are unchanged.
- Gateway size budget raised 8451 -> 8463, by the change's own lines, with a dated comment.
- `Docs/User_Guide/settings.md`: the max-tokens paragraph now covers local servers and both fixes.
- `Tests/LLM_Calls/test_llama_summarizer_config.py`: its reasoning-only pin now expects the max-tokens error. The transport raises that error before the summarizer's own empty-completion detail runs.

**Tests added.**
- `Tests/LLM_Calls/test_local_chat_streaming.py`: SSE, JSON body and non-streaming length-exhausted replies; a truncated reply, a tool call and an ordinary empty reply stay unchanged.
- `Tests/Chat/test_local_reasoning_gateway.py`:
  - The direct route with streaming and non-streaming, under both thinking dispositions. Each makes 1 request and ends with the Console copy, not transient.
  - A truncated reply with content is kept.
  - The generic route through the real dispatcher for llama_cpp and local_vllm, streaming and non-streaming.
- `Tests/Agents/test_empty_response.py`: the runtime stops at the first raise, with no retry.

**Evidence** (scratch-profile runner, branch fix/task-47844-length on df15d46b33, 2026-12-19).
- The new tests on base source: 16 failed for the right reasons. The direct route did not raise. The generic route gave a retryable 502 "provider unavailable". The runtime test hit an ImportError.
- With the fix, all pass.
- Negative controls:
  - Dropping the `is_refused_stream` exclusion: 2 fail, because a second request is sent.
  - Dropping the `safe_provider_error_copy` case: 8 fail, because the copy becomes "Provider error from llama.cpp: provider unavailable. Status: 400."
- Affected set, run 2026-12-20 at load 40-70 with `-n 3`: 71 files, namely the touched tests, every test that calls the changed functions or pins the length or max-tokens copy, and the files that were red in the first sweep. Result: 46 failed, 4523 passed, 129 skipped.
  - 38 of the 46 also fail with the five sources reset to df15d46b33. The causes are RecoveryRequired `bootstrap_creation_unsettled`, goal and turn-context custody, and timeouts.
  - Of the other 8, 6 pass when rerun on head.
  - The last 2 (`test_llamacpp_bounded::...repeated_cancellation[False-deadline]` and `test_console_goal_authority::...after_navigation[False]`) fail on base in both serial runs. They are timing-bound: a deadline race and a 3 s wait.
  - No red is new.
- An earlier 333-file importer sweep could not be used. After 4h23m an xdist worker crashed in `Tests/UI/test_console_session_settings.py::test_roleplay_writer_startup_failure_releases_fork_transition[constructor]`, and the session ended in INTERNALERROR before it printed node ids. No Tests/UI file builds a finish_reason `length` reply.
- Architecture, serial: the size ratchets show only the pre-existing `chat_screen.py` red, the same as before the edits. `test_persistent_diagnostic_inventory.py` gave 10 reds on head and 7 on base sources. The 3 extra are review-ledger tests that read a committed JSON ledger. 2 of them pass on rerun and the third hits the 300 s pytest-timeout at load 60.
- Ruff `--select F` clean; `ruff_gate.py` RATCHET OK (1013 ≤ 1099); markup census OK; `preflight.sh` all checks passed.

**Known gaps.**
- A model that writes its thinking as `<think>` tags inside `content` still gets the empty-turn handling on the generic route: its content is not empty on the wire.
- On the generic non-streaming route under the sensitive provider-error policy, `chat_api_call`'s rewrite drops the class. The reply is still a non-retried 400, but the copy is the generic one.
- Auxiliary local calls (titles, summaries) now raise this error too. Its "raise Max tokens" advice does not fit their capped budgets.
**P0 integration review fixes (2026-12-20, `fix/console-local-reasoning-p0`):**

- `length_stop_facts` counted only `content` and `tool_calls`, so a cut-off
  reply in the legacy completions shape (`choices[0].text`) or a legacy
  `function_call` read as a budget spent thinking and lost its partial
  answer. Both now count as a reply (tested through the generic local route,
  streamed and whole, in `test_local_chat_streaming.py`).
- Copy: every hosted preset's empty length stop said the model "used its
  whole Max tokens budget thinking" and pointed at Reasoning effort.
  `ChatReplyBudgetExhaustedError` takes `reasoning=`; the hosted finish
  policy passes whether the preset reasons (reasoning effort, a thinking
  toggle, or reasoning content it keeps). Without reasoning the copy says the
  reply hit Max tokens and to raise it (`test_hosted_provider_engine_policy.py`).
  The local paths keep the reasoning copy: that is this task's case, and a
  local server's model capability is unknown.
**PR #4319 review fixes (2026-12-26):** a length stop counted any tool call
as a reply, so a stream cut off inside, say, `fs_write`'s arguments ran the
call with `{}` on the generic route and read "Native local tool response is
invalid." on the direct one. `_ToolCallAccumulator.calls()`, which every
route reads, now raises `ChatToolCallCutOffError` (a subclass of
`ChatReplyBudgetExhaustedError`: 400, not retried, not re-sent unstreamed)
when the stream stopped on length and a call's arguments are not JSON:
"Stopped at Max tokens while writing fs_write. Raise Max tokens (Chat
settings ▸ Model and generation, Ctrl+O), then send again." A name that is
not a plain tool name reads "a tool call". AC#5 added for it. Tests: the
generic route (`test_console_provider_gateway.py`) and the direct native
route over `httpx.MockTransport` (`test_local_reasoning_prefill.py`), each
with complete arguments as the negative control. The generic route's own
transport is `requests`, so its test uses the gateway's `chat_api_call_fn`
seam, like the route's other tests.
**PR #4319 review round 2 (2026-12-27):** Minor 2: the generic route's
cut-off test asserted "not re-sent without streaming" on groq, which is
never re-sent, so it held whatever the error's class. It now runs on a
self-hosted vLLM resolution, where a streamed 400 with nothing delivered is
in `REFUSED_STREAM_STATUSES` and is retried; only `ChatToolCallCutOffError`
subclassing `ChatReplyBudgetExhaustedError` stops that. Checked in a scratch
copy with the subclass changed to `ChatProviderError`: counting calls, vLLM
makes a second, unstreamed one and groq still makes only one (both tests also
fail earlier there, on the lost `console_copy`).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
