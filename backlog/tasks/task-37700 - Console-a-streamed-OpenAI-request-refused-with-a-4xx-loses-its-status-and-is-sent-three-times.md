---
id: TASK-37700
title: >-
  Console: a streamed OpenAI request refused with a 4xx loses its status and is
  sent three times
status: Done
assignee:
  - '@claude'
created_date: '2026-10-29 15:48'
updated_date: '2026-12-11 14:30'
labels:
  - console
  - streaming
  - openai
  - p1
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-33620.10 OpenAI streams by default in Console. `chat_with_openai` posts a streamed request inside its stream generator, and when the server answers with a client error it catches the `requests` HTTPError and yields an SSE error event ("Stream connection error: 400 Client Error ...") instead of raising. The gateway turns that event into a bare `RuntimeError("Provider stream error.")`, so the failure reaches the agent runtime as a status-less provider error (502), which it treats as transient and retries twice.

Measured 2026-10-29 (TASK-37421, loopback OpenAI-compatible server that answers `"stream": true` with HTTP 400 and the message "Streaming is not supported by this server."): the server saw three streamed requests, and the System row read "Agent run failed: provider returned HTTP 502 (Provider error from OpenAI: unexpected provider error)." The provider's own sentence and the 400 were lost, so neither the model advice nor TASK-37180's Streaming advice can appear. The same server reached through Anthropic, OpenRouter, Groq, DeepSeek, Mistral AI and two hosted-engine presets (ZenMux, Vercel) failed once, with "Status: 400" and the server's message. Any OpenAI 4xx on a streamed Console send (a rejected parameter, a model the key cannot use) takes the same path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A streamed OpenAI request refused with a client error before any text fails once, with the provider's status and its own message, as the non-streamed path does
- [x] #2 When the refusal is a refused stream (TASK-37180's classification), the failure copy names the Streaming setting
- [x] #3 A test drives a refused streamed request through the real chat_with_openai against a loopback server and asserts one request and the copy; it fails before the change
- [x] #4 The User Guide's chat-basics Streaming section and the CHANGELOG no longer carve OpenAI out of the refused-stream advice
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check whether dev still has the defect. TASK-42529 (8feebd6105, 2026-11-24) changed `chat_with_openai`'s stream generator to raise the status check's `HTTPError` through `Chat_Functions.raise_for_http_error`; confirm a streamed 400 refusal now fails once with its status, the server's message and the Streaming advice.
2. AC#3: add `openai` to the loopback cloud refused-stream test in `Tests/Chat/test_console_refused_stream_retry.py` (TASK-37421's server, the real gateway, `ConsoleAgentBridge` and `chat_with_openai`). Show it red with TASK-42529's `except HTTPError` clause removed and green on dev.
3. AC#4: the User Guide carve-out went with TASK-42529; remove the CHANGELOG Unreleased sentence that still says OpenAI's refused stream is sent three times as a 502.
4. No product code change unless step 1 finds the defect still present.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Priority raised 2026-10-29 (TASK-37421 review): TASK-33620.10 makes OpenAI, the shipped default provider, stream by default, so every streamed OpenAI 4xx (a rejected parameter, a model the key cannot stream) now reaches Console as a status-less 502 that is sent three times with no usable copy; with streaming off by default those users saw the status and OpenAI's message once. Land before the next release. Re-measured on the review-fix head: the loopback server saw [True, True, True] and the System row read "Agent run failed: provider returned HTTP 502 (Provider error from OpenAI: unexpected provider error)." Until this lands, the User Guide (console/chat-basics, Turning streaming off) and the CHANGELOG Unreleased entry say OpenAI is the exception; AC#4 removes that.

**2026-12-11: the code fix had already landed under another task.** TASK-42529 (8feebd6105 and 3716f2a408, authored 2026-11-24, merged in #3780 on 2026-11-25) gave `chat_with_openai`'s stream generator an `except requests.exceptions.HTTPError` clause, ahead of the `RequestException` one, that raises through `Chat_Functions.raise_for_http_error`. A streamed 400 is now `ChatBadRequestError(400)` with the server's message, terminal for the agent's in-place retry, and the gateway gives it TASK-37180's refused-stream copy. TASK-42529 also removed the User Guide carve-out. What was left: the loopback test (its 400 case fakes `requests.Session.post`; its loopback cases cover 429 and 503 only) and the CHANGELOG sentence. No product code changes here.

**Changes.**
- `Tests/Chat/test_console_refused_stream_retry.py`: `openai` joins `anthropic` and `zenmux` in `test_cloud_refused_stream_is_not_retried_and_names_streaming`. This is TASK-37421's loopback server ("Streaming is not supported by this server.", HTTP 400 to `"stream": true`), the real `ConsoleProviderGateway`, `ConsoleAgentBridge`, `chat_api_call` and `chat_with_openai`. It asserts one streamed request (`stream_flags == [True]`) and that the copy has the 400, the server's message, "turn Streaming off", "Chat settings" and "config.toml".
- `CHANGELOG.md` (Unreleased, Changed): drops "OpenAI is the exception for now ...". A cloud provider, OpenAI included, is sent the refused request once, and the failure shows the status, the provider's message and the Streaming advice.

**Evidence (base origin/dev 82280a724f, private-profile runner).**
- Red with TASK-42529's `except HTTPError` clause removed from the working tree (the defect as filed): `test_cloud_refused_stream_is_not_retried_and_names_streaming[openai]` fails `assert [True, True, True] == [True]`, three streamed requests, as measured on 2026-10-29. The log shows "OpenAI: RequestException during stream: 400 Client Error". anthropic and zenmux pass.
- Green on dev: 3 passed. The OpenAI copy is "Provider error from OpenAI: bad request. Status: 400. OpenAI says: “Streaming is not supported by this server.” If this server cannot stream replies, turn Streaming off and send again: in Chat settings for this chat or this model, or in config.toml for this provider." Anthropic's and ZenMux's copy has the same shape.
- Re-measured after the rebase, at head 3102f96c3a (base origin/dev 647f3e6484), for review. With the `except requests.exceptions.HTTPError as e_status:` block (`LLM_API_Calls.py` lines 938-944) deleted from the working tree, `test_cloud_refused_stream_is_not_retried_and_names_streaming[openai]` failed with `assert [True, True, True] == [True]` (1 failed, 40 s). After `git restore` of the file it passed (1 passed, 25 s).
- `Tests/Chat/test_console_refused_stream_retry.py`: 22 passed, serially. The file is already laned whole in derived-artifacts "Run admission-sensitive suites" (+1 case, about 2 s).
- With `-n 2`, the four files `test_console_refused_stream_retry.py`, `test_rate_limit_reads_as_rate_limit.py`, `test_openai_streaming_usage.py` and `Tests/UI/test_console_refused_stream_retry_screen.py` gave 81 passed and 4 failed. The four failures are `test_openai_streaming_usage.py` nodes, all `RecoveryRequired: raw_source_selection_changed`, the local trap TASK-42529 recorded at its base. That file and all product code are identical to origin/dev.
- `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. `Tests/lint/ruff_gate.py` (ruff 0.16.6): RATCHET OK. `PYTHON=/c/Python312/python.exe bash scripts/preflight.sh`: every check passes except "Canvas Mermaid generated assets", the known local failure (Python 3.12.10, and this worktree's stale CRLF copies of the `-text` canvas_shell files).

**Other streaming handlers checked.** Each one's status check runs before it returns its stream, so a 4xx reaches `chat_api_call`'s classifier, as TASK-42529 found: Anthropic, Cohere, Gemini, Hugging Face, the local OpenAI-compatible family (`LLM_API_Calls_Local.py`), the hosted engine and QwenCloud. Their in-generator SSE error lines (`anthropic_stream_error`, `gemini_stream_error`, `huggingface_stream_error`, `stream_error`) and the Responses-API converter in `openai_protocol.py` only handle failures after the stream opened.
<!-- SECTION:NOTES:END -->
