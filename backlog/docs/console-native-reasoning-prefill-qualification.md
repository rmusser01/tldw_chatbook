# Console native reasoning prefill qualification

ADR-159 governs admission. Qualification belongs to an exact resolved destination,
not a provider brand. The application enables only reviewed records in
`tldw_chatbook/LLM_Calls/reasoning_prefill.py`; the QA helper never edits those records.

## Reviewed deployment

The configured `llama_cpp` target at `http://127.0.0.1:9099`, alias `local-model`,
uses `chat_completions`, build `b10430-4c1a0af40`, template SHA-256
`1d35a24a2a63cc600c0cab43628a6df4cd3318e959b03307cf5f9f7e29ecf783`, and observed
model-path SHA-256
`561c1cee1846c2afe2a2addd40d3dbd654042ff3cbac52703db96c9771bc00b6`.
This hashes `/props.model_path`, **not model-file bytes**. Replacing file contents
at the same reported path without changing the other metadata is undetectable.
No other URL, alias, model contents, version range, template, or explicit thinking
setting inherits this proof. Tested `thinking_enabled` is unset (`None`).

| Combination | Evidence and admission |
| --- | --- |
| No tools, no answer prefix | Reviewed Supported; [complete runtime evidence](evidence/reasoning-prefill-2026-09-13/console-release-no-tools.json) |
| Calculator tools, no answer prefix | Reviewed Supported; [complete runtime evidence](evidence/reasoning-prefill-2026-09-13/console-release-tools.json) |
| Answer prefix with native seed | Gated: [rendered boundary check](evidence/reasoning-prefill-2026-09-13/console-answer-coexistence.json) closes reasoning and enters answer content; no generation attempted |
| Explicit thinking true/false | Unverified; neither setting was exercised |

Both complete reports use the actual Console editor apply, ConsoleRuntime,
controller, bridge/provider gateway, and SQLite. Streaming and nonstreaming each
show an unfinished native reasoning boundary, full seed echo with a generated
suffix, generated-only Console thinking, a final answer, and consumed custody.
The tools report includes two separate calculator rounds in each mode. This
qualifies native tool protocol replay; it does not claim semantic correctness of
arbitrary tools. Retry
starts with a labelled QA-injected connection failure before transport, then
actually calls the configured server with the captured old seed while preserving
a newer Next send. Stop invokes the real active-owner action after response bytes
arrive. **Nonstream Stop demonstrates runtime settlement, not cancellation of
server computation or an in-flight HTTP request.**

Earlier tool attempts remain visible: [incomplete observer setup](evidence/reasoning-prefill-2026-09-13/console-tools-incomplete.json),
[unqualified worker-thread observer](evidence/reasoning-prefill-2026-09-13/console-tools-unverified.json),
and [bounded recorder truncation](evidence/reasoning-prefill-2026-09-13/console-tools-observer-capped.json).
The complete report follows explicit owner activation, Stop marshalled to the
runtime loop, and a 256 KiB response-capture bound. Provider output remains bounded
at 256 tokens. No product protocol was changed to obtain these outcomes.

## Offered Console inventory

`support_inventory()` is checked against every entry from the Console provider
catalog plus custom endpoint families. Unsupported below means the current native
prefill serializer cannot execute that family/mode. Unverified means no reviewed
exact target record; all such enabled inputs remain blocked. Ordinary provider
chat support does not imply native prefill support.

| Execution keys | API modes | Native prefill status |
| --- | --- | --- |
| llama_cpp | chat_completions | Only the exact record above is Supported; all other targets Unverified |
| local_llamacpp, vllm, local_vllm | chat_completions | Unverified; aliases are not the reviewed llama_cpp identity |
| deepseek | chat_completions | Unverified; the prefix serializer requires reviewed exact-target proof |
| deepseek | responses | Unsupported; no native prefill serializer exists |
| custom-openai-api, custom-openai-api-2 | chat_completions | Unverified; URL compatibility is not proof |
| custom-ep:llama_cpp, custom-ep:ollama, custom-ep:openai_compatible | chat_completions | Unverified; each registry destination needs its own proof |
| openai, qwencloud | chat_completions, responses | Unsupported by native prefill serializer |
| anthropic | messages | Unsupported |
| google | generate_content | Unsupported |
| cohere | chat | Unsupported |
| koboldcpp | generate | Unsupported |
| aphrodite, groq, huggingface, local_llamafile, local-llm, local_mlx_lm, local_ollama, mistral, mistralai, moonshot, ollama, oobabooga, openrouter, tabbyapi, zai | chat_completions | Unsupported |

Ollama's Console adapter uses the OpenAI-compatible chat-completions endpoint.
DeepSeek's normal configured URL is never silently rewritten to a beta endpoint.
No hosted target was contacted or substituted during this release qualification.

## Reproduce

Create a fresh canonical absolute output directory, then run:

```sh
.venv/bin/python Helper_Scripts/QA/reasoning_prefill.py --provider llama_cpp --model local-model --output-dir /private/tmp/native-qualification-dry
.venv/bin/python Helper_Scripts/QA/reasoning_prefill.py --provider llama_cpp --model local-model --live --output-dir /private/tmp/native-qualification-live
.venv/bin/python Helper_Scripts/QA/reasoning_prefill.py --provider llama_cpp --model local-model --live --tools --output-dir /private/tmp/native-qualification-tools
```

Without `--live`, validation prints the matrix and sends no HTTP. The model must
already be configured. Live mode currently accepts only the captured llama_cpp
feasibility deployment and rechecks readiness/build/template/model-path metadata.
Existing credential and TLS precedence are retained in memory. Imports use a
credential-free temporary profile; conversation/persona databases are disposable.
User configuration is not written. Evidence excludes credentials and replaces
private model paths with hashes; request and response bodies contain synthetic QA
content. Output files are private and exclusive, so prior evidence is not replaced.

Hermetic release verification:

```sh
.venv/bin/python -m pytest Tests/integration/test_reasoning_prefill_end_to_end.py Tests/Chat/test_reasoning_prefill_lifecycle.py Tests/Chat/test_reasoning_prefill_tool_replay.py Tests/UI/test_console_reasoning_prefill_wiring.py --basetemp /private/tmp/native-task8-pytest -q
```

The real-owner tests also cover two queued sends, rearming, navigating away,
failed-owner retry, Stop, disabled-pin cold reopen, atomic first-save failure,
concurrent pin revisions, and live versus lost/recovery queue settlement. No
full-suite claim is made.
