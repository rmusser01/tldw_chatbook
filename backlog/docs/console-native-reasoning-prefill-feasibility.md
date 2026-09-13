# Console native reasoning prefill: initial feasibility

Date: 2026-09-13 UTC
Task: [TASK-32523](../tasks/task-32523%20-%20Define-native-reasoning-prefill-values-and-reservation-state.md)
Governance: [ADR-159](../decisions/159-console-native-reasoning-prefill.md)
Plan: [Native reasoning prefill](../../Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md)

## Result

The initial native-feasibility gate passed for one configured llama.cpp target.
This permits implementation to proceed. It does not enable a production
capability or qualify the complete Console integration, tool rounds, response
prefill coexistence, every seed shape, or other providers/models.

The configured `llama_cpp` endpoint returned build `b10430-4c1a0af40` and template
SHA-256 `1d35a24a2a63cc600c0cab43628a6df4cd3318e959b03307cf5f9f7e29ecf783`.
The template exactly matches the repository's
[Gemma 4 legacy fixture](../../Tests/fixtures/reasoning_templates/gemma4_legacy.jinja).
Requests used configured model identifier `local-model`; the actual served
model's identity is hashed in [target evidence](evidence/reasoning-prefill-2026-09-13/target.json)
to avoid publishing its filesystem path. Qualification must bind the served
model as well as this requested alias.

## Native boundary and live evidence

The synthetic input was a short arithmetic question and a final assistant message
with empty `content` and nonempty `reasoning_content`. The actual `/apply-template`
response ends at an open thought channel followed by the exact seed; it contains
no closing thought delimiter after the seed. A control using `reasoning` instead
of `reasoning_content` loses the seed and does not pass.

| Check | Evidence | Outcome |
| --- | --- | --- |
| Native open reasoning boundary | [Rendered request](evidence/reasoning-prefill-2026-09-13/render-reasoning_content.json) | Exact seed at unfinished thought suffix |
| Negative field control | [Alternate field](evidence/reasoning-prefill-2026-09-13/render-reasoning.json) | Seed omitted; field acceptance would be misleading |
| Existing thinking defaults | [No thinking override](evidence/reasoning-prefill-2026-09-13/render-default-thinking.json) | Same open reasoning boundary |
| Non-stream generation | [Request and response](evidence/reasoning-prefill-2026-09-13/generation-false.json) | Continued reasoning, final answer, stop completion |
| Stream generation | [Request and events](evidence/reasoning-prefill-2026-09-13/generation-true.json) | Continued reasoning, final answer, stop completion and DONE |
| Leading whitespace | [Render and generation](evidence/reasoning-prefill-2026-09-13/whitespace.json) | Exact input retained in prompt; leading whitespace removed in echoed reasoning |

The first generation samples explicitly set QA thinking=true, temperature=0,
and a 256-token cap. No user configuration was changed. The separate render
control verifies the server's existing default thinking behavior. Reproducible
helper runs must preserve configured settings and report their actual projection.
All requests and answers are synthetic; private model paths in provider output
are replaced by identity hashes. No credentials are included.

The tested helper subsequently repeated both generation modes with the configured
settings and passed all five proof flags. See its
[live report](evidence/reasoning-prefill-2026-09-13/helper-live-report.json).
From the implementation worktree, the command is:

```sh
.venv/bin/python Helper_Scripts/QA/reasoning_prefill_feasibility.py --provider llama_cpp --live --output-dir /private/tmp/reasoning-prefill-helper-live-3
```

Use a fresh existing canonical output directory on rerun: the helper refuses to
replace an earlier report. Omit `--live` for a network-free configuration check.
Its first real run caught a missing `api_url` alias in preflight; the corrected
lookup now has a regression alongside the other endpoint aliases. The reviewed
helper rerun also distinguishes the actual model-path identity hash from its
response alias hash and redacts path-valued configured model IDs.

The source matching the running build explains why the raw template alone was
insufficient evidence. In
[common/chat.cpp](https://github.com/ggml-org/llama.cpp/blob/4c1a0af40/common/chat.cpp),
`common_chat_templates_apply_jinja` separates the final continuation message;
the Gemma 4 adapter constructs the open reasoning suffix outside the template.
`common_chat_peg_parse` prepends the generation prompt while parsing output,
which explains the echoed authored seed. The thought parser consumes initial
whitespace before capturing reasoning. Adapter attribution must follow this
declared parser contract, not a generic prefix-matching heuristic.

## Provider inventory at the feasibility gate

This covers the 29 registered execution keys in `Chat/Chat_Functions.py` plus
dynamic custom endpoints. A row marked Unverified means this work has not
qualified native continuation; it is not a claim that the provider lacks it.
All production capability entries remain gated until Task 8.

| Execution family/keys | Current evidence and next qualification requirement |
| --- | --- |
| `llama_cpp`, `local_llamacpp`, `local_llamafile`, `local-llm` | One exact llama.cpp build/template/model passed initial feasibility. Aliases and other deployments do not inherit qualification. |
| `vllm`, `local_vllm` | Configured local endpoints refused connections. Named reasoning-field continuation and effective template need evidence; Unverified. |
| `ollama`, `local_ollama` | Configured local endpoint refused connection. Native reasoning-prefix contract not qualified; Unverified. |
| `deepseek` | Documented native-prefix candidate; configured target has no beta endpoint override, so no generation was attempted and its endpoint was not rewritten. |
| `mistral`, `mistralai` | Prefix and reasoning APIs warrant investigation together; reasoning continuation has not been established by this work. Unverified. |
| `openai` | Chat Completions and Responses each require independent native-prefix evidence; Unverified. |
| `anthropic` | Messages and any subscription route require independent native-prefix evidence; Unverified. |
| `google` | Thought history/signatures alone do not establish editable native reasoning prefill; Unverified. |
| `cohere`, `groq` | Hosted API/model combinations have not been qualified; Unverified. |
| `openrouter`, `huggingface` | Routing and downstream backend identity are additional constraints; Unverified. |
| `moonshot`, `zai`, `qwencloud` | Reasoning/history support does not qualify a fresh unfinished reasoning boundary; Unverified. |
| `koboldcpp`, `oobabooga`, `tabbyapi`, `aphrodite` | Existing Console handlers need an explicit native reasoning contract and live evidence; Unverified. |
| `mlx_lm`, `local_mlx_lm` | Actual runtime/template path needs qualification; Unverified. |
| `custom-openai-api`, `custom-openai-api-2`, `custom-ep:*` | Resolve actual destination and backend family before qualification. Compatible API naming and saved slugs are insufficient. |

Provider contract references:

- [DeepSeek native prefix input](https://api-docs.deepseek.com/api/create-chat-completion/)
- [vLLM continuation protocol](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/chat_completion/protocol/)
- [Transformers named-field continuation](https://huggingface.co/docs/transformers/main/en/chat_templating)
- [Mistral prefix support](https://docs.mistral.ai/studio/conversations/chat-completion) and [reasoning](https://docs.mistral.ai/studio/conversations/reasoning)

## Remaining qualification

Task 6 must account for the observed leading-whitespace echo projection while
preserving the exact authored input for native requests and required replay.
Task 8 must verify the production Console path, tool continuation, input budgets,
failure/retry/stop ownership, seed edge cases, and current target identity.
The feature remains unqualified for production until those checks pass.

Baseline before implementation: 198 existing answer-prefill and endpoint-contract
tests passed. Existing dependency-version and pytest temporary-directory cleanup
warnings were reported separately; no full suite was run.
