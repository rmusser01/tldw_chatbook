# llama.cpp runtime observations — TASK-32733

December 11, 2026 · [Connection authority](../../../backlog/decisions/114-llamacpp-lab-console-connection-authority.md) · [Console context resolution](../../../backlog/decisions/052-console-conversation-memory-and-compaction-policy.md)

## Native Lab evidence

| Evidence | Observed |
| --- | --- |
| Host | macOS 26.5.2 (25F84), Apple Silicon arm64 |
| Runtime | Reviewed b13144, build `b13144-279ba5e94`, CPU |
| Model | `stories260K-f32.gguf`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` |
| Launch | Context 1,024, parallel 2, GPU layers 0, two CPU threads, batch and microbatch 64, fit off, device none, no projector, verbosity 4, API prefix `/observations` |
| Metrics off | Configured context 1,024, reported context per slot 512, two slots, observed total 1,024, timestamp, metrics unavailable |
| Metrics on | Same context evidence. A short completion produced positive server-reported prompt and generation rates. This build supplied no KV occupancy gauges. |
| Shared KV context | The `--kv-unified` launch reported 1,024 tokens per slot with two slots. Observed runtime total remained 1,024. |
| Cleanup | The Lab stopped each exact child and cleared the observation. The selected GGUF retained its source hash. |

The native check passed in 23 seconds with zero skips. Rate
values depended on the workload and scrape interval. The KV gauge tests use
fixtures for the older documented metric names. [b13144 upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13144) · [Pinned model](https://huggingface.co/ggml-org-dev/test-model-stories260K/tree/0724641ef52d46f564590e6121ceaa22dc97e5d0) · [Older KV metric definitions](https://github.com/ggml-org/llama.cpp/blob/b4600/examples/server/server.cpp#L3314-L3329)

## Reproduce

Select an already reviewed b13144 or b13145 executable and its sibling
libraries, plus the exact GGUF above. Use a checkout with test dependencies
and private loopback sockets available.

```sh
CHATBOOK_TEST_OBSERVATIONS_LIVE=1 \
  CHATBOOK_TEST_LLAMA_SERVER=/path/to/reviewed/llama-server \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  CHATBOOK_TEST_LLAMA_MODEL_SHA256=270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/LLM_Management/test_llamacpp_observations.py::test_native_lab_observations_with_and_without_metrics
```

The test uses a temporary Chatbook profile and a fresh loopback port per launch.
Without opt-in, the native test skips during ordinary fixture runs.

## Regression evidence

Transport and parser coverage verifies the canonical prefix, exact selected
alias, `autoload=false`, credential scoping, refusal of redirects, decompression
and oversized responses, a total request deadline and partial availability.
The Console assertion checks the same per-slot value from equivalent
`/props` evidence. The legacy controls require one exact ID from
`/v1/models` before reading metrics for properties without an alias. The
mounted tests exercise multi-model selection and
invalidate held results on cancel, collapse, credential or endpoint changes
and remount. The HTTP logging test covers private response headers with
DEBUG enabled and an unrelated task logging at the same time.

- The targeted Lab, lifecycle and Console run passed 282 tests, with the opt-in
  case skipped as expected. The final observation, readiness, download and
  Console transport rerun passed 146 tests after adding legacy alias verification.
- The CSS source and design token checks passed 13 tests. The UI-ready census
  passed five tests at its existing 1,040-module limit and reported one
  module of snapshot drift. Scoped Ruff, the lint ratchet and the Git
  whitespace check passed.

During test bring-up, the config-backed egress policy refused requests after
the test fixture moved the registered config source. The transport fixtures
now configure the policy seams while retaining the real URL policy. The native
test uses the production policy in the isolated bootstrap profile. Its first
mount waited for the parent view alone. The final test follows the normal
navigation route and waits for the controls it will use.
