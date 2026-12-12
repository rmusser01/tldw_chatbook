# GGUF model details in the Lab

December 11, 2026 · TASK-32734 · [Artifact ownership](../../../backlog/decisions/025-shared-stt-artifacts-and-runtime-routing.md) · [Memory fit estimation](../../../backlog/decisions/327-model-machine-memory-fit-estimation.md)

## Native verification

Opened **Lab → llama.cpp → GGUF model details** on macOS 26.5.2 (25F84),
Apple Silicon arm64. Used **Read model details** first with the pinned
external GGUF, then with the exact artifact created by the managed import
and activation flow. Both reads showed the same values. Changing the
source cleared the first result before the managed read. The external
file’s SHA-256 matched the expected digest before and after the checks.
[Pinned model revision](https://huggingface.co/ggml-org-dev/test-model-stories260K/tree/0724641ef52d46f564590e6121ceaa22dc97e5d0)

| Lab field | Observed value |
| --- | --- |
| Architecture | llama |
| GGUF file size | 1,185,376 bytes |
| Declared model size | Unknown |
| Tensor elements in this file | 292,800 |
| Training context | 2,048 tokens |
| Vision and audio encoder hints | Unknown |

The check reads the local file header and tensor index. Serving context,
memory estimates, and projector support have separate evidence. The
optional size label and context come from the GGUF metadata. Encoder
hints come from typed `clip.has_vision_encoder` and
`clip.has_audio_encoder` fields. [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [llama.cpp metadata key definitions](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py)

## Reproduce

```sh
CHATBOOK_TEST_GGUF_DETAILS_LIVE=1 \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  CHATBOOK_TEST_LLAMA_MODEL_SHA256=270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/UI/test_llm_gguf_source_modes.py::test_real_gguf_model_details_in_lab
```

The opt-in test passed in 26 seconds with zero skips. It uses a temporary app
profile and managed store.

## Regression coverage

- Parser fixtures check valid fields beyond the first 128 metadata entries,
  absent or malformed optional values, duplicate keys, and file-local
  tensor element overflow. Existing byte, string, array, tensor and STT
  admission fixtures exercise the same parser.
- Source tests check the exact managed reference and release of its shared
  lease, and verify that an external read uses the explicitly selected
  file. Mounted tests cover keyboard activation, replacement at the same
  path, switching exact references, deletion, collapse, and a read that
  returns after a source switch. A managed lease timeout leaves the Lab
  able to read again when the store is available.
- The details view checks the current descriptor once a second while a
  result is displayed. Replacement checks leave the header and tensor
  payload unread.

The targeted parser, source, and local server run passed 338 tests. The three
mounted model-details tests passed. The STT and import checks passed 34 and
3 tests respectively. The existing Lab setup suite passed 14 tests. The
two CSS governance suites passed 13 tests. The UI-ready census passed five
tests at the existing 1,040-module limit and reported one module of snapshot
drift. Scoped Ruff and the lint ratchet passed.

The plain targeted run hit `raw_source_selection_changed` in existing Lab
tests that mount the app under a redirected config profile. The same error
reproduced before the change. With the repository’s bootstrap-profile
diagnostic, the ten affected source and lifecycle cases passed on both
versions. Those cases now opt into the bootstrap profile alongside the new
model-details fixtures. The subsequent plain run passed all 13 mounted cases
it selected. The opt-in case ran separately with the pinned GGUF above.
