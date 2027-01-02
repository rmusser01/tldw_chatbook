---
id: TASK-47873
title: Show a readable model name instead of a server file path
status: Done
created_date: 2026-12-19 21:19
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The model appeared everywhere as '../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf', pushing context and cost off the status strip.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Model ids that are file paths display as a short readable name (file stem), with the full id available on hover/inspect
- [x] #2 Requests still send the exact id
- [x] #3 Regression tests cover path-like and ordinary ids
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests: a path-like id (absolute, relative, Windows, home) reads as its file stem on the Model chip label; ordinary ids (repo ids, ollama tags) stay; the Inspector recipe keeps the exact id.
2. One helper, `readable_model_name`, beside `provider_display_name` in `Chat/provider_catalog.py` (console_display_state.py is at its size budget); use it for the Model chip/status strip label and the first-chat arrival line, which shortened only absolute paths.
3. Requests untouched; update the Console guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Model ids that are file paths now display as the file's stem; requests still send the exact id.
- `readable_model_name` (`tldw_chatbook/Chat/provider_catalog.py`): an id whose suffix is a model file (.gguf/.ggml/.bin/.safetensors/.llamafile), or that starts like a path (`/`, `./`, `../`, `~/`, `C:\`), reads as its stem; anything else (`meta-llama/Llama-3.1-8B`, `qwen2.5:7b`) is unchanged. Only a model-file suffix is stripped, so a folder path (`/models/Qwen2.5-7B-Instruct`, as vLLM may name one) keeps its dots. Placed in provider_catalog because `console_display_state.py` is at its 2926-line budget.
- `ConsoleControlState.model_label` (`Chat/console_display_state.py`) feeds the Model chip, the control bar and the status strip; the first-chat arrival line (`Chat/console_onboarding_state.py::_ready_line_copy`) used its own absolute-path-only shortening and now uses the same helper (relative paths showed whole).
- Full id stays on inspect: the Inspector's Run recipe and the Switch model list show the exact id (test pins the recipe).
- Pinned test rewritten on purpose: `Tests/Chat/test_console_arrival_vocabulary.py::test_arrival_is_one_setup_complete_line_naming_the_pair` (now without the extension, plus a relative path).
- Tests: `Tests/Chat/test_console_display_state.py::test_a_model_path_reads_as_its_file_stem_and_other_ids_stay`, `::test_the_inspector_recipe_keeps_the_exact_model_id`.
- Docs: `Docs/User_Guide/console.md` (Switch model section).
- Review r1: a generic stem (`model`, `ggml-model`, `main`) keeps its folder (`Q4/model`). No surface shows two readable names side by side (Switch model and the Inspector show whole ids), so there is no second listed id for a collision check to compare against; the generic-stem rule covers the reported Q4/Q8 case. Cases added to `test_a_model_path_reads_as_its_file_stem_and_other_ids_stay`.
- Review r2: any stem starting `ggml-model` is generic too, so llama.cpp quantize output `models/7B/ggml-model-q4_0.gguf` reads `7B/ggml-model-q4_0` (case-insensitive).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
