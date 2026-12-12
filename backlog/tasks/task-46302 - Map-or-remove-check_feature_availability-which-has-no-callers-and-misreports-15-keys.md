---
id: TASK-46302
title: Map or remove check_feature_availability, which has no callers and misreports 15 keys
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - optional-deps
  - tech-debt
  - cleanup
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Utils/widget_helpers.check_feature_availability` (line 335-342 on origin/dev 87e7233194) has no caller in `tldw_chatbook/` or `Tests/`. On dev it returns the raw `DEPENDENCIES_AVAILABLE` flag, which starts False and stays False until a checker runs, so under the default lazy mode it reports every installed feature as unavailable.

PR #4114 (TASK-25704) changes it to `Library.ingest_capabilities._is_installed`, adds a test for it (`Tests/Utils/test_render_path_dependency_probes.py`), and documents its limit: for 15 keys it still returns the unprobed False when the feature is installed:
- flags only an `optional_deps` checker defines: `local_llm`, `tts_processing`, `stt_processing`, `ocr_processing`, `image_processing`, `svg_rendering`, `chinese_chunking`, `japanese_chunking`, `token_chunking`;
- keys whose import name differs: `pillow` (`PIL`), `nemo_toolkit` (`nemo`), `qwen2audio` (its checker imports `qwen2_audio`), `scikit-learn` (`sklearn`);
- extras whose PyPI names do not map to import names: `chunker` and `chatterbox`.

`higgs_tts` resolves through its extra's packages, not the `boson_multimodal` module its checker imports, so the two can disagree.

A helper that answers wrongly for a third of its keys is a trap for its next caller. Decide by this rule: remove it unless a caller needs it by the time this is picked up; if it stays, every key it accepts must answer correctly. The `pillow`, `scikit-learn`, `chunker` and `chatterbox` keys depend on the import-name table TASK-46301 fixes.

Source: local review of PR #4114 (TASK-25704), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Either the function is gone (no references left in `tldw_chatbook/` or `Tests/`), or every registry key and `OPTIONAL_FEATURES` extra it accepts returns True when that feature's modules import and nothing has run its checker
- [ ] #2 If it stays, a test drives every accepted key with stand-in modules and fails on dev
- [ ] #3 The choice and its reason are recorded in the Implementation Notes
<!-- AC:END -->
