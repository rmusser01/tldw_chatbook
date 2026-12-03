---
id: TASK-41048
title: "Retire the legacy sidebar RAG entry points and the pipeline engine only they reach"
status: Done
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: 2026-12-03 18:24
labels:
- follow-up
- architecture-review-2026-10-25
- cleanup
- rag
priority: low
references:
- tldw_chatbook/Event_Handlers/Chat_Events/chat_rag_events.py
- tldw_chatbook/RAG_Search/pipeline_builder_simple.py
- tldw_chatbook/RAG_Search/pipeline_functions_simple.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Event_Handlers/Chat_Events/chat_rag_events.py` still holds four entry points with no production caller on dev ecad404bd4 (2026-11-15); only tests reach them (found by TASK-36947.3):
- `get_rag_context_for_chat` and `get_rag_context_capture_for_chat`, which read the old `#chat-rag-*` sidebar widgets;
- the two app-taking wrappers `authorize_local_results_for_prompt` and `assemble_local_evidence_for_prompt`.

These four are the only production callers of `execute_pipeline` and the `perform_*` engine in `RAG_Search/pipeline_builder_simple.py` and `pipeline_functions_simple.py`; the other importer, `pipeline_loader.py`, is TASK-32807.2's. TASK-32807.2's notes deferred "the perform_*/get_rag_context_for_chat path" pending a dead-or-alive decision; this task takes over that deferred item and makes that decision.

Dead entry points look live, they keep app-shaped signatures alive (the engine still takes the whole app), and their tests cost upkeep.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four functions, and the execute_pipeline/perform_* engine that only they reach, are deleted, or the task notes name the production caller that keeps each one
- [x] #2 Their tests are deleted or retargeted to the live RAG_Search functions
- [x] #3 No test or production import breaks
<!-- AC:END -->

## Implementation Plan

1. Re-check every "no production caller" claim at the base with untruncated `grep -rn` over `tldw_chatbook/`, `Tests/`, `Helper_Scripts/`, `scripts/` and `Docs/`.
2. Delete the four entry points from `chat_rag_events.py`, with the private helpers only they call (`_notify_semantic_leg_state`, `_record_scope_empty`) and the imports that leaves unused. The live `capture_console_*`, `resolve_*` and `note_unrecorded_citation_evidence` functions stay untouched (PR #3571).
3. In the engine, delete only what the four alone reach. `pipeline_loader.py` (TASK-32807.2's) still imports `execute_pipeline`, `perform_plain/full/hybrid_*`, `BUILTIN_PIPELINES` and `format_results_for_llm`, so those and everything `execute_pipeline` reaches stay; the custom-pipeline branch (`perform_search_with_pipeline`, `get_pipeline`, `load_pipelines_from_toml`, `_TOML_PIPELINES`) goes. Name each kept piece and its keeper in the notes.
4. Tests: delete the tests whose subject is a deleted function; retarget the ones whose subject is live code reached through a deleted door (scope resolution to `resolve_effective_scope_for_chat`, prompt-boundary authority to `scope_evidence`, the kept `perform_*` imports to `pipeline_builder_simple`).
5. Move the derived pins the deletion shrinks: the markup census row, the diagnostic inventory rows (read before regenerating), and the boot-import snapshots/limits if the measured counts drop.
6. Compare failing test ids, head against a detached base worktree, over every changed or deleted test file and every test file that imports a changed module; then preflight, the ruff gates, `Tests/Architecture` serially and the boot-import ratchets.

## Implementation Notes

**Deleted.** Re-checked at dev 6d60c2b7b1 with untruncated `grep -rn` over `tldw_chatbook/`, `Tests/`, `Helper_Scripts/`, `scripts/` and `Docs/`: the four entry points had no production caller (only docstrings named `get_rag_context_for_chat`). Deleted from `chat_rag_events.py`: `get_rag_context_for_chat`, `get_rag_context_capture_for_chat`, `authorize_local_results_for_prompt`, `assemble_local_evidence_for_prompt`, the two private helpers only they called (`_notify_semantic_leg_state`, `_record_scope_empty`), and the imports that left unused. The live `capture_console_*`, `resolve_*` and `note_unrecorded_citation_evidence` functions are untouched (PR #3571). Deleted from `pipeline_builder_simple.py`, the parts only the four reached: `perform_search_with_pipeline`, `get_pipeline`, `load_pipelines_from_toml` and `_TOML_PIPELINES` (the custom-pipeline branch), with the `tomllib`/`acquire_storage`/`Path` imports.

**Kept, and what keeps each one.** `RAG_Search/pipeline_loader.py` (TASK-32807.2's) still imports the engine, so per the coordinator's ruling these stay:
- `perform_plain_rag_search`, `perform_full_rag_pipeline`, `perform_hybrid_rag_search`: `PipelineLoader._builtin_functions` and its custom/composite fallbacks.
- `execute_pipeline` and `BUILTIN_PIPELINES`: `PipelineLoader._create_functional_pipeline`.
- `format_results_for_llm`: `PipelineLoader._run_ensemble_pipeline`.
- Everything `execute_pipeline` reaches: the step executors and RRF merge in `pipeline_builder_simple.py`, and all of `pipeline_functions_simple.py` (its `RETRIEVAL/PROCESSING/FORMATTING_FUNCTIONS` legs). `SCOPE_DIAGNOSTICS_KEY` there is also imported by `Library/library_local_rag_search_service.py`.

`pipeline_loader.py` itself has no production importer (only three test files import it), so once TASK-32807.2 retires it, everything in this list is dead too.

**Tests.** A test whose subject was a deleted function is deleted; one whose subject is live code it reached through a deleted door is retargeted.
- Deleted: `Tests/RAG/test_rag_ui_integration.py` (7, all sidebar widgets); `test_semantic_honest_states.py::TestChatSidebarHonesty` (5); in `test_local_citation_capture.py`, the 15 tests that drove `get_rag_context_capture_for_chat` and the custom-pipeline log test (21 nodes); in `test_scope_pipeline_enforcement.py`, `TestChatEntryPointScopedE2E`, `TestChatEntryPointUnscopedZeroDrift`, `TestCapturePromptBoundaryFreshAuthority` and the workspace-only / no-overlap context tests (10), all asserting sidebar context text, notices or mode dispatch (pure resolution for those cases stays covered in `Tests/Chat/test_rag_scope.py`); the `builder` route of `test_rag_pipeline_admission.py` (3 nodes).
- Retargeted: `TestFreshPromptBoundaryAuthority` (18 calls) now goes through `scope_evidence.authorize_local_results_for_prompt` / `assemble_local_evidence_for_prompt` with the deleted wrapper's exact body as a test helper; the two `TestWorkspaceScopeReadFailureFailsClosed` sidebar tests and the empty-scope short-circuit test (now `TestAllDanglingScopeResolvesEmpty`) assert the EMPTY state and cause from `resolve_effective_scope_for_chat`, the resolution Console retrieval calls; the `perform_*` imports in `test_semantic_honest_states.py`, `test_fusion.py` and the `test_rag_dependencies.py` script now come from `pipeline_builder_simple`.

**Derived pins moved.** Markup census: the `get_rag_context_capture_for_chat` row removed by hand (`--write` would also rewrite unrelated stale rows). Diagnostic inventory: read with `--statements` first; only removals (17 in `chat_rag_events`, 10 in `pipeline_builder_simple`, plus `load_pipelines_from_toml`'s three legacy path-privacy candidates), then `--write`. Backup owner inventory: the three `load_pipelines_from_toml` rows removed; the census still reads 16 added / 12 gone, as at base. UI-ready census: measured 1039 at base and 1038 here (macOS); `MAX_TLDW_MODULES_AT_UI_READY` 1042 -> 1041 and the snapshot refreshed with its writer (it also drops `Utils.windows_files`, which this environment did not load at base either). The app-import count is unchanged (686/688).

**Docs.** `Docs/Architecture/rag.md` (pipeline_builder_simple row) and the `Docs/Development/RAG/RAG-DESIGN.md` custom-pipeline example, which called the deleted function.

**Evidence.** Covering run over the 36 test files that import a changed module (`-n 4`, through `run.sh`), failing ids compared head against a detached base worktree: base 77 failed / 1325 passed, head 76 failed / 1283 passed (46 fewer nodes, all deleted ones). The id sets differ only in three `Tests/UI/test_console_live_work_handoffs.py` nodes; rerun serially they gave the same result at head and base (one passes, two fail with `RecoveryRequired`), so they are load-dependent and not this change. The rest of the shared failures are the local `RecoveryRequired` trap and dev's own reds. No new test: this task deletes.
