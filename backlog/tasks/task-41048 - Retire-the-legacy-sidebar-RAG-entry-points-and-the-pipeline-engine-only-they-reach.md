---
id: TASK-41048
title: "Retire the legacy sidebar RAG entry points and the pipeline engine only they reach"
status: Done
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: 2026-12-03 19:51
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

**Deleted.** Re-checked at dev 6d60c2b7b1 with untruncated `grep -rn` over `tldw_chatbook/`, `Tests/`, `Helper_Scripts/`, `scripts/` and `Docs/`: the four entry points had no production caller (only docstrings named `get_rag_context_for_chat`). Deleted from `chat_rag_events.py`: `get_rag_context_for_chat`, `get_rag_context_capture_for_chat`, `authorize_local_results_for_prompt`, `assemble_local_evidence_for_prompt`, the two private helpers only they called (`_notify_semantic_leg_state`, `_record_scope_empty`), and the imports that left unused. The live `capture_console_*`, `resolve_*` and `note_unrecorded_citation_evidence` functions are untouched (PR #3571). Deleted from `pipeline_builder_simple.py`, the parts only the four reached: `perform_search_with_pipeline`, `get_pipeline`, `load_pipelines_from_toml` and `_TOML_PIPELINES` (the custom-pipeline branch), with the `tomllib`/`acquire_storage`/`Path` imports. Fix round 1 also deleted `parallel_search`, `filter_by_score` and `weighted_merge` from `pipeline_functions_simple.py`, with their registry rows and their dispatch branches in `pipeline_builder_simple.py` (`_execute_retrieve_step`, `_execute_parallel_step`, `_execute_process_step`): only a step config naming them runs them, and only the deleted `load_pipelines_from_toml` produced one (from `rag_pipelines.toml`'s functional steps). Untruncated `git grep -nw` for the three names at this base, string lookups and the registry included, finds no other producer: `BUILTIN_PIPELINES` names none of them and `pipeline_loader` executes only copies of `BUILTIN_PIPELINES`. `rag_pipelines.toml` still names `filter_by_score`/`weighted_merge` in step tables nothing executes; the shipped config is TASK-32807.2's.

**Kept, and what keeps each one.** `RAG_Search/pipeline_loader.py` (TASK-32807.2's) still imports the engine, so per the coordinator's ruling these stay:
- `perform_plain_rag_search`, `perform_full_rag_pipeline`, `perform_hybrid_rag_search`: `PipelineLoader._builtin_functions` and its custom/composite fallbacks.
- `execute_pipeline` and `BUILTIN_PIPELINES`: `PipelineLoader._create_functional_pipeline`.
- `format_results_for_llm`: `PipelineLoader._run_ensemble_pipeline`.
- What the `BUILTIN_PIPELINES` configs name, through `execute_pipeline`'s step executors: the three FTS5 legs, `search_semantic`, `deduplicate_results`, `rerank_results`, `format_as_context` and the `rrf_merge` merge (`_rrf_merge_parallel_results`) in `pipeline_functions_simple.py` / `pipeline_builder_simple.py`. `SCOPE_DIAGNOSTICS_KEY` is also imported by `Library/library_local_rag_search_service.py`.

`pipeline_loader.py` itself has no production importer (only three test files import it), so once TASK-32807.2 retires it, everything in this list is dead too.

**Tests.** A test whose subject was a deleted function is deleted; one whose subject is live code it reached through a deleted door is retargeted.
- Deleted: `Tests/RAG/test_rag_ui_integration.py` (7, all sidebar widgets, and its row in `run_all_tests_with_report.py`); the direct tests of the three fix-round deletions (`test_semantic_honest_states.py::...::test_parallel_search_helper_vector_leg_live`, `test_local_citation_capture.py::test_weighted_score_overwrite_removes_prior_semantic_classification`; `filter_by_score` had none); `test_semantic_honest_states.py::TestChatSidebarHonesty` (5); in `test_local_citation_capture.py`, the 14 tests that drove `get_rag_context_capture_for_chat` (the cached-scope privacy test is retargeted, below) and the custom-pipeline log test (20 nodes); in `test_scope_pipeline_enforcement.py`, `TestChatEntryPointScopedE2E`, `TestChatEntryPointUnscopedZeroDrift` and `TestCapturePromptBoundaryFreshAuthority` (8), all asserting sidebar context text, notices or mode dispatch; the `builder` route of `test_rag_pipeline_admission.py` (3 nodes).
- Retargeted: `TestFreshPromptBoundaryAuthority`'s 18 authorize calls go to `scope_evidence._authorize_local_results_for_prompt`, the authority the Console's live capture (`_capture_console_evidence_bundle`) calls, returning its `.candidates`. Its one assembly test stays on `scope_evidence.assemble_local_evidence_for_prompt`: no live function composes `normalize_local_result`, that authority and `format_local_evidence_context` (the Console composes `normalize_console_evidence_references` and `format_console_evidence_context` around it, covered by the Console capture tests), so the test pins a composition with no production caller until the follow-up below removes it. The cached conversation-scope read's log-privacy test (`test_request_start_cached_scope_read_does_not_log_conversation_identity`) now calls `resolve_scope_for_session(..., use_cache=True)`, the live default of `resolve_effective_scope_for_chat`; red under a temporary `logger.debug` of the conversation id in `_read_cached_conversation_scope_sync` (`assert 'PRIVATE-CAC...' not in ...`), green after revert. The workspace-only and no-overlap tests now assert `resolve_effective_scope_for_chat` gives `scoped {media_ids[0]}` and `empty`/`no-workspace-overlap`; red with the three intersection tests under a temporary `ws_scope = None` in `resolve_scope_for_session` (`'unscoped' == 'scoped'`, `'scoped' == 'empty'`), green after revert. The two `TestWorkspaceScopeReadFailureFailsClosed` sidebar tests and the empty-scope short-circuit test (now `TestAllDanglingScopeResolvesEmpty`) assert the EMPTY state and cause from `resolve_effective_scope_for_chat`, the resolution Console retrieval calls; the `perform_*` imports in `test_semantic_honest_states.py`, `test_fusion.py` and the `test_rag_dependencies.py` script now come from `pipeline_builder_simple`.

**Derived pins moved.** Markup census: the `get_rag_context_capture_for_chat` row removed by hand (`--write` would also rewrite unrelated stale rows). Diagnostic inventory: read with `--statements` first; only removals (17 in `chat_rag_events`, 10 in `pipeline_builder_simple`, plus `load_pipelines_from_toml`'s three legacy path-privacy candidates; in fix round 1, `parallel_search`'s one `logger.error` in `pipeline_functions_simple`), then `--write`. Backup owner inventory: the three `load_pipelines_from_toml` rows removed; the census still reads 16 added / 12 gone, as at base. UI-ready census: measured 1039 at base and 1038 here (macOS); `MAX_TLDW_MODULES_AT_UI_READY` 1042 -> 1041 and the snapshot refreshed with its writer (it also drops `Utils.windows_files`, which this environment did not load at base either). The app-import count is unchanged (686/688).

**Docs.** `Docs/Architecture/rag.md` (pipeline_builder_simple row) and the `Docs/Development/RAG/RAG-DESIGN.md` custom-pipeline example, which called the deleted function. Fix round 1: a status note on the functional-pipeline sections of `RAG-DESIGN.md` and `RAG-Documentation.md` (nothing executes their `steps` now) and the `filter_by_score` bullet dropped; docstrings that named deleted code reworded in `pipeline_builder_simple.py` (module, `execute_pipeline`), `pipeline_functions_simple.py` (`_record_scope_empty`), `fusion.py` (`_shipped_rrf_k`, `resolve_rrf_k`), `scope_evidence.py` and `Library/library_rag_service.py`.

**Proposed follow-up (not deleted here: outside criterion #1's "execute_pipeline/perform_* engine").** These now have no production caller: `scope_evidence.capture_local_pipeline_results` and `_selected_source_kinds` (no reference at all, and no test since this task deleted the sidebar capture tests); `scope_evidence.authorize_local_results_for_prompt` (no reference) and `assemble_local_evidence_for_prompt` (one test); `chat_rag_events.get_or_initialize_rag_service` (tests and docstrings only); and `pipeline_functions_simple.rerank_results_async` (one test). The private `_authorize_local_results_for_prompt` is live and stays.

**Evidence.** Covering run over the 36 test files that import a changed module (`-n 4`, through `run.sh`), failing ids compared head against a detached base worktree: base 77 failed / 1325 passed, head 76 failed / 1283 passed (46 fewer nodes, all deleted ones). The id sets differ only in three `Tests/UI/test_console_live_work_handoffs.py` nodes; rerun serially they gave the same result at head and base (one passes, two fail with `RecoveryRequired`), so they are load-dependent and not this change. The rest of the shared failures are the local `RecoveryRequired` trap and dev's own reds.

Fix round 1: covering run over the 20 test files that import `pipeline_functions_simple`, `pipeline_builder_simple` or `pipeline_loader`, plus the three changed RAG test files, against a fresh detached base worktree: base 52 failed / 747 passed, head 50 failed / 711 passed (38 fewer nodes, all deleted ones net of the three retargeted additions). No id fails only at head; the two only at base are TASK-41054's nodes. `Tests/lint/ruff_baseline.txt` `B905` 213 -> 211: deleting `parallel_search` and `weighted_merge` removed two unstrict `zip` calls (measured 203 at base, 201 here; the other improved rows are unchanged from base).
