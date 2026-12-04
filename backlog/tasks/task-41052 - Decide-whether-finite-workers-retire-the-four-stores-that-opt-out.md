---
id: TASK-41052
title: "Decide whether finite workers retire the four stores that opt out"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 08:05'
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- backup-recovery
- database
priority: low
references:
- tldw_chatbook/DB/AgentRuns_DB.py
- tldw_chatbook/DB/RAG_Indexing_DB.py
- tldw_chatbook/DB/Library_Ingest_Jobs_DB.py
- tldw_chatbook/Notes/file_notes_replica.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36948.1 made each store declare its own backup participation (`@declare_store`) and kept dev's behaviour exactly. That made a disagreement visible:
- **What the declarations say.** Four stores declare `finite_worker=False` (`DB/AgentRuns_DB.py`, `DB/RAG_Indexing_DB.py`, `DB/Library_Ingest_Jobs_DB.py` and `Notes/file_notes_replica.py`). So `run_finite_local_worker` does not close their per-thread caches, while the pause path does.
- **What the ADR says.** ADR-199 says a finite operation retires any cache it first opens.
- **Which omissions look accidental.** agent_runs and rag_indexing use the same per-thread kernel as stores that are closed, so their omission looks like drift. library_ingest_jobs and file_notes share one connection across threads, so theirs may be deliberate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the four stores keeps or changes its finite_worker value, with the reason recorded in the task notes and next to the declaration
- [x] #2 Each changed store has a test showing that a finite worker retires its cache
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Per store, check the coordinator's reason against the code: who opens it inside a finite operation and who closes that cache.
2. rag_indexing: list every opener. Flip it to True only if a finite worker's cache has no owner.
3. Record each reason beside its declaration. ADR-199 is not amended.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**All four stores keep `finite_worker=False`.** Each reason is beside its declaration and was checked against the code first. ADR-199 is unchanged.

| Store | Who opens it inside a finite operation | Who closes that handle | Reason |
|---|---|---|---|
| library_ingest_jobs | any thread, on one `_conn` | the store's owner | `shared_connection=True`: one `check_same_thread=False` connection serves every thread, so a finite worker that happened to open it would close it under the others |
| file_notes | any thread, on one `_connection` | the store's owner | same |
| agent_runs | fleet children; run-log, history and goal reads | see below | ADR-199: "Fleet run teardown already owns AgentRuns and workspace handles" |
| rag_indexing | no `run_finite_local_worker` call opens it on its own thread | see below | every opener retires its own handles |

- **agent_runs.** The ADR's sentence holds in the code. The fleet child body runs under `Agents/activation.worker_guard`, whose `finally` closes the AgentRuns and Workspace handles that thread opened (`_worker_databases`). On an ordinary tree, `run_child_scoped` also wraps the run in `operation_owned_connection`. The finite run-log probe (`finite_stock_probe`) reads through `resolve_run_log_target` and `_owning_run_id_for_log`, which use `operation_owned_connection`. `retire_agent_runs_db` closes the Console runtime's idle handles when it is disposed (TASK-39117). Not every read outside a run owns its connection: the Console trace view reads `list_runs` on a Textual worker thread (`UI/Console_Modules/review_selection.py`) and keeps that handle until then. That read is not a `run_finite_local_worker` call, so this flag does not decide it. The omission is not drift.
- **rag_indexing: the owner is recorded** (TASK-39117's table). The only openers are `_default_indexing_db`/`_open_indexing_db`, used by the ingest worker (`_retire_indexing_db` after every batch, on every thread) and by `backfill_semantic_index` (the same call in its `finally`, for a DB it opened). The embedding cache reuses that handle, and `EmbeddingsServiceWrapper._async_cache_call` retires its worker connection with `operation_owned_connection`. The wrapper's sync `create_embeddings` has no production caller. So the value stays, as the coordinator's ruling says for a store with a recorded owner.

**Criterion 2** has nothing to test: no value changed. The owners' own tests pass: `test_sync_log_retention.py -k "rag_ingest or backfill_retires or agent_runs or rag_indexing"` (7), `Tests/RAG/test_embedding_cache_ownership_review.py` (it holds `test_async_cache_retires_new_worker_sqlite_handles`), and the finite-retirement files with `test_participants_public_names.py`, which freezes the four declarations, and the size ratchet (286 passed).

`AgentRuns_DB.py` is at its size ceiling (4006), so its class docstring paragraph was re-wrapped to 88 columns to make room. Its words are unchanged.

Red here and at base alike: three v18/v20 upgrade nodes of `Tests/DB/test_agent_runs_db.py` (`table workflow_task_claims already exists`, the cause TASK-41062 describes).

Files: `tldw_chatbook/DB/AgentRuns_DB.py`, `tldw_chatbook/DB/RAG_Indexing_DB.py`, `tldw_chatbook/DB/Library_Ingest_Jobs_DB.py`, `tldw_chatbook/Notes/file_notes_replica.py`.
<!-- SECTION:NOTES:END -->
