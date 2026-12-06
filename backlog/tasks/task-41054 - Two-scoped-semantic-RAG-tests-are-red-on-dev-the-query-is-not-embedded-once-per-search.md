---
id: TASK-41054
title: "Two scoped-semantic RAG tests are red on dev: the query is not embedded once per search, and note results drop out"
status: Done
assignee: ['@claude']
created_date: 2026-11-15 02:03
updated_date: 2026-12-03 19:18
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- rag
priority: low
references:
- Tests/RAG/test_scope_pipeline_enforcement.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/RAG/test_scope_pipeline_enforcement.py::TestSemanticLegSingleEmbed` fails two of its three tests on dev ecad404bd4 (2026-11-15) (serially, at `-n 4` and under the bootstrap profile):
- `test_scoped_semantic_embeds_query_once_across_allowlists` sees zero embedding calls where it expects one.
- `test_service_without_embeddings_wrapper_keeps_old_contract` returns `['m1']` where it expects `['n1', 'm1']`.

TASK-36947.3 found both red at its base on 2026-11-06. Production does not reach this leg: `pipeline_functions_simple.search_semantic` runs only under `execute_pipeline`, whose callers are the legacy entry points TASK-41048 retires and TASK-32807.2's `pipeline_loader.py`. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the product or the tests are wrong, and name the commit
- [x] #2 Both tests pass on dev, or are deleted with the engine under TASK-41048; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

1. Establish whether the product or the tests are wrong from the history of `pipeline_functions_simple.search_semantic` and of `TestSemanticLegSingleEmbed`, and name the commit that made the two tests red.
2. Check whether the leg still exists after TASK-41048: `search_semantic` runs under `execute_pipeline`, which `pipeline_loader.py` (TASK-32807.2) still reaches, so the tests cannot go with the engine; criterion #2's first branch applies.
3. If the tests are wrong, rewrite the two to assert the live contract (one union search; the leg neither embeds nor forwards a vector; a service without the `query_embedding` kwarg still works), show them red under a temporary source edit that reintroduces the stale per-allowlist pre-embed shape, then green.
4. Run the file and compare against the base.

## Implementation Notes

**The tests were wrong, not the product.** 859c76f104 (2026-10-11, TASK-34390) added `TestSemanticLegSingleEmbed`, expecting `search_semantic` to issue one store search per source-type allowlist with a pre-computed `query_embedding`. Its parent already contained a932118913 (2026-10-06, review-B B2), which had replaced that per-allowlist loop with ONE `search()` over the whole union allowlist; `RAGService._semantic_search_scoped` then embeds the query once for all its per-entry store queries, which is TASK-34390's goal. `git log -S query_embedding -- tldw_chatbook/RAG_Search/pipeline_functions_simple.py` is empty, and no commit between a932118913 and 859c76f104 touched the leg, so the two tests were red from 859c76f104 on. The live single-embed design is pinned on the real engine by `Tests/RAG_Search/test_scoped_search_single_embed.py`.

**Why they were rewritten, not deleted.** After TASK-41048 the leg is still in the engine: `pipeline_loader.py` (TASK-32807.2) reaches `execute_pipeline`, so `search_semantic` was not deleted, and criterion #2's second branch does not apply. No live production path runs the leg either, so there was no product defect to fix. The two tests now assert the live contract under their old names: one union search carrying both allowlists, the leg neither embeds nor forwards a vector, and a service whose `search()` lacks the `query_embedding` kwarg still gets its results. The class docstring records the history. The third test (`test_unscoped_semantic_does_not_preembed`) was already green and is unchanged.

**Red/green.** At dev 6d60c2b7b1 both nodes fail as filed (zero embed calls; `['m1'] == ['n1', 'm1']`). The rewritten tests pin a contract dev already keeps, so they were shown red under a temporary source edit that sends `query_embedding=None` on the scoped search: `assert None is <object ...>` and `assert [] == ['n1', 'm1']` (2 failed, 1 passed). With the edit reverted: 3 passed; `test_scope_pipeline_enforcement.py` plus `test_scoped_search_single_embed.py` 76 passed at `-n 4`. Deviation from plan step 3: the plan named an edit reintroducing the per-allowlist pre-embed shape. I used the smaller `query_embedding=None` edit instead because it turns both rewritten tests red on their own assertions in one change: the pre-embed shape only touches a service that has an `embeddings` wrapper, so it leaves `test_service_without_embeddings_wrapper_keeps_old_contract` green.

Files: `Tests/RAG/test_scope_pipeline_enforcement.py`. The file is still on no PR lane; no criterion asks for one.
