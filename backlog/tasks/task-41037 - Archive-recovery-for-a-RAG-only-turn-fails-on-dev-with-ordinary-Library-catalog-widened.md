---
id: TASK-41037
title: "Archive recovery for a RAG-only turn fails on dev with 'ordinary Library catalog widened'"
status: In Progress
created_date: 2026-11-15 02:03
updated_date: 2026-12-07 20:22
labels:
- follow-up
- architecture-review-2026-10-25
- bug
- console
- tests
priority: medium
references:
- Tests/UI/test_console_archive_recovery_flow.py
- tldw_chatbook/Agents/ordinary_tree.py
assignee:
- '@codex'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_archive_recovery_flow.py::test_native_rag_only_lifecycle_matrix_without_index` fails all three params (`chat_only`, `workspace_only` and `chat_and_workspace`) on dev ecad404bd4 (2026-11-15). The recovered turn ends as "Agent run failed: unexpected provider error (ordinary Library catalog widened)". That message is the refusal `Agents/ordinary_tree.py:432` raises when the Library tool catalog grows during an ordinary turn.

The 2026-11-12 Phase 3 verification saw the same three nodes red on dev 4a9c4c1132, right after #3480 (TASK-39147) added that check. Every other node in the file passes.

If the product is wrong, a user who restores an archived chat or workspace and asks a RAG-only follow-up gets a failed run instead of an answer. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the refusal is correct for this flow or a product defect, and name the commit
- [x] #2 All three params pass on dev; a fixed product defect is shown red first
- [x] #3 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. Existing ADR-166 and ordinary Console authority apply; correct the mismatched name without changing the authority boundary.
1. Reproduce the mounted RAG-only failure on clean dev and attribute the mismatch.
2. Capture the canonical RAG provider name (`RAG_TOOL_NAME`) in the ordinary Library maximum and accept native `LibraryRagToolProvider(None)` on the non-opaque no-index path while keeping strict checks and Direct catalog intact.
3. Unlist `RAG_Search.scope_evidence` from `FIRST_SEND_MODULES`, move `RequestScopeSession`/`request_scope_session_for` to `Chat/rag_scope.py`, offload cold evidence import to a worker thread, and close the ADR-097 "Accept until #3571" temporary acceptance (`203 -> 202`).
4. Gate the three mounted restore scopes in `scripts/ui_pr_gate_census.txt` and run targeted verification.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Product defect introduced in `11d71e5db57` (merged in PR #3480): ordinary-turn admission froze `search_rag`, while the actual RAG fallback advertises `search_library_rag` (`RAG_TOOL_NAME`). The widening refusal was correct for a mismatched catalog; the captured maximum was wrong. Using `RAG_TOOL_NAME` in `console_ordinary_tree.py` and recognizing native `LibraryRagToolProvider(None)` in `Agents/ordinary_tree.py::bind_library_provider` fixes both custom and native `_NativeLibraryProviderFactory` no-index RAG-only paths while keeping strict validation intact.

Rebased onto `origin/dev` (`6c52973283`) after pruning superseded UI flake commits (`84dd1a2f11`, `8b393e3b6a`, and the already-landed UI test hunks from `e0ed26868a`). Appended the three `test_native_rag_only_lifecycle_matrix_without_index` nodes to `scripts/ui_pr_gate_census.txt` (`MINIMUM_FILES = 3117`), unlisted `RAG_Search.scope_evidence` from `FIRST_SEND_MODULES`, tightened `MAX_FIRST_SEND_WARMUP_ADDED_MODULES` (`203 -> 202`), and refreshed `first_send_warmup.json` and `production-diagnostic-inventory.json`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
