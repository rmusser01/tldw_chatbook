---
id: TASK-44673
title: Batch metadata-only reads for Local Research Sources refresh
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - performance
dependencies: []
references:
  - 'tldw_chatbook/UI/Screens/research_workspace_screen.py:1154-1162'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:868-875'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:1108-1142'
  - 'tldw_chatbook/Media/media_reading_scope_service.py:952-966'
  - 'tldw_chatbook/Media/local_media_reading_service.py:223-235'
  - 'tldw_chatbook/Media/local_media_reading_service.py:659-672'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-19 (P2) on dev f6f6e6c5a4.

A normal Sources refresh reads full Media detail for the page and then reads the same detail again for readiness. Each detail also makes progress and Read Later lookups. With 25 SQLite Media rows of roughly 128 KiB each, one refresh performed 50 detail calls, loaded 6,553,550 UTF-8 body bytes and made 50 calls to each enrichment. Neither returned projection uses the bodies.

Source evidence

- tldw_chatbook/UI/Screens/research_workspace_screen.py:1154-1162
- tldw_chatbook/Research_Workspace/local_adapter.py:868-875,1108-1142
- tldw_chatbook/Media/media_reading_scope_service.py:952-966
- tldw_chatbook/Media/local_media_reading_service.py:223-235,659-672

Existing work checked

Searched Research Sources metadata, batching, full-body reads and N+1 work. ADR-322 allows canonical owner reads.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One refresh uses a source-owned metadata projection with a bounded query count and no full-body, reading-progress or Read Later reads for rows that are only being listed.
- [x] #2 Readiness and selection remain accurate and explicit Preview still loads the body.
- [x] #3 Real database integration tests with 25 and 100 large records assert query and body-read budgets.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Screens/research_workspace_screen.py and add or run the focused regression before modifying production code.
2. One refresh uses a source-owned metadata projection with a bounded query count and no full-body, reading-progress or Read Later reads for rows that are only being listed.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Real database integration tests with 25 and 100 large records assert query and body-read budgets.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
75 adapter and readiness tests passed. Pages of 25 and 100 each used two metadata reads and zero Reader detail reads. Five additional SQLite checks cover the actual FTS index for pending and completed chunk states and body presence under an 8 KiB SQLite value limit, with 384 KiB and 3 MiB UTF-8 bodies. Explicit Preview still loads the body. [Implementation PR #3954](https://github.com/rmusser01/tldw_chatbook/pull/3954).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research_Workspace/test_source_adapters.py`, `Tests/Research_Workspace/test_source_readiness.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
