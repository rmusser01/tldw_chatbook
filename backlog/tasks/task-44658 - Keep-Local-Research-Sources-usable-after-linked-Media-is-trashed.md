---
id: TASK-44658
title: Keep Local Research Sources usable after linked Media is trashed
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - research
dependencies: []
references:
  - 'tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656'
  - 'tldw_chatbook/Media/local_media_reading_service.py:223-235'
  - 'tldw_chatbook/Media/local_media_reading_service.py:659-672'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:868-885'
  - 'tldw_chatbook/Research_Workspace/source_readiness.py:172-204'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-04 (P1) on dev f6f6e6c5a4.

Trashing an attached item removes it from active Media queries. The detail service attempts dict(None), and the Sources page's gather rejects the whole result. In a real SQLite probe, two normal rows rendered before trashing one and the entire page call raised TypeError afterward.

Source evidence

- tldw_chatbook/DB/Client_Media_DB_v2.py:6645-6656
- tldw_chatbook/Media/local_media_reading_service.py:223-235,659-672
- tldw_chatbook/Research_Workspace/local_adapter.py:868-885
- tldw_chatbook/Research_Workspace/source_readiness.py:172-204

Existing work checked

TASK-21508 covers initial association and readiness. Searched for Local Research trashed or missing source handling, stale memberships and media detail None.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A missing or trashed association has a typed unavailable state and stays visible with the appropriate recovery actions.
- [x] #2 Healthy rows and readiness remain available on the same Sources page.
- [x] #3 A real Media trash and restore lifecycle verifies unavailable and recovered readiness without allowing a missing item into retrieval.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/DB/Client_Media_DB_v2.py and add or run the focused regression before modifying production code.
2. A missing or trashed association has a typed unavailable state and stays visible with the appropriate recovery actions.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A real Media trash and restore lifecycle verifies unavailable and recovered readiness without allowing a missing item into retrieval.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
75 adapter and readiness tests passed. Pages of 25 and 100 each used two metadata reads and zero Reader detail reads. Five additional SQLite checks cover the actual FTS index for pending and completed chunk states and body presence under an 8 KiB SQLite value limit, with 384 KiB and 3 MiB UTF-8 bodies. Explicit Preview still loads the body. [Implementation PR #3954](https://github.com/rmusser01/tldw_chatbook/pull/3954).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research_Workspace/test_source_adapters.py`, `Tests/Research_Workspace/test_source_readiness.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
