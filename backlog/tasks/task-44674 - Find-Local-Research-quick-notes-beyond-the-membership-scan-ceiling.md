---
id: TASK-44674
title: Find Local Research quick notes beyond the membership scan ceiling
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
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:328-357'
  - 'tldw_chatbook/Workspaces/registry_service.py:1709'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-20 (P2) on dev f6f6e6c5a4.

Filtered Quick Notes reads walk memberships and fetch each note until the registry offset limit ten thousand. A deterministic adapter probe with 10,101 memberships and one match at the end made 101 membership page requests and 10,100 note reads, then returned zero matches with has_more set. The membership schema does not cap a workspace at that size.

Source evidence

- tldw_chatbook/Research_Workspace/local_adapter.py:328-357
- tldw_chatbook/Workspaces/registry_service.py:1709

Existing work checked

TASK-21508 shipped Quick Notes. Searched workspace note search scan, offset and pagination work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rare matches beyond the former ceiling remain reachable and an exhausted search terminates accurately.
- [x] #2 The user-visible order and case-insensitive title, body and tag matching behavior are preserved.
- [x] #3 A high-cardinality test verifies a rare result, no-match termination and bounded backing work per page.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Research_Workspace/local_adapter.py and add or run the focused regression before modifying production code.
2. Rare matches beyond the former ceiling remain reachable and an exhausted search terminates accurately.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A high-cardinality test verifies a rare result, no-match termination and bounded backing work per page.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A real 10,103-membership SQLite regression reached late title, body and tag matches with bounded reads and correct final-page exhaustion. All 60 Quick Notes cases passed under ordinary pytest selection, including real owner transactions and lease recovery. The clean-dev round-trip control failed during raw-source registration before its assertions. [Implementation PR #3958](https://github.com/rmusser01/tldw_chatbook/pull/3958).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research_Workspace/test_quick_notes.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
