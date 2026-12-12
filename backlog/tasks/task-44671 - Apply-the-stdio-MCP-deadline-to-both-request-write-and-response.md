---
id: TASK-44671
title: Apply the stdio MCP deadline to both request write and response
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - mcp
dependencies: []
references:
  - 'tldw_chatbook/MCP/client.py:669-687'
  - 'tldw_chatbook/MCP/client.py:998-1021'
  - 'tldw_chatbook/MCP/unified_control_plane_service.py:2814'
  - 'tldw_chatbook/MCP/connection_ownership.py:511-525'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-17 (P2) on dev f6f6e6c5a4.

The connection begins its per-request timeout after awaiting the write lock and writer drain. A call with a 20 ms deadline remained pending after 100 ms when a fake writer withheld drain and later succeeded when drain was released. Some higher-level calls have their own deadlines, while the direct request and shielded transport paths retain this gap.

Source evidence

- tldw_chatbook/MCP/client.py:669-687,998-1021
- tldw_chatbook/MCP/unified_control_plane_service.py:2814
- tldw_chatbook/MCP/connection_ownership.py:511-525

Existing work checked

TASK-38582 covers response deadlines and TASK-38611 covers settlement. Searched write/drain timeout coverage.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One request deadline bounds both the outgoing write and response phases including a blocked write lock or drain.
- [x] #2 Recovery handles a definitely unsent request and an uncertain partial or completed send according to the transport's existing ownership rules.
- [x] #3 Deterministic direct transport tests cover stalled write phases and a healthy response.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/111-mcp-remote-transport-and-client-dependency.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/MCP/client.py and add or run the focused regression before modifying production code.
2. One request deadline bounds both the outgoing write and response phases including a blocked write lock or drain.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Deterministic direct transport tests cover stalled write phases and a healthy response.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
35 targeted transport and control-plane deadline tests passed. A follow-up check corrected an old cleanup assertion: a failed kill leaves the child owned and a later observed exit permits completion. All 147 catalog pagination and stdio-settlement tests passed. [Implementation PR #3951](https://github.com/rmusser01/tldw_chatbook/pull/3951).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/MCP/test_stdio_request_timeout.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
