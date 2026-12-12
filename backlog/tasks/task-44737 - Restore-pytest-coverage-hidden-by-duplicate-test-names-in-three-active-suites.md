---
id: TASK-44737
title: Restore pytest coverage hidden by duplicate test names in three active suites
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:51'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'Tests/UI/test_console_internals_decomposition.py:434'
  - 'Tests/UI/test_console_internals_decomposition.py:2937'
  - 'Tests/UI/test_mcp_workbench.py:11504'
  - 'Tests/UI/test_mcp_workbench.py:11607'
  - 'Tests/tldw_api/test_notes_workspace_client.py:227'
  - 'Tests/tldw_api/test_notes_workspace_client.py:356'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit test-shadow (P2).

Python replaces the earlier definition in each module/class before pytest collects it. The Console loses six shell assertions, the MCP Permissions suite loses a session-grant display/revoke scenario and the Notes API suite loses a nondefault graph/link payload scenario. The later focus and parameterized tests run under those same names. A same-body Chat store duplicate and a mutually exclusive import fallback are separate, harmless cases.

Give distinct scenarios distinct collected identities and restore their setup/expectations against today's APIs. A focused collection check should distinguish real name shadowing from conditional alternatives.

Related work and boundaries

Historical matches are review/qualification runs, not a repair of these earlier definitions. Some earlier test code needs correction before the new node can run.

Evidence locations

- Tests/UI/test_console_internals_decomposition.py:434
- Tests/UI/test_console_internals_decomposition.py:2937
- Tests/UI/test_mcp_workbench.py:11504
- Tests/UI/test_mcp_workbench.py:11607
- Tests/tldw_api/test_notes_workspace_client.py:227
- Tests/tldw_api/test_notes_workspace_client.py:356
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pytest collects and executes the shell presence/absence, grant display/revocation, focus preservation and nondefault Notes graph/link behaviors through the current owners.
- [x] #2 Keep the later parameterized cases and avoid duplicating identical scenarios. A collection or static check detects another same-scope definition replacing a distinct test.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Tests/UI/test_console_internals_decomposition.py and add or run the focused regression before modifying production code.
2. Give distinct scenarios distinct collected identities and restore their setup/expectations against today's APIs. A focused collection check should distinguish real name shadowing from conditional alternatives.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Keep the later parameterized cases and avoid duplicating identical scenarios. A collection or static check detects another same-scope definition replacing a distinct test.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Ten Console, MCP Permissions and Notes graph scenarios passed, along with three collection guards for the affected suites. [Implementation PR #3942](https://github.com/rmusser01/tldw_chatbook/pull/3942).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Architecture/test_audit_shadowed_scenarios.py`, `Tests/UI/test_console_internals_decomposition.py`, `Tests/UI/test_mcp_workbench.py`, `Tests/tldw_api/test_notes_workspace_client.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
