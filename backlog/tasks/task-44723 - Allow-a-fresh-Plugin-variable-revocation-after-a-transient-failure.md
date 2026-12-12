---
id: TASK-44723
title: Allow a fresh Plugin variable revocation after a transient failure
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:43'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/Plugins_Modules/operations.py:88'
  - 'tldw_chatbook/Widgets/plugin_review_modal.py:294'
  - 'tldw_chatbook/Widgets/plugin_review_modal.py:353'
  - Tests/Plugins/test_variable_recovery.py
  - 'Tests/UI/test_plugin_review.py:1742'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit plugin-retry (P2).

Two separate Review revoke → Confirm actions in a mounted PluginVariableDialog produced one backend call. After the first failed and the backend recovered, revoke_variable reused the same completed failed task.

Deduplicate concurrent operations for the same reference and release a failed operation so the user can retry.

Related work and boundaries

TASK-32695 qualifies plugin lifecycle. The real-app getter recursion is a separate precondition on production mount.

Evidence locations

- tldw_chatbook/UI/Plugins_Modules/operations.py:88
- tldw_chatbook/Widgets/plugin_review_modal.py:294
- tldw_chatbook/Widgets/plugin_review_modal.py:353
- Tests/Plugins/test_variable_recovery.py
- Tests/UI/test_plugin_review.py:1742
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two confirmed attempts around a transient error reach storage twice and the successful second outcome is shown.
- [x] #2 Overlapping confirmations for the same operation still share one pending write; other references stay independent.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Plugins_Modules/operations.py and add or run the focused regression before modifying production code.
2. Deduplicate concurrent operations for the same reference and release a failed operation so the user can retry.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Overlapping confirmations for the same operation still share one pending write; other references stay independent.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Four new regressions and all 12 Plugin operation tests passed. Mounted Review and History share the installed service, failed revocations remain retryable and concurrent requests coalesce only for the same reference. [Implementation PR #3945](https://github.com/rmusser01/tldw_chatbook/pull/3945).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_plugin_operation_owner_lifecycle.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
