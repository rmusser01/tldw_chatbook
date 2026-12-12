---
id: TASK-44722
title: Open Plugin Review through the actual application operation owner
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:43'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/app_skill_wiring.py:593'
  - 'tldw_chatbook/UI/Plugins_Modules/operations.py:259'
  - 'tldw_chatbook/Widgets/plugin_review_modal.py:836'
  - 'tldw_chatbook/Widgets/plugin_review_modal.py:1109'
  - 'Tests/UI/test_plugin_operations.py:43'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit plugin-owner (P1).

TldwCli.plugin_operations invokes app_operations(self, service), which reads app.plugin_operations again. A disposable real TldwCli and the helper used by the modal both raised RecursionError. Detached-operation tests use a simple app double and miss the descriptor.

Resolve/cache the operations owner without re-entering its public property. Keep one owner per app/service and make both Plugin Review and history/status use it.

Related work and boundaries

TASK-32673 covers operation scope and cancellation. No open PR changes this recursive getter.

Evidence locations

- tldw_chatbook/app_skill_wiring.py:593
- tldw_chatbook/UI/Plugins_Modules/operations.py:259
- tldw_chatbook/Widgets/plugin_review_modal.py:836
- tldw_chatbook/Widgets/plugin_review_modal.py:1109
- Tests/UI/test_plugin_operations.py:43
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a real TldwCli, repeated access returns the same operations owner for the same service and finishes without recursion.
- [x] #2 Opening the standard Plugin review and history/status paths reaches their content on the active profile. An app double and service replacement retain their supported behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/app_skill_wiring.py and add or run the focused regression before modifying production code.
2. Resolve/cache the operations owner without re-entering its public property. Keep one owner per app/service and make both Plugin Review and history/status use it.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Opening the standard Plugin review and history/status paths reaches their content on the active profile. An app double and service replacement retain their supported behavior.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Four new regressions and all 12 Plugin operation tests passed. Mounted Review and History share the installed service, failed revocations remain retryable and concurrent requests coalesce only for the same reference. [Implementation PR #3945](https://github.com/rmusser01/tldw_chatbook/pull/3945).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_plugin_operation_owner_lifecycle.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
