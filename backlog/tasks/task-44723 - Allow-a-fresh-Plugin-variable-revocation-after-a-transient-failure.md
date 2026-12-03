---
id: TASK-44723
title: Allow a fresh Plugin variable revocation after a transient failure
status: To Do
assignee: []
created_date: '2026-12-03 01:43'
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
- [ ] #1 Two confirmed attempts around a transient error reach storage twice and the successful second outcome is shown.
- [ ] #2 Overlapping confirmations for the same operation still share one pending write; other references stay independent.
<!-- AC:END -->
