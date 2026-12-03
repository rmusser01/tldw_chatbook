---
id: TASK-44722
title: Open Plugin Review through the actual application operation owner
status: To Do
assignee: []
created_date: '2026-12-03 01:43'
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
- [ ] #1 On a real TldwCli, repeated access returns the same operations owner for the same service and finishes without recursion.
- [ ] #2 Opening the standard Plugin review and history/status paths reaches their content on the active profile. An app double and service replacement retain their supported behavior.
<!-- AC:END -->
