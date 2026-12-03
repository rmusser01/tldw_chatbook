---
id: TASK-44726
title: Select an actual conversation UUID as the source of a Speech Lab audiobook
status: To Do
assignee: []
created_date: '2026-12-03 01:45'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Widgets/conversation_selection_dialog.py:256'
  - 'tldw_chatbook/UI/STTS_Window.py:747'
  - 'tldw_chatbook/Chat/chat_conversation_service.py:443'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit speech-uuid (P1).

The audiobook picker serializes a conversation UUID in its radio button ID, then attempts int() on selection. Selecting a real SQLite conversation via the keyboard left the selected ID unset and generation disabled.

Return the original conversation identity from the choice and pass it through the Speech Lab callback.

Related work and boundaries

TASK-16470 addresses pointer geometry with numeric fixture IDs. PR #3917 changes chapter controls.

Evidence locations

- tldw_chatbook/Widgets/conversation_selection_dialog.py:256
- tldw_chatbook/UI/STTS_Window.py:747
- tldw_chatbook/Chat/chat_conversation_service.py:443
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Selecting a persisted UUID conversation by keyboard or pointer returns that exact identifier and enables generation.
- [ ] #2 Cancellation clears the selection. Existing supported numeric fixtures/records continue to work without coercing UUIDs.
<!-- AC:END -->
