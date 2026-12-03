---
id: TASK-44655
title: Preserve complete character cards in local Chatbook exports
status: To Do
assignee: []
created_date: '2026-12-02 23:00'
labels:
  - code-audit
  - chatbooks
dependencies: []
references:
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:1612-1628'
  - 'tldw_chatbook/Chatbooks/chatbook_creator.py:2121-2141'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3012-3019'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3077-3102'
  - 'tldw_chatbook/Chatbooks/chatbook_importer.py:3135-3143'
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-01 (P1) on dev f6f6e6c5a4.

Explicitly selected characters and automatically included Conversation dependencies both write a stub to the ZIP. An actual export and fresh SQLite import reported success while losing the original greeting and other portable card fields. Both export paths collect the full row and discard it before serialization.

Source evidence

- tldw_chatbook/Chatbooks/chatbook_creator.py:1612-1628,2121-2141
- tldw_chatbook/Chatbooks/chatbook_importer.py:3012-3019,3077-3102,3135-3143

Existing work checked

TASK-33926 covers portraits from server-produced archives and TASK-1744 covers prompt assembly.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 One portable serializer serves both selection paths under the existing archive contract.
- [ ] #2 A real export and fresh import preserves the greeting, scenario, example dialogue, alternate greetings, tags, supported card metadata and portrait when present.
- [ ] #3 Minimal character JSON from older archives still imports.
<!-- AC:END -->
