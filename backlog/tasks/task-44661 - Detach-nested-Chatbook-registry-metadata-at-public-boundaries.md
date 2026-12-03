---
id: TASK-44661
title: Detach nested Chatbook registry metadata at public boundaries
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - chatbooks
dependencies: []
references:
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:158-164'
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:175-202'
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:284-311'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-07 (P2) on dev f6f6e6c5a4.

CRUD results share nested metadata containers with the warm registry cache. Mutating a returned list changed later reads while on-disk JSON retained the old value. Creating an unrelated Chatbook then silently persisted the unrequested mutation.

Source evidence

- tldw_chatbook/Chatbooks/local_chatbook_service.py:158-164,175-202,284-311

Existing work checked

Searched nested metadata, result aliasing, detached registry snapshots and existing shallow-copy tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Mutations to an input payload or returned nested metadata cannot affect later reads or files.
- [ ] #2 Explicit edits retain supported nested metadata and provenance behavior.
- [ ] #3 A public API test validates the returned data, warm cache, unrelated write and reopened persisted state.
<!-- AC:END -->
