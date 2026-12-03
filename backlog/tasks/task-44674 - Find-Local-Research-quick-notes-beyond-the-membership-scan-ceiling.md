---
id: TASK-44674
title: Find Local Research quick notes beyond the membership scan ceiling
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 Rare matches beyond the former ceiling remain reachable and an exhausted search terminates accurately.
- [ ] #2 The user-visible order and case-insensitive title, body and tag matching behavior are preserved.
- [ ] #3 A high-cardinality test verifies a rare result, no-match termination and bounded backing work per page.
<!-- AC:END -->
