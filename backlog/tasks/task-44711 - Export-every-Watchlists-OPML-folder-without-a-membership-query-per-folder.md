---
id: TASK-44711
title: Export every Watchlists OPML folder without a membership query per folder
status: To Do
assignee: []
created_date: '2026-12-03 01:36'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Subscriptions/local_watchlists_service.py:1199'
  - 'tldw_chatbook/Subscriptions/watchlist_scope_service.py:1231'
  - 'tldw_chatbook/UI/Screens/watchlists_collections_screen.py:7696'
  - 'Tests/Subscriptions/test_watchlist_opml_service.py:526'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit opml-size (P2).

With G=10,001 local watchlists and one source belonging only to the final group, Export reported success with 10,000 folders and omitted the source. SQLite traced 10,002 SELECTs. The exporter caps one roster call and makes one members query per returned group.

Page the roster and memberships to exhaustion, grouping rows in the owner. For G groups, M memberships and page size B, target O(1+ceil(G/B)+ceil(M/B)) reads instead of O(min(G,10000)) per-group reads. Writing the output remains linear in its size.

Related work and boundaries

ADR-307 and TASK-3604 cover folder mapping. TASK-20978 concerns the picker.

Evidence locations

- tldw_chatbook/Subscriptions/local_watchlists_service.py:1199
- tldw_chatbook/Subscriptions/watchlist_scope_service.py:1231
- tldw_chatbook/UI/Screens/watchlists_collections_screen.py:7696
- Tests/Subscriptions/test_watchlist_opml_service.py:526
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A successful export with at least 10,001 groups includes the final folder and its sole source.
- [ ] #2 Unassigned feeds and feeds in multiple groups retain their expected placement and deterministic ordering.
- [ ] #3 SQLite operation counts at two group sizes show a bounded number of reads per page of groups/members, including pages of empty groups.
<!-- AC:END -->
