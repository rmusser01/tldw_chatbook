---
id: TASK-44711
title: Export every Watchlists OPML folder without a membership query per folder
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:36'
updated_date: '2026-12-12 23:52'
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
- [x] #1 A successful export with at least 10,001 groups includes the final folder and its sole source.
- [x] #2 Unassigned feeds and feeds in multiple groups retain their expected placement and deterministic ordering.
- [x] #3 SQLite operation counts at two group sizes show a bounded number of reads per page of groups/members, including pages of empty groups.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/307-opml-watchlist-folder-mapping.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Subscriptions/local_watchlists_service.py and add or run the focused regression before modifying production code.
2. Page the roster and memberships to exhaustion, grouping rows in the owner. For G groups, M memberships and page size B, target O(1+ceil(G/B)+ceil(M/B)) reads instead of O(min(G,10000)) per-group reads. Writing the output remains linear in its size.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: SQLite operation counts at two group sizes show a bounded number of reads per page of groups/members, including pages of empty groups.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The 74 affected checks passed. Real SQLite restored RSS, Atom and Web pages. Export retained the last, empty, shared and unassigned entries at 25 and 10,001 folders with fixed query count. [Implementation PR #3924](https://github.com/rmusser01/tldw_chatbook/pull/3924).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Subscriptions/test_local_opml_export.py`, `Tests/Subscriptions/test_watchlist_opml_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
