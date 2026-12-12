---
id: TASK-44710
title: Preserve Web page and Atom sources through a local Watchlists OPML round trip
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:35'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Subscriptions/watchlist_opml_service.py:92'
  - 'tldw_chatbook/Subscriptions/watchlist_opml_service.py:153'
  - 'tldw_chatbook/Subscriptions/local_watchlists_service.py:2073'
  - 'tldw_chatbook/Subscriptions/local_watchlists_service.py:2173'
  - 'Tests/Subscriptions/test_watchlist_opml_service.py:526'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit opml-type (P2).

The Sources form creates url, atom and rss sources. WatchlistOpmlService.export writes each type. parse rewrites the first two to rss. A fresh import into real SQLite created three RSS sources, making Web page checks take the feed path.

Round-trip the supported local type vocabulary and preserve the documented fallback for unknown external types.

Related work and boundaries

ADR-307 and TASK-3604 cover folder structure. PR #3858 changes service wiring.

Evidence locations

- tldw_chatbook/Subscriptions/watchlist_opml_service.py:92
- tldw_chatbook/Subscriptions/watchlist_opml_service.py:153
- tldw_chatbook/Subscriptions/local_watchlists_service.py:2073
- tldw_chatbook/Subscriptions/local_watchlists_service.py:2173
- Tests/Subscriptions/test_watchlist_opml_service.py:526
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Web page, an Atom feed and an RSS feed exported together import as their original local types into an empty database.
- [x] #2 Checking the imported Web page uses the Web page route. Existing site/forum and unknown external type handling have explicit regression cases.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/307-opml-watchlist-folder-mapping.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Subscriptions/watchlist_opml_service.py and add or run the focused regression before modifying production code.
2. Round-trip the supported local type vocabulary and preserve the documented fallback for unknown external types.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Checking the imported Web page uses the Web page route. Existing site/forum and unknown external type handling have explicit regression cases.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The 74 affected checks passed. Real SQLite restored RSS, Atom and Web pages. Export retained the last, empty, shared and unassigned entries at 25 and 10,001 folders with fixed query count. [Implementation PR #3924](https://github.com/rmusser01/tldw_chatbook/pull/3924).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Subscriptions/test_local_opml_export.py`, `Tests/Subscriptions/test_watchlist_opml_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
