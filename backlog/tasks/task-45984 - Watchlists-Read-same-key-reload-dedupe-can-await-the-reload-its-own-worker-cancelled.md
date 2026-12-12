---
id: TASK-45984
title: Watchlists Read same-key reload dedupe can await the reload its own worker cancelled
status: To Do
assignee: []
created_date: '2026-12-12 08:16'
labels:
  - bug
  - watchlists
  - ui
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`WatchlistsCollectionsScreen._replace_items_snapshot` avoids a second fetch when a reload for the same query key is already running: it awaits that reload's completion under `asyncio.shield`. The Read pane starts these reloads as exclusive workers in the `wc_items` group: the status-filter reload, the debounced search reload in `_request_items_search_reload`, and others. Starting the new worker cancels the running one. If the cancelled reload has not yet cleared `_items_inflight_replacement`, for example while it is still rolling back inside `_publish_items_rows` and awaiting `apply_page_items`, the new reload sees the same key and awaits the cancelled run's completion. That completion resolves to `False`. Nothing then commits the page for the current query, and loading ends, so the Read list can stay on a stale page under the new filter and search.

Found by reading during TASK-45973's review. The trigger is the rebuild test's sequence: a status change, then a search edit, posting two `ItemsFilterChanged` messages. Not reproduced on demand. In the usual ordering, the cancelled task's `finally` clears the in-flight entry first, and the new reload fetches on its own.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a status change followed by a search edit, the Read pane always ends on the page for the final query, whichever reload is running when the second starts
- [ ] #2 A test forces the cancelled-reload-still-in-flight ordering and fails without the fix
<!-- AC:END -->
