---
id: TASK-45984
title: Watchlists Read same-key reload dedupe can await the reload its own worker cancelled
status: Done
assignee: []
created_date: '2026-12-12 08:16'
labels:
  - bug
  - watchlists
  - ui
updated_date: '2026-12-12 09:04'
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`WatchlistsCollectionsScreen._replace_items_snapshot` avoids a second fetch when a reload for the same query key is already running: it awaits that reload's completion under `asyncio.shield`. The Read pane starts these reloads as exclusive workers in the `wc_items` group: the status-filter reload, the debounced search reload in `_request_items_search_reload`, and others. Starting the new worker cancels the running one. If the cancelled reload has not yet cleared `_items_inflight_replacement`, for example while it is still rolling back inside `_publish_items_rows` and awaiting `apply_page_items`, the new reload sees the same key and awaits the cancelled run's completion. That completion resolves to `False`. Nothing then commits the page for the current query, and loading ends, so the Read list can stay on a stale page under the new filter and search.

Found by reading during TASK-45973's review. The trigger is the rebuild test's sequence: a status change, then a search edit, posting two `ItemsFilterChanged` messages. Not reproduced on demand. In the usual ordering, the cancelled task's `finally` clears the in-flight entry first, and the new reload fetches on its own.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a status change followed by a search edit, the Read pane always ends on the page for the final query, whichever reload is running when the second starts
- [x] #2 A test forces the cancelled-reload-still-in-flight ordering and fails without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A Read reload no longer awaits a same-key reload that its own worker start has cancelled, so a status change followed by a search edit always ends on the final query's page.

- Cause: `_replace_items_snapshot` coalesces onto an in-flight reload with the same query key by awaiting its completion under `asyncio.shield`. Read reloads start as exclusive `wc_items` workers, so starting the new one cancels the running one. A cancelled run that is still rolling back inside `_publish_items_rows` (awaiting `apply_page_items`) has not reached its `finally`, so its entry is still in `_items_inflight_replacement`. The new reload awaited it, got `False`, and nothing committed the final query; the cancelled run's own handler then ended loading because nothing had bumped the generation.
- Fix (`27c93273f2f439363143562d8ae1ed82a20ad627`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`): the in-flight entry records the task that owns it (`asyncio.current_task()`), and the dedupe skips an entry whose task is being cancelled (`Task.cancelling()`). Textual's exclusive start cancels the old task before the new worker's first step, so the check always sees the cancellation. Such a run can only resolve False, so the new reload fetches for itself; its generation bump keeps the cancelled run's rollback and `finally` from touching the new state. Coalescing onto a live run (for example the mark-all-read refresh, in another worker group) is unchanged.
- Test: `test_status_then_search_ends_on_the_final_query_whichever_reload_runs[fetch|rollback]` in `Tests/Watchlists/test_watchlists_pagination.py`.
  - It calls the real filter handler for a status change and then a search edit with no await between them, so the status reload's first step reads the final query, as in the rebuild test's sequence. The search debounce is stretched, then re-armed through `_request_items_search_reload`, so the search reload starts exactly while the status reload is parked.
  - `[rollback]` parks the status reload in `apply_page_items`. The search reload's start cancels it into its rollback, which is held. The test waits until the search reload's worker is running, asserts the status reload's completion is still pending (the forced order), then releases it. Every wait is bounded (`_wait_until`, which fails with "condition did not become true"); nothing waits on a sleep.
  - `[fetch]` parks the status reload in its fetch instead: the usual order, in which the cancelled run clears its entry first. It passes with and without the fix.
  - It then checks the committed snapshot's query key is the final query's, and `_loaded_items` and the pane hold only its page.
  - Red: on `e62853b9d0` (TASK-45982 fixed, this guard absent), `[rollback]` failed with "the Read pane must end on the page for the final query" (the snapshot's status was still `all`), `[fetch]` passed (1 failed, 1 passed). On the final tree with only the `cancelling()` condition removed: the same failure (1 failed, 3 passed). Green with the fix; 5 of 5 separate runs.
- Runs: see TASK-45982's notes; both tasks were checked on the same tree (`Tests/Watchlists/test_watchlists_pagination.py` 52 passed, `Tests/Watchlists` lane 1012 passed (4 min 17 s), dev smoke selection 109 + 16 passed; `ruff_gate.py` RATCHET OK and `preflight.sh` passed).
<!-- SECTION:NOTES:END -->
