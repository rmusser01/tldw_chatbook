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
updated_date: '2026-12-12 18:50'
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read how Read reloads start (exclusive `wc_items` workers, plus mark-all-read's refresh in its own group) and when a cancelled run clears its in-flight entry.
2. Write a test that holds the cancelled run in its rollback while the same-key reload starts, and confirm it fails without a fix.
3. Stop the dedupe from joining a run whose task is being cancelled. After the independent review, also recover when a joined run is cancelled after the join, and prove the forced order from the new reload's first step. After the re-review, keep loading shown while a joiner takes over a cancelled run. After the third review, narrow that hand-off to loading alone and to the case the joiner itself acts on.
4. Run the changed file, the dev smoke selection, the `Tests/Watchlists` lane, lint and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A Read reload never ends on a stale page because the same-key reload it joined was cancelled, whether the cancellation came before the join or after it.

- Cause: `_replace_items_snapshot` joins a live reload with the same query key by awaiting its completion under `asyncio.shield`, and a cancelled run's completion is always False. Two orders led there:
  - Read reloads start as exclusive `wc_items` workers, so the new reload's own start cancels the run it would join. A cancelled run still rolling back in `_publish_items_rows` (awaiting `apply_page_items`) has not reached its `finally`, so its entry was still there to join.
  - A reload in another group (mark-all-read's refresh, `wl-mark-all-read`) is live when the search reload joins it, and that group's next exclusive start (`a`, `u`) cancels it after the join (review finding 2).

  In both orders nothing committed the final query, and the cancelled run's own handler ended loading.
- Fix (`tldw_chatbook/UI/Screens/watchlists_collections_screen.py`):
  - `27c93273f2`: the in-flight entry records its task (`asyncio.current_task()`), and the dedupe never joins an entry whose task is being cancelled (`Task.cancelling()`). Textual cancels the old group's workers before the new worker's first step, so the check sees that cancellation.
  - `00f12f02b4` (finding 2): the dedupe is now a loop. When a joined run resolves False because it was cancelled, and this reload's key is still the pending one, the reload fetches for itself. A joined run that failed or was superseded still returns its False.
  - `b585f97779` (re-review): the cancelled run's `except CancelledError` still counted as current, so it ended loading and pushed the pager one step before the joiner set loading again. A Next or Previous press in that step could start a page turn on the old snapshot. Joiners now register the completion they wait on (`_items_inflight_joined`). As committed, that change made a cancelled run with a joiner skip its whole cleanup, the pending tree scope included, which was a regression (next bullet).
  - `5bc9f1fd81` (third review): no joiner can clear the pending tree scope. A joiner's own scope is None, and a same-scope scope reload supersedes instead of joining. So a scope reload cancelled by a non-superseding `wc_items` start while mark-all-read's refresh waited on it left `_pending_tree_scope` set. The handler now skips only the loading reset, and only when a joiner waits and the run's own task is being cancelled, the same test the joiner applies before it fetches. A `CancelledError` that reaches the run any other way ends loading as before, because the joiner then returns False. Joiners are counted per completion (a `Counter`), so two joiners on one run cannot remove each other's registration.
  - Joining a live run that completes is unchanged.
- Tests, in `Tests/Watchlists/test_watchlists_pagination.py`:
  - `test_status_then_search_ends_on_the_final_query_whichever_reload_runs[fetch|rollback]` calls the real filter handler for a status change and then a search edit, with no await between them, so the status reload reads the final query. The search debounce is stretched, then re-armed through `_request_items_search_reload`, so the search reload starts while the status reload is parked.
    - `[rollback]` holds the cancelled run inside its rollback. A wrapper marks the search reload's first step. Once that step has run, the test asserts that the status reload's completion is still pending and that the search reload fetched for itself (`fetches == 2`) under its own in-flight entry.
    - `[fetch]` parks the status reload in its fetch instead: the usual order, which passes with or without the fix.
    - Every wait is bounded (`_wait_until` fails with "condition did not become true"); nothing waits on a sleep.
  - Review finding 5: the first version of `[rollback]` waited for `worker.is_running`, which textual sets in `_start` before the task's first step, and its pending-completion check held by construction, so it did not prove the order. `cfdff1748e` replaced both with the checks above.
  - `test_a_search_reload_joined_to_a_refresh_cancelled_later_still_commits` (finding 2) runs mark-all-read's refresh in its own group and lets the search reload join it. At the search reload's first step it asserts one fetch so far and the refresh's entry still in flight. It then cancels the group the way `a` and `u` do, with an exclusive start. From the cancellation on it records whether loading was shown at each pager push; the first push must still show it.
- Red/green:
  - `[rollback]`: at `e62853b9d0` (no guard) it failed with "the Read pane must end on the page for the final query". On the final tree with only the pre-join `cancelling()` check removed, it fails at the tightened check, "must fetch for itself" (`1 == 2`). The final-query assertions alone would pass there, because the post-join retry commits the page.
  - Finding 2's test: at head `78824d3d3c` it failed with "the typed query's page must commit once the joined refresh is cancelled", and it fails the same way on the final tree with only the retry removed. Its loading check failed at `fcbddf9f11`: the pushes showed `[False, True, False]`.
  - `test_a_cancelled_scope_reload_with_a_joiner_still_clears_its_pending_scope` (third review): `_request_tree_scope` for the current scope is parked in its fetch, mark-all-read's refresh joins it (asserted), and the debounced search reload cancels it. At `544896ff22` it failed with "the cancelled scope reload must clear its pending scope" (`TreeScope(kind='all', ...) is None`).
  - `test_a_joined_reload_ended_by_a_stray_cancelled_error_still_ends_loading` (third review): a refresh's fetch raises `CancelledError` itself while a second refresh waits on it (asserted). At `544896ff22` it failed with "no reload is left, so loading must not stay shown" (`True is False`).
  - All pass with the fix. Round 1's four new nodes passed in 5 of 5 separate runs, after the review fixes all nine Read-reload nodes passed in 3 of 3, and the thirteen on the final tree pass.
- Runs: see TASK-45982's notes; both tasks were checked on the same tree.
<!-- SECTION:NOTES:END -->
