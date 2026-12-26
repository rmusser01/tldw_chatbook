---
id: TASK-49037
title: A slow private database helper start can stop the app
status: Done
assignee: []
created_date: '2026-12-25 17:45'
labels:
  - bug
  - database
  - reliability
dependencies: []
references:
  - tldw_chatbook/DB/private_sqlite_process.py
  - tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while working on TASK-49035. The app opens a private database through a helper process and gives it 5 seconds to start and answer. On a very busy machine that is not always enough, and the open then raises `HelperTimeoutError`. In at least two places nothing handles it, so one slow start ends the whole app instead of showing an error or trying again:

- the start-up worker `resume_startup` (group `research_source_association_startup`), seen once while the full app was starting;
- the Schedules page's `on_mount`, through `_refresh_owner_select`, seen once while the page was opening. That read runs on the UI thread, so a slow start also freezes the page.

Both were seen on dev b1fa51f79b with the tests held to a Mac's efficiency cores (`taskpolicy -b`) at a one-minute load of about 65 to 190. It was not seen at normal speed. TASK-45990 and TASK-46140 cover a helper that closes without a reply, not one that is slow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A helper that starts too slowly during start-up or while the Schedules page opens does not stop the app
- [x] #2 The user is told what could not be opened and can try again, or the app tries again itself
- [x] #3 Other start-up workers and page openings that read a private database are checked, and the result is recorded
- [x] #4 A test that makes the helper time out is red before the fix and green after
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force a genuine `HelperTimeoutError` by cutting the helper's limit for one database, and pin both reported places red.
2. Stop a worker's slow open from ending the app in the one place every worker failure passes, `LifecycleMixin._handle_exception`.
3. Make the start-up research resume and the scheduler loop try again themselves.
4. Move the Schedules mount reads off the UI thread, show the failure, and try again a bounded number of times.
5. Check the other start-up workers and page openings and record the result.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The helper, its 5 s limit and its safety checks are unchanged; only what happens after a timeout changed.

- **Any worker** (`app_lifecycle.py`): a worker that ends with `HelperTimeoutError` no longer exits the app. The crash record is still written and the user gets a notice. Only this error type and only a worker's own failure (a `WorkerFailed` raised by `worker.wait()` in a handler still exits, because that handler's message loop has ended); everything else still goes to Textual's exit. An AST count found 632 `run_worker` calls in `app*.py` and `UI/` that keep the default `exit_on_error`, so one guard covers them rather than an edit at each.
- **`resume_startup`** (`app_ingest_queue.py`): tries again after 5, 15 and 30 s, says so once, and asks for a restart if all tries fail. It only picks up unfinished work, so running it again is safe. A timeout in one operation's own bookkeeping used to be only logged; `report_resume_failures` now raises it after logging all outcomes, so it is tried again too. A timeout while linking a source is still recorded as that source's failure, as before, and the user can retry it there.
- **Scheduler loop** (`app.py`): found in the check below. With the guard alone the app would stay up with a dead scheduler and no reminder would fire, so it now restarts itself every 5 s and tells the user once. `run()` reloads its queue on entry, and a run's final status is written by row id, so a restart cannot leave a live run marked failed. A delivered reminder whose row could not be marked is not redelivered: `SchedulerLoop._mark_dispatched` repeats only the mark, which a timed-out open never wrote. A manual run whose queue reload times out after delivery is no longer reported as failed.
- **Schedules** (`schedules_workbench.py`, `scheduling_service.py`): the sync state and both badge counts are one read on a worker thread instead of three on the UI thread, single-flight. A failure shows "Could not read sync status" in the header plus a notice, and retries three times 5 s apart. The queue load retries the same way on its own. Until the first read finishes the header says "Checking sync status…" rather than claiming to be synced. A timed-out automations read now counts as a failed load instead of showing no automations. `list_tasks`, the queue load's reminder read, also moved off the UI thread.

Checked for the same gap (AC #3):

| Place | Result |
| --- | --- |
| Scheduler worker | Had the gap, and would have stayed dead; now restarts |
| Research held-job reconcile, paste-staging sweep, settled-source resume | Already contained |
| Notes deletion poll, Dreams boot reconcile, legacy Buddy copy | Already contained |
| ChaChaNotes and Subscriptions search backfills | Already contained: they log and run again at the next start |
| Dreams catch-up | Had the gap; now covered by the shared guard, and runs again at the next start |
| Actor pack recovery, tool packs, workspace agents, ingest restore | Already `exit_on_error=False` or contained |
| Pages that read a database while mounting | Only Schedules did so unguarded, by a syntax-tree walk of `on_mount`, `on_show`, `on_screen_resume` and `compose` with the methods they call on the same class. The Evals editors read while composing, through a connection already held for the thread. |
| Modals and widgets, same walk over `Widgets/` | `ResponseRulesModal` reads its store on the UI thread while mounting. It is not a page; a timeout there closes the dialog with TASK-32533's notice and the app stays up. |

Not changed: a button handler that writes on the UI thread (for example Clear on the sync bar) is not a worker or a page opening; TASK-32533's keep-alive handles it.

Tests: `Tests/App/test_slow_private_database_helper.py`. The helper is really spawned and really times out for the start-up worker, the Schedules page, any worker and the scheduler. Both reported places failed with `HelperTimeoutError` before the change. `test_schedules_results_tab.py` and `test_schedules_unified_list.py` were already red on dev for lack of the `bootstrap_profile` mark; they carry it now. CI also ran three out-of-date tests that fail on dev: two in `test_schedules_unified_list.py` (an overlay push that became a coroutine, a stub without `sync_target_owner_id`) and the renamed "Executable" label in `test_ux_batch7.py`. Only the tests changed.
<!-- SECTION:NOTES:END -->
