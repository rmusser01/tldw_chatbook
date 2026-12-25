---
id: TASK-48906
title: Keep following a selected watchlist run that lasts over a minute
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 01:32'
updated_date: '2026-12-25 01:32'
labels:
  - watchlists
  - bug
priority: medium
dependencies:
  - TASK-48791
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists Runs tab follows a selected running run by itself, but only for one minute. A run that finishes later keeps showing "running", with Cancel available and no results, until the user refreshes or selects it again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A selected run that finishes after more than a minute updates its row, detail and buttons without a refresh or a new selection.
- [x] #2 Following stops when the run ends, the selection moves or the Runs tab closes.
- [x] #3 A followed run is checked at most once a second, and less often after the first minute.
- [x] #4 A run selected while it is still queued is followed too.
- [x] #5 A followed run that has been deleted leaves the Runs tab instead of being asked about for as long as it stays selected.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check why the poll stops after 60 ticks, and reproduce it with a test that does not wait a minute.
2. Let the poll last as long as the run is live, selected and mounted, slower after the first minute.
3. Run the pane tests and the shell tests that use the Runs pane, and check a run of more than a minute in the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`RunsPane.run_poll()` looped `for _ in range(60)`. It now runs until one of its exits: another selection, a run that has ended, or a cancelled worker (Textual cancels it when the pane unmounts). It ticks once a second for the first minute, then every five seconds, because each tick is a request on the server backend. The limit came with the first version of the pane, whose commit gives no reason for it.

**The load path needs no change.** `_load_runs_for` replaces the rows without updating the selected run, so the row could say "completed" while the detail and buttons followed the old record. That lasted only because the poll had stopped: the next successful read now corrects it.

**From the code review (Claude Opus).** AC #4 and #5 were added for two of its findings. The poll started only for a "running" run, though local runs begin as "queued". A deleted run would now have been polled without end, so a "not found" answer asks for a list refresh, which already drops a missing selection. It asks once per selection: a server that answers 404 to everything would otherwise raise an error message on every tick. If that one refresh fails, the run stays until the user refreshes or selects another. The repeated staleness check in `_refresh_running_run` became a local helper, which keeps the screen under its size limit.

**Not changed.** Each tick replaces a read still in flight, and `test_newer_same_run_tick_supersedes_an_older_cancellation_resistant_tick` pins that. On a server that takes longer than five seconds to answer, the run therefore stays stale until a refresh.

**Verification (2026-12-24, on this branch, cut from PR 4393).** `test_a_run_is_followed_past_the_first_minute_until_it_ends` stopped at exactly 60 ticks before the fix. In the running app, on a throwaway profile, a run that finished 80 seconds after it was selected updated its row, detail and both buttons within five seconds, with no input. That check included the queued and deleted-run changes, but not the later once-per-selection limit.

**Files.** `runs_pane.py`, `watchlists_collections_screen.py`, `Tests/Watchlists/test_watchlists_runs_pane.py` and `Tests/UI/test_watchlists_destination_shell.py`. One docstring in `Tests/UI/test_watchlists_run_detail.py` still says the poll lasts "up to a minute". Editing it makes CI run that file, where 46 of 50 tests fail on `dev` because their fake service lacks `list_reader_items_page`; PR 4148 adds it.
<!-- SECTION:NOTES:END -->
