---
id: TASK-45545
title: Make the intermittent Tests/Watchlists failures deterministic and give the directory
  a CI lane
status: Done
assignee:
  - '@claude'
created_date: 2026-12-07 21:47
updated_date: '2026-12-12 03:50'
labels:
- tests
- follow-up
- watchlists
- flaky
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Once Tests/Watchlists stopped raising RecoveryRequired (TASK-45544), two whole-directory runs at -n 6 still had 19 and 21 failures. Eleven failed in both runs and are owned elsewhere. The rest varied between runs and mostly pass alone: pagination (scope and query replacement), collections_screen (star, read toggle, mark-all-read undo, search, hostile input), artifacts_pane (export button, failed-audio error text, on-screen layout) and briefing_presets_ui. Symptoms seen: NoMatches on #artifacts-script-detail, #artifacts-scripts-table and #artifacts-table mid-recompose; a briefing list with region.width == 0; script_audio None; WorkerCancelled. No CI lane runs most of these files, so the tier policy picks them only as affected, and they rot unseen in between.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each intermittent failure is attributed from captured state as a test race or a product race, and fixed at its cause
- [x] #2 Tests/Watchlists passes in repeated whole-directory runs under load, apart from tests another task owns
- [x] #3 A CI lane runs Tests/Watchlists
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run Tests/Watchlists whole at -n 6 under load, repeatedly; attribute each failure from its captured state (probe where the log does not settle it).
2. Fix test races by waiting, bounded, on the state each assertion reads; fix product races in the product with a test that fails without the fix.
3. Give the directory a CI lane the owner picks (owner decision 2026-12-11: a nightly-only job).
4. Local review, then repeated whole-directory runs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Mount-load race (PR #4039 smoke: 16 IndexErrors). The screen's mount worker
(`wc_items`, `_replace_items_snapshot(reason="return_to_read")`) is still in flight
when a test seeds rows or swaps `screen._controller`, so the test's own
`_replace_items_snapshot(reason="initial")` joins that load via the in-flight dedupe
and gets stale or real-controller rows. Fix (tests only): a settle helper in
`test_watchlists_collections_screen.py` (`_initial_snapshot_after_mount`, used at all
32 seed-then-snapshot sites) and the same settle, imported, in `_open_screen` of
`test_watchlists_pagination.py` before the mock goes in. Settled = no in-flight
replacement AND no unfinished `wc_items` worker; the worker is queued in `on_mount`,
so a not-yet-started load is still an unfinished worker. Negative control: a
temporary autouse fixture made the real controller's `list_reader_items_page` read
then sleep 0.5s. Unfixed, `test_s_toggles_star_on_the_open_item`,
`test_o_opens_the_open_items_url` and
`test_interrupted_next_keeps_committed_page_reader_and_snapshot[cancel|failure]` all
failed with IndexError (4 failed); fixed, 4 passed. Both files: 64 failed unfixed vs
15 fixed (the 15 are tree/rail tests that never take the helper and are sensitive to
the slow probe, not this race). Probe reverted. Other intermittents and the CI lane
remain open.

Superseded workers (PR #4039 smoke: 2 `WorkerCancelled` in artifacts_pane). A newer
Artifacts load cancels an older one, and `host.workers.wait_for_complete()` raises
`WorkerCancelled` for the replaced worker. `_settle_workers(host)` in
`test_watchlists_artifacts_pane.py` waits on each worker and suppresses only
`WorkerCancelled`, as `Tests/UI/test_console_agent_rail.py` does (TASK-42469). It
replaces all 68 calls in artifacts_pane, artifacts_selection_in_place and
artifacts_refresh_states. Negative control: a temporary probe test superseded one
exclusive worker. `wait_for_complete` raised `WorkerCancelled`, `_settle_workers`
settled it, and a worker that raised still failed `_settle_workers` with
`WorkerFailed` (3 passed). Probe deleted. collections_screen, cold_open_layout,
bulk_source_authoring, layout_hysteresis_probe and scoped_rebuilds still call
`wait_for_complete` (38 sites); no cancellation has been seen there.

Follow-up commit e56fe42d9a (another session):
- Replaced the citation open's hard-coded 50 ms timer with a parked
  `_pending_citation_item` that opens once the Read list is mounted and its load has
  committed.
- Hid the Read list's empty state while the retry banner shows.
- Settled tree-scope commits, the presets modal mount and mount-time pagination
  workers in the tests.
- Made `_press_generate`/`_press_cast` raise at their deadline.

Review fixes on top:
- A parked citation is now tied to the Reader query in force when it was clicked. It
  is dropped when the load it waits on fails, or when a different query commits
  first; otherwise a later unrelated refresh or search pulled the user back to it.
  `Tests/Watchlists/test_watchlists_citation_pending.py` pins both cases plus a
  positive control. On the pre-fix product, the two bug tests failed and the control
  passed.
- `_settle_workers` waits for workers started while it waits, for at most 50 rounds,
  then fails naming them.
- The extra pagination mount-group wait fails instead of falling through.
- Tests/Watchlists at -n 6, twice: 6 and 4 failed, 0 RecoveryRequired. Three are
  TASK-45546's untouched files. The rest are artifacts_pane render races under load:
  cast, generate, and on-screen layout. They pass alone, so they stay here with the
  CI lane.

Round of 2026-12-11 (branch fu/watchlists-reds, with TASK-45540 and TASK-45546):
- Test races, each from a failing run's captured state, fixed by waiting on the
  state the assertion reads: about twenty across artifacts_pane (stop, export,
  cadence, refusal toasts, painted tables via `_painted_once`, layout width),
  collections_screen (tree moves, undo retry, header summary mid-swap, local
  switch, rename) and the Synthesize/Play/Serve presses. The scope-reload pair
  is the test's own race: a mount-time tree snapshot landing after the test
  seeded reverted the scope to All (a probe slowing the mount read reproduced
  2 of 44; loading the tree first held 48 of 48).
- Product race (sweep ceiling): every UI zombie sweep snapshots the claims on
  the event loop and UPDATEs later on a thread, so a generation claiming and
  inserting in between was failed as interrupted. Each sweep now reads
  `startup_reconcile.latest_row_id` first and passes it as `max_row_id`.
  `Tests/Watchlists/test_watchlists_sweep_ceiling.py`: all six race tests fail
  with the screen change reverted. Reach: in the shipped app the coordinator
  turns the briefing sweep off, so the briefing half only mattered under the
  test harness where it was caught; Cast and Synthesize are the halves a user
  can hit (review found the audio half, fixed in the same branch).
- CI lane (owner decision 2026-12-11, "Nightly-only job"): `watchlists-dev` in
  derived-artifacts.yml runs the directory at -n 4 on the nightly dispatch
  (each push to dev when tiered CI is off), never on a PR and outside the
  aggregate; it ignores the two rider files. Pinned by
  `test_watchlists_run_nightly_only_and_once_per_file`.
- Not fixed here: the scheduler-race test's remaining intermittent failure
  is `HelperUnavailableError` from the private SQLite helper (TASK-45990).
  A second section-tab press during a section swap can still be lost
  (TASK-46020).

Final rounds (2026-12-12):
- Whole-directory runs kept finding the same shape: a test acted after one
  pause or a fixed sleep, before the screen had. Each was fixed by waiting,
  bounded, on what the test then reads: Keep/Synthesize/Play/Export/Generate
  outcomes, Select-change writes, committed tree moves, mounted forms (rules
  and sources panes), opened items. Tests that hand-seed tree or arrivals
  state first let the mount-time loads land; scoped_rebuilds' `_open` waits
  for its load workers and pending recomposes, so count windows no longer
  count the open's own rebuilds.
- Every failure was sorted from its own traceback (permission error, private
  SQLite helper fault, or real) with a small classifier, because this machine
  had macOS "Operation not permitted" read bursts throughout.
- Two whole-directory runs at -n 6 on f736883679: 32 and 12 failures, all
  permission errors (8, 7) or helper faults (24, 5; TASK-45990); 0 real.
- Three local reviews; every finding fixed, including waits that could pass
  before the action had any effect (double presses, refused replays, the
  failed-cast detail). The review's "0 sources" header frame is a product
  glitch, filed as TASK-46050.

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Tests/Watchlists no longer fails intermittently for its own reasons: every
race found under parallel load was attributed from captured state and fixed
where it lives. One product race (the zombie sweeps' missing row ceiling,
now `startup_reconcile.latest_row_id`) and the rest test races, each now
waiting on the state its assertion reads. The directory has a nightly-only
CI lane (`watchlists-dev`). Remaining intermittent failures belong to
TASK-45990 (private SQLite helper); follow-ups TASK-46020 and TASK-46050.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
