---
id: TASK-45545
title: Make the intermittent Tests/Watchlists failures deterministic and give the directory
  a CI lane
status: To Do
created_date: 2026-12-07 21:47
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
- [ ] #1 Each intermittent failure is attributed from captured state as a test race or a product race, and fixed at its cause
- [ ] #2 Tests/Watchlists passes in repeated whole-directory runs under load, apart from tests another task owns
- [ ] #3 A CI lane runs Tests/Watchlists
<!-- AC:END -->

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

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
