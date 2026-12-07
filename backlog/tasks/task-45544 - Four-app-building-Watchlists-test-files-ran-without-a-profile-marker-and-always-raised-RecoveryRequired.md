---
id: TASK-45544
title: Watchlists app-building test files ran without a profile marker and raised
  RecoveryRequired
status: Done
created_date: 2026-12-07 21:47
labels:
- tests
- follow-up
- watchlists
priority: high
updated_date: 2026-12-07 21:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4037's Dev smoke job selected four Tests/Watchlists files and 149 of their tests failed with RecoveryRequired('raw_source_selection_changed'), the same locally on dev a5d53f5798 and 6c52973283. A whole-directory sweep found the same failure in 15 more files: 265 failed and 785 passed. All of these build the app through Tests/UI/app_factory.py, whose contract (ADR-126, TASK-36381) requires @private_profile_test or bootstrap_profile. They carried neither, so load_settings() hit the per-test config redirect and refused. No CI lane runs these files, so the red went unnoticed until a PR selected them as affected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No test under Tests/Watchlists raises RecoveryRequired
- [x] #2 Every bootstrap_profile test under Tests/Watchlists leaves config unwritten, or stubs a write incidental to what it pins; tests that assert persisted config run under @private_profile_test
- [x] #3 The artifacts pane's generate and cast helpers treat a table missing mid-recompose as not yet, still bounded by their deadline
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the RecoveryRequired to its contract in Tests/UI/app_factory.py.
2. Sweep Tests/Watchlists for every file that raises it.
3. Per file, log config writes, then choose bootstrap_profile, a writer stub, or @private_profile_test.
4. Tolerate a mid-recompose table lookup in the artifacts helpers.
5. Re-run the directory and file the failures the marker unmasked.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only, 15 files under Tests/Watchlists.

- `bootstrap_profile` on the whole file: artifacts_pane, artifacts_selection_in_place, artifacts_script_selection_in_place, briefing_presets_ui, artifacts_refresh_states, layout_hysteresis_probe, cold_read_swap, pagination, sources_pane, startup_reconcile, kept_briefings_modal.
- `bootstrap_profile` plus a stub of `watchlists_collections_screen.save_region_layout` where rail or region toggles only force a rebuild:
  - scoped_rebuilds and bulk_source_authoring (autouse fixture); bulk_source_authoring was already bootstrap_profile but saved the layout 14 times;
  - one test each in collections_screen and artifacts_pane.
  - A recorder in place of each stub logged the real saves (2, 25 and 14), so the stubs sit on the write path.
- `@private_profile_test` where a test asserts persisted config:
  - demo_banner: the two dismiss tests (`dismiss_daily_report_banner`);
  - cold_open_layout: four layout tests. `load_region_layout()` migrates and writes, and the fresh-restart test now uses the child profile's own config path instead of re-pointing `TLDW_CONFIG_PATH`, which itself raises RecoveryRequired;
  - startup_reconcile_scheduler_race: `test_the_app_captures_the_boundary_before_any_loop_exists` (`TldwCli()` init stamps config).
  - No assertion changed.
- Writers were found by temporarily logging every `config._write_raw_cli_config_unlocked` call with its test id and stack across the directory. Only writes inside private-profile children remained.
- `_press_generate` and `_press_cast` (artifacts_pane) query their table with `query(...)` and treat an empty result as not yet, bounded by their 20 s deadline.

Evidence, `Tests/Watchlists` at `-n 6`:
- Before: 265 failed and 785 passed, all RecoveryRequired.
- After, two runs: 19 failed / 1031 passed and 21 failed / 1029 passed, with zero RecoveryRequired.
- The 11 tests that fail in both runs are deterministic dev reds that RecoveryRequired had hidden, two of them in files this change does not touch (runs_pane, pane_filter_in_place). TASK-45546 owns them.
- The rest vary between runs (pagination, collections_screen, artifacts_pane). TASK-45545 owns them, and a CI lane for the directory.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
