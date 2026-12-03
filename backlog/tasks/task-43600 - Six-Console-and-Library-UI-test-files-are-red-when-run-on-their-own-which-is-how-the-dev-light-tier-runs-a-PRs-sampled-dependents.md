---
id: TASK-43600
title: >-
  Six Console and Library UI test files are red when run on their own, which
  is how the dev light tier runs a PR's sampled dependents
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-01 02:10'
updated_date: '2026-12-03 22:50'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - ci
dependencies: []
priority: high
references:
  - Tests/UI/test_console_automatic_work_pause.py
  - Tests/UI/test_console_fleet_history_navigation.py
  - Tests/UI/test_library_ingest_provider_recovery.py
  - Tests/UI/test_library_ingest_queue_journeys.py
  - Tests/UI/test_library_ingest_recent_journeys.py
  - Tests/UI/test_library_notes_reader.py
  - Tests/App/test_scheduler_startup_deferral.py
  - Tests/UI/test_library_ingest_resize_focus.py
  - Tests/conftest.py
  - Tests/UI/app_factory.py
  - scripts/ci/run_light.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-42521 the dev light tier runs each selected test file in its own pytest process (`scripts/ci/run_light.py`), and its selection includes a capped, deterministic sample of a PR's dependents. A dependent that is red on its own on dev therefore fails every PR that samples it, whatever the PR changed, and the merge queue evicts that PR after two runs.

Two PRs were blocked this way on 2026-11-30:
- #3836 was evicted after 19 reds in its sampled dependents (run 46527245191): 13 in `Tests/UI/test_console_automatic_work_pause.py` and 6 in `Tests/UI/test_console_fleet_history_navigation.py`.
- #3824's run 46517159703 had 65: `test_library_ingest_provider_recovery.py` 16, `test_library_ingest_queue_journeys.py` 16, `test_library_ingest_recent_journeys.py` 8, and `test_library_notes_reader.py` 25.

Every one is `RecoveryRequired: raw_source_selection_changed`, raised in the test body by `_build_test_app()` -> `build_test_app_config()` -> `load_settings()`. This is the TASK-38111 / TASK-37141 class:
- `Tests/conftest.py` imports `tldw_chatbook.Chunking` eagerly, so the config participant is registered at collection with the session profile's config path. Measured on dev cad3453e54 with a stack recorded at registration.
- The per-test redirect then moves `TLDW_CONFIG_PATH`, and the in-test `load_settings()` is refused.
- `Tests/UI/app_factory.py` asks callers of `_build_test_app()` to be `bootstrap_profile` or `@private_profile_test`, and these six files are neither.

The usual fix, a module-level `bootstrap_profile` marker, does not fit all six, because the marker is meant for tests that neither save config nor assign into `app.app_config`:
- `test_console_automatic_work_pause.py:80` assigns into `app.app_config`.
- `test_console_fleet_history_navigation.py:422` calls `save_setting_to_cli_config`.
- `test_library_notes_reader.py` asserts on `app.app_config` writes.

The marker may suit the other three; each needs checking.

On a developer Mac more files fail on their own with this error than in CI: `test_console_headless_approval.py`, `test_library_canvas_sync_defects.py` and `test_library_crit8_polish_media.py` refuse locally but pass alone in CI. So a local run on its own is not a reliable proxy for the light tier here.

A seventh file fails the same way (added 2026-12-03). PR #3983's light-tier run 47194676923 (job 144576832283) failed `Tests/App/test_scheduler_startup_deferral.py`: its three `test_pre_ready_exit_does_not_start_the_scheduler` nodes (`[quit]`, `[shutdown]`, `[setup_failure]`) raised `RecoveryRequired: raw_source_selection_changed`. They also build the app with `_build_test_app()`. Like the other six, the file needs checking for config saves and `app_config` writes before a route is chosen.

An eighth file comes with the fix itself (added 2026-12-03). `Tests/UI/test_library_ingest_resize_focus.py` imports helpers from the queue and recent journey files, so the light tier samples it for any PR that edits them, this task's PR included. It is red on its own at the base the same way (12 nodes, `raw_source_selection_changed`), so without its own route this task's PR would fail its own light-tier run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the six files passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
- [ ] #2 No test in these files writes the shared session profile's config or its cached `app_config` dict.
- [ ] #3 The six files keep passing in their usual UI lane shards.
- [ ] #4 `Tests/App/test_scheduler_startup_deferral.py` passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
- [ ] #5 `Tests/UI/test_library_ingest_resize_focus.py` passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
<!-- AC:END -->

## Implementation Plan

1. Reproduce at the base: run each of the seven files alone, one pytest process per file with `run_light.py`'s flags (`--timeout=180 --tb=short`), and record the failing ids.
2. Pick a route per file, as app_factory's docstring and the coordinator's ruling ask (no edit to `Tests/conftest.py`):
   - `@private_profile_test` on the app-building tests of a file whose tests save config or write into `app.app_config`: `test_console_automatic_work_pause.py` (assigns into the shared dict and persists a ready provider), `test_console_fleet_history_navigation.py` (persists a provider and calls `save_setting_to_cli_config`), `test_library_notes_reader.py` (writes into `app.app_config`).
   - `bootstrap_profile` for a file whose tests do neither: the three Library ingest journey files and the scheduler deferral file, if a temporary probe confirms that, under the marker, the shared config file does not change during any test and no `RecoveryRequired` is raised.
   - Tests that build no app need neither and stay as they are.
3. Show each file passes alone at the head the same way, and compare failing ids per file, head against base.
4. Criterion #3: check which PR lane runs each file, and run each changed file as the UI lane runs its entries (lane flags, `-n 4`).
5. Ruff, preflight, `Tests/Architecture` serially against the base's own failures.
