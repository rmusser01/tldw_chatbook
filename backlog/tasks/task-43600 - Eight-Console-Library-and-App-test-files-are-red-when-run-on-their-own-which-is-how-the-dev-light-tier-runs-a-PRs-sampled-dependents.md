---
id: TASK-43600
title: >-
  Eight Console, Library and App test files are red when run on their own,
  which is how the dev light tier runs a PR's sampled dependents
status: Done
assignee:
  - '@claude'
created_date: '2026-12-01 02:10'
updated_date: '2026-12-05 01:51'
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
- [x] #1 Each of the eight files passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
- [x] #2 No test in these files writes the shared session profile's config or its cached `app_config` dict.
- [x] #3 The eight files keep passing in their usual UI lane shards.
- [x] #4 `Tests/App/test_scheduler_startup_deferral.py` passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
- [x] #5 `Tests/UI/test_library_ingest_resize_focus.py` passes when run on its own, one pytest process per file as `scripts/ci/run_light.py` runs it, with no `RecoveryRequired` error.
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

## Implementation Notes

The seven files, and the one dependent this task's own PR makes the light tier run, now pass on their own. Each file takes the route app_factory's docstring names. `Tests/conftest.py` and production code are unchanged.

**Routes**
- `@private_profile_test` (each test also takes `request`) on the app-building tests of the three files that save config or write into `app.app_config`:
  - `test_console_automatic_work_pause.py`: 6 tests, 13 nodes. `_app` persists a ready provider and assigns into the shared dict.
  - `test_console_fleet_history_navigation.py`: 4 tests, 6 nodes. They persist a provider, and one calls `save_setting_to_cli_config`.
  - `test_library_notes_reader.py`: 23 tests, 25 nodes. They write reader preferences into `app.app_config`.
  - Their widget-only and projection-only tests build no app and are unchanged.
- `bootstrap_profile` where no test does either:
  - a module marker on `test_library_ingest_provider_recovery.py`, `test_library_ingest_queue_journeys.py`, `test_library_ingest_recent_journeys.py` and `test_library_ingest_resize_focus.py`;
  - a node marker on `test_scheduler_startup_deferral.py::test_pre_ready_exit_does_not_start_the_scheduler`. Its neighbour boots in a subprocess profile of its own and needs nothing.

**Scope**
- The seventh file is the coordinator's addition (criterion #4).
- The eighth, `test_library_ingest_resize_focus.py` (criterion #5), came from computing this PR's own light-tier selection with `tier_policy.select_changes` over the branch range. The file imports helpers from the queue and recent journey files, so it is selected. It was red alone at the base and at the first head the same way (12 nodes). Without a route, this PR would have failed its own light tier.
- With the wall gone, one notes-reader node failed on its own assertion, at base under the marker and at head alike: `test_database_note_status_header_paints_actionable_detail`. Its validation case still expected "Next: Retry Save.", which TASK-34000.10 (M-4) removed on purpose for a standing veto; `test_library_note_autosave_veto_in_place.py` pins that. The case now asserts that no "Next:" is painted.

**Evidence** (local, under the scratch-profile wrapper)
- Base `bacc7da38f`, each file alone with `run_light.py`'s flags: 87 reds (13, 6, 16, 16, 8, 25, 3), the same counts as CI's runs, plus resize focus's 12. Every one was `RecoveryRequired: raw_source_selection_changed`. These are the red evidence; no new test was added.
- Head, `scripts/ci/run_light.py` itself over the branch's selection (`Tests/CI` plus 11 targets: the eight files and the three base smoke files): exit 0.
  - Per process: `Tests/CI` 2319 passed; scheduler 4, automatic work pause 14, fleet history 10, provider recovery 16, queue 16, recent 8, resize focus 12, notes reader 38 passed.
  - No `RecoveryRequired` anywhere. No failing id at head, against 99 at base.
- Criterion #2:
  - A private-profile test's app runs in a child process with a fresh profile, so its writes never reach the session profile.
  - For the 55 bootstrap-route nodes, a temporary probe plugin (not committed) ran at head. Across each test call, the shared `config.toml` stayed byte-identical and no `RecoveryRequired` was constructed.
  - Beyond the factory's own seeding (`build_test_app_config` merges `tldw_api.base_url`, sets `first_run.setup_completed` and pops `_first_run`), the cached dict changed in place only by product code: `TldwCli.__init__` stamps `library.rail_state` (its file write is patched out by the factory), and in the scheduler test the Console's own boot sets `console.rail_state` and `console.conversation_browser`.
  - No test body writes either. The conftest drops config.py's caches after every bootstrap test (TASK-36478).
- Criterion #3: no PR lane runs any of the eight files. None is in `scripts/ui_pr_gate_census.txt` or a workflow step, and `tier_policy._lanes` finds no lane for any of them; they run in the full run's sharded `pytest Tests/UI` job and the nightly. Run as the UI lane runs its entries (all eight files together, lane flags, `-n 4`): 118 passed at head, against 99 failed and 19 passed at base.
- `Tests/Architecture`, serially: the same 6 failures at base and head (the size-ratchet rows for `Agents/agent_service.py`, `DB/AgentRuns_DB.py`, `DB/ChaChaNotes_DB.py`, `Notes/notes_sync_runtime.py` and `Personal_Context/repository.py`, and `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`). Preflight (Python 3.12) passes. `ruff check tldw_chatbook --select F` is clean and `Tests/lint/ruff_gate.py` passes. The edited test files carry no new ruff findings or format drift beyond what the base already had.
- Local light-tier time for this selection was about 20 min at load 25-30. CI ran about 0.4x of loaded local time per the census notes, and the light job's cap is 30 min.
- Lesson added to `backlog/docs/lessons-testing-evidence.md`: on the bootstrap route the app constructor itself writes into the cached `app_config`, so criterion #2 is checked as the tests' own writes, with the probe described there.

**After the rebase onto dev 28172426cc (2026-12-05)**
- The file runs alone (as `run_light.py` runs it) showed one intermittent red: `test_mount_seed_discovers_saved_results_without_badges`. It failed at teardown, where Console disposal raised `SqliteRetirementIncomplete("sqlite_retirement_incomplete:AgentRuns")` and the conftest then refused config retirement. It was 3 of 7 runs on the rebased head and 1 of 5 on the reviewed head 5650934eb1, so the rebase did not cause it.
- Cause, from a stack dump taken when `close_idle_connections` refused (a throwaway patch, not committed): the seed starts a wake delivery, and `_deliver` reads `pending_progress_sources` through `run_owned_db_call` on a worker thread (`console_fleet_wake.py:1169`). When the test left mid-read, disposal cancelled the delivery (`ConsoleFleetWakeCoordinator.dispose`). `_deliver` swallows the cancel and its task ends, but the read's thread runs on, so AgentRuns retirement found the handle in use. That gap is in production code: disposal joins delivery tasks before retiring AgentRuns (TASK-42028), and a cancelled task can end before its read does. Filed as TASK-44744.
- Fix: the test now waits until the delivery has ended. The seeded result has no work chain, so the delivery pauses it as `legacy_lineage` (`pause_reason`), and `cid` leaves `delivering_conversation_ids()`; no further delivery starts after that.
- With the fix: 10 of 10 file runs pass, two at a time at load ~21, and the dump patch recorded no refusal.
- `Tests/UI/test_console_fleet_wake_wiring.py`'s mount-claim test has the same shape (it leaves once `has_pending`). It is not one of the eight files and was not run here; TASK-44744 names it.
