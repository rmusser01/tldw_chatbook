---
id: TASK-46192
title: UI Fast Lane hybrid streams hit their deadline and a prompt-queue teardown flakes
status: In Progress
assignee: []
created_date: '2026-12-12 17:07'
updated_date: '2026-12-13 17:34'
labels:
  - ci
  - ui
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three UI Fast Lane reds in two 2026-12-12 runs came from no test assertion:
- Nightly 48959954247 (dev 87e7233194), shard 2: stream 3 printed "368 passed, 3 skipped in 2231.78s", then "stream 3 timed out at its deadline; it was stopped with its process group". Every test passed; the stream outran its deadline.
- The same nightly, shard 5: stream 2 printed `Tests/UI/test_scoped_collapsible_select_rules.py .F.` and was then stopped at its deadline. The failure's message was never printed, so its cause is unknown. All 5 nodes of that file pass serially on macOS (31.6 s; `test_settings_providers_models_has_no_leaked_geometry` alone takes 17 s).
- #4152's run 48950956301, shard 12: `Tests/UI/test_console_prompt_queue.py::test_shelf_pause_after_shelf_resume_lets_the_queued_turn_finish` errored in teardown with `sqlite3.OperationalError: no such table: console_trace_maintenance_state` and "Native app workers remain uncertain; config retirement refused". The change under test did not touch Console.

A stream killed at its deadline hides any failure it was about to print, and a teardown error turns an unrelated PR red.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each hybrid stream finishes within its deadline on the current UI census, or the deadline is set from measured stream durations
- [x] #2 A stream stopped at its deadline still reports the failures it has already seen
- [x] #3 The scoped collapsible/select failure is reproduced with its message and fixed, or shown to be a timeout artefact
- [x] #4 The prompt-queue shelf teardown no longer reads a missing trace-maintenance table, or the race is named and fixed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Read from the logs first (8 hybrid nightlies, 2026-12-06..13, and #4152's run 48950956301).

1. AC1 (deadline). Measure every runner's four stream times per nightly and the contention c of the green runners; replay a recording of those runs over the current census and layout. If the streams cannot fit the 45-min cap at 6 runners, the fix needs the hybrid matrix (workflow): write the exact lanes-PR lines (matrix legs, `HYBRID_RUNNERS`, re-record) in the notes. Do not edit `.github/workflows/*` here.
2. AC2 (report what was seen). Load the runner module into each stream and re-run as a pytest plugin (`-p scripts.ui_lane_hybrid_runner`) that prints each failed report the moment it happens, as the short summary's `FAILED|ERROR <node> - <message>` line plus its traceback, so it no longer depends on the stream's summary. In `run_tagged`, keep only the lines a stopped stream printed before its stop (a SIGINT can fail the test it interrupts), print where the stop begins, and annotate the failures it had reported. Failing-first tests in `Tests/CI/test_ui_lane_hybrid.py` (a stream that ignores SIGINT and SIGTERM still reports its failure; a line printed after the stop does not count), each with a negative control.
3. AC3 (scoped collapsible/select). Rebuild the timeline from the job's stamp (SIGINT, SIGTERM, the file's start), and reproduce locally: SIGINT into the file's second node, as the runner sends it. If the `F` comes from the stop, it is a timeout artefact; otherwise reproduce and fix it.
4. AC4 (prompt-queue teardown). Trace where `console_trace_maintenance_state` goes missing (which thread, which DB) and why the teardown raises it. Reproduce failing-first with a perturbation that widens the window; fix the product if it is wrong, else the test's setup/ordering, with evidence; negative control.
5. Checks: ruff F on changed files, `Tests/lint/ruff_gate.py`, preflight, all of `Tests/CI`, the changed test files.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
AC2 to AC4 are done in this branch. AC1 stays open: the fix needs the hybrid matrix, a workflow change. The lines for the lanes PR are below.

**AC1: the deadline (open; needs the lanes PR).** I read the 8 hybrid nightlies of 2026-12-06 to 12-13: 47632646877, 47790030458, 48028881853, 48270950218, 48514724422, 48754133631, 48959954247 and 49092466675. That is 48 runner jobs and 192 stream runs.
- 25 streams were stopped at the deadline, in 14 runner jobs, on 6 of the 8 nights.
- A stream starts about 0.9 min after the job's stamp and is stopped 38 min 10 s after it (39 min less the 50-s stop budget). That leaves it about 37.2 min of pytest.
- One machine's speed decides a runner's four streams far more than the deal does. Runner 3's streams took 24.8 to 26.0 min on 12-07, and all four were stopped at 37.2 min on 12-11. Stream times range from 23.7 min to 37.4 min and more.
- The green runners' measured contention c is 1.19 to 1.36 (the planning figure is 1.3), so contention is not the cause. The slow nights' runners are red, and red runners are never recorded, so the pin never sees them.
- I replayed a recording of those nights' green runner logs (`ui_lane_durations.record`) on today's census. With a re-deal, the heaviest stream holds 31.9 recorded stream-minutes at 6 runners (98% of the pin's 32.3; 33.5 in the stored layout, which is over it), 27.3 at 7 and 23.9 at 8. The recording passes `coverage_refusal` and `durations_problems`.
- Stopped streams, extrapolated from the share of their tests that had run, would have taken 41.7 to 45.2 min. That is 1.21 to 1.46 times their recorded load. At 8 runners, 23.9 × 1.46 = 34.9 min, plus 0.9 min to start, is under the 38.2-min stop. At 7 runners it is 39.9 min, which is over.
- So at 6 runners the streams cannot finish inside the 45-min cap. The fix is ADR-103's headroom procedure: add runner legs, as the serial lane adds shards. `HYBRID_RUNNERS` and the matrix must change in the same PR. Tests/CI pins them equal, and either change alone leaves census entries unrun or a leg red.

The lanes PR needs these four changes:
1. In `.github/workflows/derived-artifacts.yml`, job `ui-fast-lane-hybrid`, `strategy.matrix.include`, after `          - {leg: runner, slot: 5}`, add:
   `          - {leg: runner, slot: 6}`
   `          - {leg: runner, slot: 7}`
2. In `scripts/check_ui_pr_gate_census.py`: `HYBRID_RUNNERS = 8`.
3. Run `python scripts/ui_lane_durations.py 49092466675 48959954247 48754133631 48514724422 48270950218 48028881853 47790030458 47632646877`. The runner-count change re-deals the hybrid places. The first measured c is 1.24.
4. Add a dated note with these figures to the job's sizing comment ("6 runners x 4 streams ...") and to ADR-103's hybrid amendment (N = 6).

**AC2: a stopped stream reports what it had seen.** Changes:
- `scripts/ui_lane_hybrid_runner.py` is now also a pytest plugin, loaded into every stream and re-run with `REPORT_FLAGS` (`-p scripts.ui_lane_hybrid_runner`). It imports from the repository root, as the tests already import `scripts.*`.
- Its `pytest_runtest_logreport` prints each failure as it happens: the short summary's `FAILED|ERROR <node> - <message>` line, which `failed_tests` reads, and then the traceback. It looks the terminal reporter up at report time, because that reporter registers after a `-p` plugin's `pytest_configure` runs. The first version, which looked it up in `pytest_configure`, printed nothing, and the tests caught it.
- `run_tagged` prints `stream N passed its deadline; stopping it.` before the stop. It judges a stopped stream only on the lines printed before that, annotates `::error::stream N reported these failures before its deadline: ...`, and the serial re-runs read those lines. A SIGINT can fail the test it interrupts (AC3), so lines after the stop are not results.
- The runner's own lines now go through the pump lock. Before, an `::error::` line could interleave with a stream's line.

Tests: `test_a_stream_killed_at_its_deadline_still_reports_its_failure` (SIGINT and SIGTERM ignored, the stream killed, no summary and no junit, yet its failure and message are reported), `test_a_failure_the_stop_itself_causes_is_not_a_stream_result`, `test_a_serial_rerun_loads_the_report_plugin_too` and `test_the_report_plugin_loads_from_the_repository_root`. The existing stopped-stream and isolation tests were adapted.

Controls (each mutated, red, then restored and sha-checked):
- plugin silenced: 3 tests red;
- truncation removed: the stop-itself test red;
- flags dropped from the streams: the isolation test red;
- flags dropped from the re-runs: the re-run test red;
- wrong module name: the repository-root test red.

**AC3: the `F` was the stop itself.** Runner 6's stamp was 1797072409 (10:46:49). The SIGINT went out at 11:24:59 and the SIGTERM at 11:25:09. The file had started at 11:24:56.69, when the previous file's line was printed. So the SIGINT came 2.3 s in, while node 2 was running (node 2 alone takes 2.4 s here). pytest then ran on until the SIGTERM. A SIGINT only does that when the test it interrupts fails instead of ending cancelled.

Locally:
- The file passes 5/5 alone, in 59.7 s.
- A SIGINT at six offsets into node 2 (0.2 s to 2.0 s) ended the session cleanly each time.
- A SIGINT sent at node 2's `await app.push_screen(...)` (a scratch plugin) gave `F...`. The `CancelledError` cut the modal's mount short, and `run_test` re-raised the app's `NoMatches: '#console-settings-context-view'`. The node failed with that, and pytest went on. This is the CI shape.

There is no product defect.

**AC4: the race is named and fixed.** No retirement dropped the table:
- The test attached `CharactersRAGDB(":memory:")`, and each thread's connection to `:memory:` is its own empty database. A probe through `run_owned_db_call` showed the main thread sees `console_trace_maintenance_state` and a worker thread does not.
- The Console's legacy trace maintenance runs on worker threads. It starts 5 s after ui-ready and retries 1 s after each failure. CI's child log shows it failing during the test body.
- Disposal raises the error of a pass still in flight: once the runtime is disposed, `maintenance_error_must_propagate` is true, and `_dispose_owned` calls `maintenance_task.result()`. So the teardown failed only when a slow pass straddled it. "Config retirement refused" followed from that failed drain.

The product is right for the app's file-backed DB, so the fix is in the test's setup. It now uses a file-backed DB, `config_module.get_chachanotes_db_path()` in its private profile. It also turns `console.agent_runtime` off in config: with a file-backed source the turn took the agent runtime, and in 1 of 3 runs the test's own gateway never saw it.

Evidence, using a temporary perturbation (maintenance starts at once, retries at once, and each pass sleeps 2 s in its worker):
- The unmodified test reproduced the CI error 2/2, by the same path (`retire_test_app_owners`, `drain_created_runtimes`, `_dispose_owned`, `maintenance_task.result()`).
- With the file DB it passed 3/3. With the fix in place, switching back to the memory DB was red with the CI error. Restored, sha-checked.
- Whether a failing pass straddles the dispose depends on timing (1 run of the final version plus the memory DB passed). So the deterministic control counts the passes:
  - with the memory DB, all 5 passes failed with `no such table: console_trace_maintenance_state`;
  - with the final file-DB setup, 2 passes ran and none failed.
- With the perturbation removed, the diff holds only the fix. The test passes 5/5 (call 15 to 20 s; 13 s on the memory DB).

The same exposure applies to other mounted Console tests that use the memory default of `attach_chachanotes_db` (125 call sites). That is a follow-up task.

Files changed: `scripts/ui_lane_hybrid_runner.py`, `Tests/CI/test_ui_lane_hybrid.py`, `Tests/UI/test_console_prompt_queue.py`, `backlog/docs/lessons-testing-evidence.md` (two entries).

Checks (base 1d6794e3f4, macOS, all through run.sh):
- `ruff check --select F` on the changed files: clean.
- `Tests/lint/ruff_gate.py`: exit 0.
- preflight: all derived-artifact checks passed.
- `Tests/CI` at `-n 4`: 2463 passed, 2 skipped.
- `Tests/CI/test_ui_lane_hybrid.py`: 55 passed.
- `Tests/UI/test_console_prompt_queue.py`: 83 passed.
- None of these logs has an "Operation not permitted" line.
<!-- SECTION:NOTES:END -->
