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
- 25 streams were stopped at the deadline, in 14 runner jobs, on 6 of the 8 nights. One of them had finished: job 150591216469 (runner 3, 12-12), stream 3, printed `368 passed, 3 skipped in 2231.78s` 2.0 s before its cutoff and was stopped while still exiting (exit 124). That leaves 24 real overruns and 1 exit-latency stop.
- A stream is stopped 38 min 10 s after the job's stamp (39 min less the 50-s stop budget). Its pytest starts about 0.9 min after the stamp, and its tests start at `collected`: 1.36 to 2.11 min after the stamp over all 192 streams (median 1.68). That covers setup, pytest startup and four contended collections, and ADR-103 line 873 budgets about 2.0 min for it. Recorded stream-seconds (`file_seconds`) start at `collected`, so the arithmetic below charges 1.9 min before them, leaving about 36.3 min of recorded work.
- One machine's speed decides a runner's four streams far more than the deal does. Runner 3's streams took 24.8 to 26.0 min on 12-07, and all four were stopped at 37.2 min on 12-11. Stream times range from 23.7 min to 37.4 min and more.
- The green runners' measured contention c is 1.19 to 1.36 (the planning figure is 1.3), so contention is not the cause. The slow nights' runners are red, and red runners are never recorded, so the pin never sees them.
- I replayed a recording of those nights' green runner logs (`ui_lane_durations.record`) on today's census. With a re-deal, the heaviest stream holds 31.9 recorded stream-minutes at 6 runners (98% of the pin's 32.3; 33.5 in the stored layout, which is over it), 27.3 at 7 and 23.9 at 8. The recording passes `coverage_refusal` and `durations_problems`.
- How slow the slow nights are, measured on the stopped streams: the files each had completed took 1.00 to 1.36 times their recorded stream-seconds (`file_seconds` of the stream's log against the replayed recording, for completed files only). Their whole streams would have taken an estimated 35.8 to 42.6 min. Review: my first estimate (1.21 to 1.46) extrapolated by the share of the stream's tests that had run, which counts a 0.1-s test the same as a 20-s one.
- So at 6 runners the streams cannot finish inside the 45-min cap: the heaviest (31.9 recorded minutes) needs 31.9 × 1.36 + 1.9 ≈ 45.3 min against a 38.2-min stop. (Review: the first version charged 0.9 min, not 1.9, before the recorded seconds.) The fix is ADR-103's headroom procedure (runner legs in place of shards), a longer cap, or both. `HYBRID_RUNNERS` and the matrix must change in the same PR: Tests/CI pins them equal, and either change alone leaves census entries unrun or a leg red.

Options for the owner (review of 2026-12-13). Tolerance is (stop − 1.9 min) ÷ the heaviest stream's recorded minutes: how much slower than recorded that stream may run and still finish. It assumes `STREAM_DEADLINE_MINUTES` = cap − 6, as today. The worst slowdown seen on these 8 nights is 1.36×.

| Runners | Cap | Tolerance |
|---|---|---|
| 8 | 45 min (today's) | ≈1.52× |
| 7 | 45 min | ≈1.33× (below the 1.36× seen: over) |
| 7 | ≈50 min | ≈1.51× |
| 6 | ≈55 min | ≈1.45× (no room for census growth) |

A further owner option, for the exit-latency stop above: judge a stream that printed pytest's final result line before its stop by that line (red only if it reports failures or errors), and warn that its exit overran. Caveat: an exit that hangs after the summary can itself be a defect, for example a leaked non-daemon thread that interpreter exit joins (see "A summary followed by a hang..." in lessons-testing-evidence), and judging by the line would hide it. This branch does only the cheap part. A stream that exits during the 0.5-s settle before its stop keeps its own exit code. That would not have saved the 368-passed stream, which was still exiting more than 2 s after its summary.

A cap change also moves `JOB_CAP_MINUTES`, `STREAM_DEADLINE_MINUTES` and `RUNNER_DEADLINE_MINUTES` (Tests/CI pins them to the cap). It also moves the ADR's "about 32 recorded stream-minutes" (`ADR_STREAM_MINUTES` is computed from the cap).

The lanes PR, for the 8-runner option:
1. In `.github/workflows/derived-artifacts.yml`, job `ui-fast-lane-hybrid`, `strategy.matrix.include`, after `          - {leg: runner, slot: 5}`, add:
   `          - {leg: runner, slot: 6}`
   `          - {leg: runner, slot: 7}`
2. In `scripts/check_ui_pr_gate_census.py`: `HYBRID_RUNNERS = 8`.
3. Run `python scripts/ui_lane_durations.py 49092466675 48959954247 48754133631 48514724422 48270950218 48028881853 47790030458 47632646877`. The runner-count change re-deals the hybrid places. The first measured c is 1.24.
4. Add dated notes; do not rewrap the existing text. `test_the_hybrid_pin_breaks_at_the_contention_the_adr_names` pins `"Until stream\n    # times are recorded, the pin (15% margin) holds up to c of about 1.56"` in the workflow, and "about 1.56" and "about 32 recorded stream-minutes" in both the workflow and the ADR. Put each note below the text it amends. The notes cover:
   - The workflow's sizing comment above `ui-fast-lane-hybrid`: "6 runners x 4 streams ..." and "About 160 runner-minutes a run, 7 jobs, 7 runners at peak" (now 9 jobs, 9 runners at peak).
   - ADR-103, line 804: "hybrid mode holds 7" (now 9 at peak).
   - Lines 813-814: N = 6 runner legs, 24 streams (6 × 4); now 8 and 32.
   - Line 841: "a first measured c above it means a 7th runner leg". The first measured c is 1.24, but the recorded stream times, not c, now set the count.
   - Line 852: "22 eligible test jobs per PR ..., 22 concurrent test runners, 23 with perf-guard. A UI-source dev PR runs 7 UI jobs" (now 24, 24, 25 and 9).
   - Line 871: "N = 6 is the fewest runners whose worst case fits the 25-30 min wall target".
   - Line 873: the ADR's copy of the sizing comment ("The heaviest stream records 20.6 serial worst-case minutes ... a runner leg takes 28.8 min"), stale after the 8-runner re-record.
   - The line 880 table row "Hybrid, 6 × 4 + 1 | 7 | ...".
   - Line 900: "A first measured c above about 1.56 calls for a 7th runner leg".

**AC2: a stopped stream reports what it had seen.** Changes:
- `scripts/ui_lane_hybrid_runner.py` is now also a pytest plugin, loaded into every stream and re-run with `REPORT_FLAGS` (`-p scripts.ui_lane_hybrid_runner`). It imports from the repository root, as the tests already import `scripts.*`.
- Its `pytest_runtest_logreport` prints each failure as it happens: the short summary's `FAILED|ERROR <node> - <message>` line, which `failed_tests` reads, and then the traceback. It looks the terminal reporter up at report time, because that reporter registers after a `-p` plugin's `pytest_configure` runs. The first version, which looked it up in `pytest_configure`, printed nothing, and the tests caught it.
- `run_tagged` prints `stream N passed its deadline; stopping it.` before the stop. It judges a stopped stream only on the lines printed before that, annotates `::error::stream N reported these failures before its deadline: ...`, and the serial re-runs read those lines. A SIGINT can fail the test it interrupts (AC3), so lines after the stop are not results.
- The runner's own lines now go through the pump lock. Before, an `::error::` line could interleave with a stream's line.
- Review fix: before taking a stopped stream's lines, the runner lets the pumps read for `SETTLE_SECONDS` (0.5 s, taken out of their join time, and clamped so the stop keeps its two graces before the deadline). A `FAILED` line the stream printed just before the cutoff, still in the pipe because the pump was behind, therefore counts. The reviewer dropped one by delaying the pump 30 ms a line.
- Review round 2: after the settle, the runner polls each late stream again. One that exited during the settle keeps its own exit code and full output, and is neither stopped nor reported as timed out.
- Review fix: the plugin writes with `TerminalReporter.write`, not `write_line`, so the reporter keeps its current file. The file's later results continue below the report, with no repeated header, and its `[NN%]` survives.
- Known cost, not changed: in a red stream that finishes, each traceback prints twice, once as it happens and once in pytest's FAILURES section. The second copy also carries the captured output, which the immediate copy omits, and printing the immediate copy is what a stopped stream needs.

Tests:
- `test_a_stream_killed_at_its_deadline_still_reports_its_failure` (SIGINT and SIGTERM ignored, the stream killed, no summary and no junit, yet its failure and message are reported);
- `test_a_failure_the_stop_itself_causes_is_not_a_stream_result`;
- `test_a_failure_still_in_the_pipe_at_the_stop_counts` (deterministic: the pump reads the `FAILED` line only 0.1 s after the cutoff);
- `test_a_reported_failure_keeps_its_files_progress_line` (sets `PY_COLORS=0`: the release workflow's `FORCE_COLOR: 1` coloured its progress characters and turned it red, review round 2);
- `test_a_stream_that_exits_while_settling_keeps_its_own_exit_code` (deterministic: the deadline wait times out at once, and the stream exits 0.5 s into a 3-s settle);
- `test_a_serial_rerun_loads_the_report_plugin_too`;
- `test_the_report_plugin_loads_from_the_repository_root`.

The existing stopped-stream and isolation tests were adapted; the two stopped-stream tests now sleep before their hung test starts.

Controls (each mutated, red, then restored and sha-checked; all re-run after the review fixes):
- plugin silenced: 3 tests red;
- truncation removed: the stop-itself test red;
- flags dropped from the streams: the isolation test red;
- flags dropped from the re-runs: the re-run test red;
- wrong module name: the repository-root test red;
- `SETTLE_SECONDS = 0`: the still-in-the-pipe test red;
- back to `write_line`: the progress-line test red (file header printed twice);
- the re-poll's exit code dropped (the child still reaped): the exits-while-settling test red (`[124] == [0]`);
- `PY_COLORS="0"` removed, under `FORCE_COLOR=1`: the progress-line test red.

Seen while controlling the re-poll: with the poll removed outright, the exited child stays an unreaped zombie. macOS then refuses `killpg` on its group with `PermissionError` (EPERM), where Linux, which runs the lane, accepts the signal. `_signal_group` catches only `ProcessLookupError`. It is left as is: the lane runs on Linux, and the re-poll reaps any stream that exits during the settle.

The other child-pytest tests read only the plugin's lines, which it writes without markup, so they pass under an inherited `FORCE_COLOR=1`. I ran the whole file that way to check.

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

The same exposure applies to other mounted Console tests that use the `:memory:` default of `attach_chachanotes_db`: 120 of the 126 calls in Tests/UI (AST count at this head; the 2 calls in Tests/Library are file-backed). TASK-46523 tracks it.

Files changed: `scripts/ui_lane_hybrid_runner.py`, `Tests/CI/test_ui_lane_hybrid.py`, `Tests/UI/test_console_prompt_queue.py`, `backlog/docs/lessons-testing-evidence.md` (two entries).

Checks after review round 2 (on 770e39aea2 plus the round-2 commit, macOS, all through run.sh):
- `ruff check --select F` on the changed files: clean.
- `Tests/lint/ruff_gate.py`: exit 0.
- preflight: all derived-artifact checks passed.
- `Tests/CI` at `-n 4`: 2466 passed, 2 skipped, both plain and with `FORCE_COLOR=1` (as `.github/workflows/test.yml` runs it).
- `Tests/CI/test_ui_lane_hybrid.py`: 58 passed, plain and with `FORCE_COLOR=1`. Before the `PY_COLORS` fix, the `FORCE_COLOR=1` run had 1 failed and 56 passed.
- `Tests/UI/test_console_prompt_queue.py`: 83 passed.
- None of these logs has a refusal line ("Operation not permitted", "can't open input file", "Unable to read current working directory").

Earlier rounds: after review round 1, `Tests/CI` 2465/2 skipped, hybrid 57, prompt-queue 83; before review, `Tests/CI` 2463/2 skipped, hybrid 55, prompt-queue 83.
<!-- SECTION:NOTES:END -->
