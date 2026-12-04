---
id: TASK-41029
title: "Large xdist runs stall with idle workers after test_local_tool_provider.py and in test_console_archive_recovery_flow.py"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-12-04 05:36'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- ci
priority: high
references:
- Tests/Agents/test_local_tool_provider.py
- Tests/UI/test_console_archive_recovery_flow.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Phases 3 and 4 of the 2026-10-25 architecture review, covering runs stalled for hours instead of finishing or timing out. Each stall happened on plain dev as well:
- **Agents covering set (`-n 4`).** TASK-36950.3's covering run (Tests/Agents plus 85 files outside it that use AgentService) stopped at 88%, with two xdist workers idle in lock waits after `Tests/Agents/test_local_tool_provider.py`; the same set at its base, dev 26b2e677dd, hung at 93% (2026-11-13).
- **The 85 outside files.** A later run of just those files hung at 93% in `Tests/Chat/test_console_ssh_custody.py::test_unknown_peer_proof_keeps_*`, and its base side (26b2e677dd) sat at 87% for 8 h before SIGINT. An orphaned `control-peer.py serve` child was alive each time; TASK-40716's parked workers are a candidate cause.
- **680-file Phase 3 run.** It stalled at 86% (2026-11-12) with two workers inside `Tests/UI/test_console_archive_recovery_flow.py`, in `test_admitted_restore_delivers_app_completion_when_source_cannot_receive` and `test_receipt_refresh_refusal_keeps_native_source_safe`. The main thread was waiting on a lock, and a `private_sqlite_helper` child sat idle. The run on dev 4a9c4c1132 stalled the same way for 2 h. Run on its own, the file finishes in 2.5 min.

pytest-timeout (300 s, thread method) fired in none of these. A stalled run loses every later result, and on CI it burns the job until the job's time limit.

These stalls were not re-run end to end on ecad404bd4, because each reproduction takes hours at the current load. TASK-41028 covers a separate hang that reproduces in minutes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The task notes name a run set that reproduces each stall in the description, and that set runs to completion at `-n 4` on dev, three runs in a row
- [x] #2 A test that blocks is reported as a pytest-timeout failure that names the test, not left as an idle worker
- [ ] #3 The task notes name the cause of each stall in the description
<!-- AC:END -->

## Implementation Plan

1. Narrow each stall to a small run set at `-n 4` (the named file with its xdist neighbours, `--dist loadfile` where the original used it), every run under a hard wall-clock bound with stacks captured (faulthandler/`sample`) before the run is stopped.
2. Name what holds each stalled worker, and why pytest-timeout (signal method since TASK-22062; the task text's "thread method" is stale) did not end it.
3. Criterion #2 in the test infrastructure (`Tests/private_profile.py`, beside TASK-41135's re-arm): make the SIGALRM failure repeat for the whole test protocol, and add a last-resort backstop that names the test, dumps every thread and ends the process when a test outlives its timeouts. Red first with a pytest child whose test blocks in the shapes the one-shot alarm cannot end.
4. Fix a cause in scope red-first only if small; otherwise record it with evidence as a proposed follow-up.
5. Run each narrowed set three times in a row at `-n 4` after the fix; record results.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Checked on dev a0005ed972 (2026-12-03/04), with the stall-era dev 26b2e677dd in a detached worktree for the base runs. Every run had a hard wall-clock bound set before it started, ran under `ulimit -u 3000` at `-n 4`, and had its stacks taken before any kill. Stacks came from a throwaway `-p` plugin: a `SIGINFO` handler writing `sys._current_frames()` and every asyncio task's `cr_await` chain, plus per-test start/end lines.

**Stale in the task text.** pytest-timeout has used the signal method, not thread, since TASK-22062 (2026-08-25). All three stalls in the description (2026-11-12 to 11-14) predate TASK-41135's re-arm (2026-11-17).

**Why no timeout ended them (criterion #3, the part every stall shares).**
- **Before 2026-11-17.** pytest-timeout 2.4 cancels its timer in `pytest_exception_interact`, which pytest calls on every failed setup or call. So a teardown that blocked after a failure had no timer at all. Each run had failing nodes:
  - the Agents covering set: 628 failed, 64 errors;
  - the ssh custody file alone at 26b2e677dd: 10 failed, including all six unknown-peer params;
  - the archive-recovery file alone at 26b2e677dd: 3 failed.
- **Still true after TASK-41135, and the gap that held the 2026-11-30 run for 13 h.** The signal method raises its failure once. If it lands in an asyncio task that is not the test's, that task dies and the test waits on. If the test blocks again on its way out (a thread pool's exit join), nothing interrupts it. Measured with `--timeout=5`: 50.01 s and 45.01 s. Under `--timeout=2`, the first shape even PASSED, after 91 s, so no failure ever re-armed the timer. A teardown after such a call has no timer left.
- **"Idle workers in lock waits" are mostly workers with nothing left to run.** An idle xdist worker waits in execnet's `integrate_as_primary_thread` or xdist's `torun.get()`, and both are a `Condition.wait`. In the 2026-11-30 samples, three of the four workers had that shallow stack. The fourth was stuck in a test: `builtin_next` → `gen_iternext` → `kevent`, a sync fixture's teardown running an event loop.

**What held each stall: proven by a stack or inferred.**
- **2026-11-30 stall (not in the description; used as the live case): proven by stacks.**
- **The 85 outside files: proven by stacks** at their base.
- **The Agents covering set: inferred.** Its parts complete alone at base, and its set contains the outside files' two held nodes. No stack of the original stall exists.
- **The 680-file set: inferred from code.** Two `to_thread(wait_closed)` sites or one of seven Console drains are candidates. It was not reproduced.
- **Shared by all three described stalls: supported by dates and code.** There was no timer after a failure before TASK-41135. Each of their runs had failing nodes.

Criterion #3 stays open until the Agents and 680-file holders are shown in a stack.

- **2026-11-30 (`-n 4 --dist loadfile`, 13 h at 96%): reproduced on dev.** Run set: `Tests/Chat/test_hooks_v2_teardown.py` at `-n 4 --dist loadfile`, alone or with the other three files of the 11-30 chunk.
  - In `test_mounted_stop_button_cancels_pending_stop_proposal[*]`, the test fails, and then its `finally` (`disposed_mounted_hook_rig`) cannot dispose. `ConsoleRuntime._drain_ordinary_turns` (`Chat/console_runtime.py:6048`) waits for a turn's retirement and catches `CancelledError`. The `console-v2-hook-cleanup` task waits in `HookEngine._drain` → `self._native_commands.join_closed()` (`Agents/hooks_v2/engine.py:1323`). That is the only wait in `_drain` without a `cleanup_end` deadline.
  - The call then blocks until its alarm.
  - The teardown blocks in `_close_mounted_app_owners`'s finalizer, which waits on the same shutdown task.
  - It then blocks in pytest-asyncio's `_scoped_runner` → `Runner.close` → `_cancel_all_tasks`, because those tasks survive cancellation. That is the 11-30 stuck worker's frame shape.
  - In `q03-r1` (the 4-file chunk), `[size0-False]` was still in that teardown when the 1,200 s bound stopped the run.
  - The same params fail on dev for other reasons: `:347` hook never entered, `:379` Stop still displayed after the tab switch.
  - The other nodes in the file that fail on dev are `test_interrupt_once_after_seal_and_revocation[False-True-*]` (`_ConsoleTurnRefusedError`) and `test_real_mounted_console_stop_entry_emits_interrupt` (`RecoveryRequired: console_capture_source_not_ready`).
- **The 85 outside files (2026-11-13/14): reproduced at their base.**
  - Run set: the 88 test files outside `Tests/Agents` that name `agent_service`, `_run_one` or `AgentService` at 26b2e677dd, less the two that fail collection, at `-n 4`.
  - At 26b2e677dd two workers stopped for 18 min or more. Both were in teardown after a failed call, so no timer was armed (TASK-41135's gap):
    - **`Tests/Chat/test_console_ordinary_tree.py::test_original_stop_hook_holds_same_ordinary_tree[True-False]`.** `console-v2-hook-cleanup` → `HookEngine.close` → `_drain` → `asyncio.to_thread(self._native_commands.wait_closed)` (`engine.py:1263` at that base). Its executor thread `asyncio_1` was in `legacy_hook_ownership.py:40 wait_closed`, with no timeout.
    - **`Tests/Chat/test_native_v2_mcp_events.py::test_accepted_context_uses_positive_original_drain_without_reviving_dispatch[negative_drain]`.** It sat in an async-generator fixture's finalizer, with 46 `chatbook-storage-admission` threads alive.
  - These are TASK-41028's two nodes.
  - At 94% the other two workers had finished and were waiting in execnet's `integrate_as_primary_thread`, which is the described shape: two idle, two held. I stopped the run 28 min into the hold, after the dumps.
  - A `control-peer.py serve` orphan of an unknown-peer child was alive, as reported (TASK-41030, since fixed); I killed it by its recorded PID. The unknown-peer nodes the task names were the last lines another worker printed. At that base each of them ends at its 40.0 s child bound, because the child cannot exit (TASK-40716).
- **The Agents covering set (88% after `test_local_tool_provider.py`).** That set is `Tests/Agents` plus the same outside files. `Tests/Agents` alone at 26b2e677dd completes (194 failed, 5302 passed, 51 errors, 800 s). The 23 files around `test_local_tool_provider.py` also complete (30 failed, 929 passed, 55 s). So its stall is the outside-files stall above, reached in a 3 h run: two workers held, two waiting for work. This is inferred: the whole set takes more than the 90-minute bound.
- **The 680-file Phase 3 set: not reproduced; cause inferred from code.** The archive-recovery file alone at 26b2e677dd completes (3 failed, 40 passed, 288 s), and 680 files are beyond the bound. Inferred from the code at that base, not shown in a stack:
  - an untimed teardown after a failure;
  - holding on the same `asyncio.to_thread(... wait_closed)` waits (`engine.py:1263`, and Console legacy-hook cleanup at `console_runtime.py:5277`), or on one of the seven Console drains that loop on `except asyncio.CancelledError`.

  The reported main-thread lock wait and idle `private_sqlite_helper` child fit that, but it is not proven.

**Criterion #2, in the test infrastructure.**
- **What changed.** `Tests/private_profile.py` gets a `pytest_timeout_set_timer` wrapper.
  - It makes the SIGALRM failure repeat every `timeout` seconds until pytest-timeout cancels it.
  - It also starts a daemon backstop timer. At 2.5 timeouts counted from the test's first arming (a failure's re-arm keeps that deadline), if the test has not ended, the backstop names the test, writes every thread's stack to the real stderr (`_stacks_text`, main thread first) and ends the process.
  - Under xdist the controller then reports the item as `worker 'gwN' crashed while running '<nodeid>'` and starts a new worker.
  - The thread method (Windows) is left alone, and a debugger session is respected (`is_debugging`).
- **Pin.** `Tests/CI/test_pytest_timeout_rearm.py::test_a_blocked_test_fails_by_name_whatever_its_first_timeout_hit` runs a pytest child with three shapes: the alarm lands in another task, the alarm is followed by an exit join, and a test swallows every alarm.
  - Red without the hook: the child ran into its 150 s bound, twice. (The first red also showed that the shapes shared one gate, which was fixed.)
  - Negative control: with the backstop but no repeat, the child dies at the first shape and no FAILED is printed.
  - Green: 2 passed, child 13.7 s.
- **Real stall, with the hook loaded by `-p Tests.private_profile`.** The run used `--timeout=90` and `-n 4 --dist loadfile`. The backstop printed `+++ Timeout backstop: ...[size0-False] still running 225s after its 90s timeout was armed`, its main-thread stack was `_scoped_runner` → `_cancel_all_tasks`, and xdist reported the crash and replaced the worker.
  - Under `loadfile`/`loadscope`, xdist puts the crashed item back in the queue with its file, so it crashed again on the replacement. A test that always hangs costs one cycle per allowed restart; the release qualification passes `--max-worker-restart=3`.
- **Registered in `Tests/conftest.py`** beside TASK-41135's import (coordinator ruling, 2026-12-04). That is a separate hunk from every open PR's conftest change; `gh pr diff`/`files`, read-only, puts the nearest at line 415, #3739.
  - New pin `test_the_root_conftest_registers_the_repeat_and_backstop`: red with the old import (only `pytest_timeout`'s implementation registered); green with the new one. The file passes plain: 3 passed.
- **Through conftest alone** (no `-p`, the default 300 s timeout), `Tests/Chat/test_hooks_v2_teardown.py` at `-n 4` ended by itself in 1,075 s. It printed 8 failed, 7 passed, but each backstopped node is counted twice (its call failure and xdist's crash report): 6 distinct red nodes of 13. The 9-failed figures under criterion #1 double-count the same way.
  - The backstop named `[size0-True]` and `[size1-True]` ("still running 750s after its 300s timeout was armed"). That run predates fix round 1, when the backstop still restarted at the re-arm: 1,050 s into the test, 3.5 T. Each main thread was in `_scoped_runner` → `_cancel_all_tasks`.
  - xdist replaced both workers. No worker was left idle.

**Criterion #1.** Met for the stalls below, each with three completed runs on this branch at `-n 4`. It stays open for the 680-file stall.
- **2026-11-30 stall:** `Tests/Chat/test_hooks_v2_teardown.py`. It reproduced on dev without the hook (`q03-r1`, `D-dev-r1`). With the hook:
  - 344 s (9 failed, 6 passed, 2 backstops; `-p`, `--timeout=90`);
  - 339 s (9 failed, 7 passed, 3 backstops; same);
  - 69 s (6 failed, 7 passed; same);
  - and through conftest alone, at the default timeout, 1,075 s (above).
- **Outside-files stall** (and, by inference only, the Agents covering stall, whose set contains these files): the 88 outside-Agents files. It reproduced at 26b2e677dd (above). On this branch:
  - 1,993 s (106 failed, 3698 passed, 2 skipped, 1 error; hook by `-p`);
  - 2,153 s (107 failed, 3697 passed, 2 skipped, 1 error; through conftest);
  - 2,637 s (110 failed, 3694 passed, 2 skipped, 1 error; through conftest, under load 20-39).

  No backstop was needed: TASK-41028 fixed both held nodes on dev.
- **680-file Phase 3 stall: not reproduced.** The archive-recovery file alone completes at 26b2e677dd (3 failed, 40 passed, 288 s). The 680-file set itself is beyond the 90-minute bound and its list was not recorded. The criterion stays open for it.

**Regression check** (hook loaded by conftest, against the dispatch base a0005ed972):
- `Tests/CI` at `-n 4`: 1 failed, 2320 passed, 2 skipped, 153 s. The base gives 1 failed, 2318 passed, 2 skipped; its one failure is the same load-sensitive `test_ui_lane_hybrid.py::test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids`, which passes alone.
- `Tests/Agents` plus the private-profile files `Tests/test_keyring_isolation.py` and `Tests/UI/test_audiobook_import_source_integrity.py`: 180 failed, 5735 passed, 4 skipped, 42 errors in 976 s. The base gives 177 failed, 5738 passed, 4 skipped, 40 errors in 767 s. Compared by JUnit ids: 184 red at head, 181 at base; 4 red only at head, 1 only at base. Rerun serially, at both sides:
  - Red on both: the two `test_workflow_launch_freshness.py` nodes.
  - `test_real_paused_capped_child_releases_logically_before_physical_worker[explicit_cancel]` passed.
  - `test_real_human_wait_pauses_only_capped_child_then_wall_boundary_stops_it` failed once at head, while the outside-files run loaded the machine. The child asserted a capacity count, `assert 2 == 1`, with no timeout involved. Alone it then passed 3/3 at head and 3/3 at base.

  None of the four reached a timeout, so the hook did not act on them.

**Fix round 1 (review fu-FT-rev1, 7 Minor).**
- **M2: the backstop counts from the first arming.** `pytest_exception_interact` marks its re-arm, and the wrapper keeps that item's first-arming time. A call that times out at T and then hangs in teardown is ended at 2.5 T, not 3.5 T. The trade (review round 2, N1): the backstop runs 2.5 T from the first arming whatever the failure. A re-arm restarts the alarm's phase, so after an ordinary (non-timeout) failure in the second half of T the teardown may get only one SIGALRM try before the backstop ends the process by name.
  - Pin `test_the_backstop_counts_from_the_first_arming`: red at 10.55 s (3 + 7.5); green inside 6.0-9.5 s.
- **M3: private-profile parents keep their child's lead.**
  - `_extend_own_alarm` keeps the repeat interval.
  - A `@private_profile_test` gets a backstop of at least T + `_CHILD_LEAD_SECONDS` + `_PARENT_RESERVE_SECONDS`.
  - The `_DUMP_LIMIT` comment now says a child writes one dump per alarm.
  - Pin `test_a_private_profile_parent_keeps_its_child_lead` (2 s limit, an 8 s stand-in child): red, "Timeout backstop: ... still running 5s" ended the parent while its child was in budget. Green: `1 passed`.
- **M4: what the backstop's `os._exit` skips**, now in `_end_the_hung_test`'s docstring:
  - the main thread's `finally` blocks, including a private-profile parent's child kill;
  - session-fixture finalizers;
  - `pytest_sessionfinish`: it removes the owned `tldw_test_config_*` root and runs the real-profile session check;
  - `atexit` handlers: `real_profile_guard`'s sandbox removal and late-refusal report;
  - JUnit, JSON and coverage output.

  Under xdist the controller keeps the report and sandbox, and only the dead worker's coverage and fixtures are lost. A run without xdist loses its whole report, leaves its `tldw_test_config_*` root, and orphans children as a SIGKILL would.
- **M5: the pin is portable and has more margin.**
  - It is skipped where there is no SIGALRM or `killpg`.
  - It runs at `--timeout=3`, so the second alarm comes 1.5 s before the backstop.
  - It asserts that the main thread's stack precedes the backstop thread's.
- **M6: one owner for the repeat.** The trailing `signal.setitimer` in `pytest_exception_interact` is removed; `pytest_timeout_set_timer` owns the repeat, and the docstring says so.
- **M7:** criterion #3 is unticked, with each holder marked proven or inferred (above).
- **M1:** the two follow-ups are filed: TASK-43610 and TASK-43611.
- **Verified after round 1:**
  - The pin file and `test_private_profile_child_deadline.py`: 26 passed, 2 skipped.
  - `Tests/Chat/test_hooks_v2_teardown.py` at `-n 4`, through conftest, default timeout: ended by itself in 810 s, where it took 1,075 s before M2.
    - The backstop named `[size1-False]` and `[size1-True]` ("750s after its 300s timeout was first armed").
    - 9 failed and 6 passed are printed, which is 7 distinct red nodes; the two backstopped ones are counted twice.
  - `Tests/CI` at `-n 4`: 1 failed, 2322 passed, 2 skipped. The one failure is the base's own load-sensitive `test_ui_lane_hybrid` node.
  - Preflight, `ruff_gate` and `ruff --select F` pass.

**Proposed follow-ups** (filed).
- **TASK-43611:** `HookEngine._drain`'s `self._native_commands.join_closed()` (`Agents/hooks_v2/engine.py:1323`) has no deadline, unlike every other wait in `_drain`. With `ConsoleRuntime._drain_ordinary_turns` catching `CancelledError`, a Console disposal that meets an open hooks_v2 native-command custody never returns. `test_mounted_stop_button_cancels_pending_stop_proposal` is red on dev and hits exactly this; the backstop now ends it by name instead of a 13 h stall. The fix is product custody (ADR-285/148), not a small one: give the wait a deadline or a retained-custody exit, or have the test release the custody it opens.
- **TASK-43610:** under `--dist loadfile` or `loadscope`, xdist re-queues a crashed test with its file, so the backstop's crash re-runs a test that always hangs once per allowed worker restart (16 by default at `-n 4`; the release qualification passes 3). A controller-side `pytest_handlecrashitem` could mark it done.

**Files.** `Tests/private_profile.py`, `Tests/conftest.py`, `Tests/CI/test_pytest_timeout_rearm.py`, `backlog/docs/lessons-testing-evidence.md` (lesson added).
<!-- SECTION:NOTES:END -->
