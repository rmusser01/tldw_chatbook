---
id: TASK-46512
title: Plugin service close during startup strands waiters and half-closes
status: Done
assignee: []
created_date: '2026-12-13 02:25'
labels:
  - plugins
  - lifecycle
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A review of TASK-45977 found three problems in `PluginService` shutdown that are the same on dev. A probe showed the first; the second and third come from reading the code and have not been reproduced:
- A waiter that is not cancelled hangs forever if `aclose` runs while the worker is starting. Close stops the worker loop in the same batch as the waiter's `run_coroutine_threadsafe` callback, so `_invoke` never runs. The probe logged "Task was destroyed but it is pending!", "coroutine '_invoke' was never awaited" and "RuntimeError: Event loop is closed". `_ordinary_calls` is only checked inside `finalize`, and `finalize` is skipped while the start is in progress.
- An `aclose` cancelled while it awaits `finalize` leaves `_closing=True` and `_closed=False`, and the worker loop keeps running until someone retries `aclose`.
- `finalize` (`usage.shutdown()`) is skipped for a start that lands after close has begun.

The reviewer's probes are in `/private/tmp/claude-501/s/100002625798/scratchpad/rv4169/` (`live_waiter*.log`, `probe.py`); that location is temporary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A call waiting on the worker start when close begins either runs or is refused with a typed error; it never hangs
- [x] #2 A close cancelled during finalization leaves the service fully closed when finalization succeeds. When finalization refuses, the service stays retryable: closing, with its worker running so terminal evidence can drain, as an uncancelled refused close leaves it, and the refusal is logged. (Reworded 2026-12-13, review round 1: the first wording forbade a running worker behind a closing service, which is the retryable state it also allowed.)
- [x] #3 A start that lands after close began is finalized or refused, never left running without its usage shutdown
- [x] #4 Each of the three has a test that fails on the code before its fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each problem with a bounded test in `Tests/Plugins/test_service_startup_cancellation.py` (held start or held `RootUsage.shutdown`, `entered`/`release` events, `asyncio.wait_for` and timed joins, a stranded worker stopped in `finally`), run against the unchanged `service.py`.
2. Problems 1 and 3: decide "started or not" and set `_closed` in the same locked section of `aclose`, and make `_worker` publish its loop under the same lock only while the service is not closed. A start still in progress when close begins is then refused with `plugin_service_closed`, so its waiters get that typed error and it never runs without its usage shutdown.
3. Problem 2: submit `finalize` directly and await it shielded. A done callback marks the service closed and stops the loop once `finalize` succeeds, whether or not the close that started it is still waiting. A refused `finalize` leaves the service closing, as an uncancelled refused close does, so a retry can finish it. A retry awaits a pending `finalize` instead of queueing a second one behind its stop.
4. Keep every TASK-45977 test green; run a control (one change reverted) for each new test; run `Tests/Plugins` at -n 4, ruff, the ruff gate and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**All three reproduced** on the unchanged code (dev 82fb2072c4), macOS, with new bounded tests in `Tests/Plugins/test_service_startup_cancellation.py`: 5 failed, 9 passed.
- #1 `test_a_live_startup_waiter_never_hangs_when_close_begins[close]` and `[cancelled-close]`: the waiter timed out at its 10 s bound, stuck in `_call`'s wait for `_invoke`; loop close logged "coroutine 'PluginService._invoke' was never awaited".
- #2 `test_a_close_cancelled_during_finalize_still_ends_the_worker` holds `RootUsage.shutdown`, cancels the close and releases: the worker was still alive 10 s later, with the service closing but not closed.
- #3 `test_a_start_that_lands_after_close_began_never_runs_unfinalized[close]` and `[cancelled-close]`: the late start published its loop, and `RootUsage.shutdown` was never called.

**Causes.** (1, 3) Close skipped finalize while the start was in progress, let the start publish later, then stopped its loop from the main thread. A waiter's `run_coroutine_threadsafe` that landed in the stop batch created a task whose first step never ran. (2) Finalize ran through `_call`, so cancelling the close cancelled that wait, and the rest of the close (mark closed, stop the loop) never ran.

**Fix (`tldw_chatbook/Plugins/service.py`, 2762 to 2772 lines; it has no size-ratchet row):**
- `aclose` decides "started" (readiness done and not failed) in the same locked section that marks the service closed when it is not. `_worker` publishes its loop under that lock, and only while the service is not closed. Otherwise it raises `PluginUnavailable("plugin_service_closed")` and cleans up like any failed start. A start that lands after close began therefore never runs, and its waiters (`_call` and agent-thread `_call_from_agent`) get that typed refusal from the readiness future.
- For a started worker, `aclose` submits `finalize` itself and awaits it shielded. A done callback on the finalize future (`finish`) marks the service closed and stops the loop once finalize succeeds, whether or not the close is still waiting. A refused finalize leaves the service closing, as before; a close that is still waiting raises the refusal.
- A retry while a finalize is still pending (`_finalizing`) awaits that finalize. In this round a second finalize would have queued behind the first one's stop and never returned; after review round 1 it would be refused instead (see below).
- `_stop_started_loop` is gone, because no start lands after close began. `_retrieve_outcome` is now `_failed` (it returns a bool), and the wrap, shield and read steps are one helper, `_shielded`, used by `_call` and both waits in `aclose`.

**AC #2, "retryable".** A close cancelled during finalize ends fully closed when finalize succeeds. When finalize refuses, the service is left as an uncancelled refused close leaves it: closing, with the worker still running so terminal evidence can drain, and `aclose` can be retried (pinned by `test_a_retried_close_during_a_cancelled_finalize_completes`). That is the existing refused-close contract; stopping the worker there would make the close impossible to retry.

**Tests.** 5 new tests (7 nodes), all `@managed_runtime`: each needs a start that succeeds, and the real runtime owner allows that only on 64-bit macOS. Each joins the worker with a bound and stops a stranded one in a `finally` that runs even when the close's own `wait_for` raises (`_end_worker`). The closed-coroutine test now uses the same helper. `test_a_retried_close_during_a_cancelled_finalize_completes` also passes on the old code; it pins the retry join.

**Controls (the fixed file with one change reverted):**
- `_worker` publishes without the closed check: 6 fail. These are both #1 nodes, both #3 nodes, and TASK-45977's cancelled-close and closed-coroutine tests (the late start runs and nothing stops it).
- `finish` called only by a close that is still waiting: only #2 fails.
- Every close submits its own finalize: only the retry test fails, with `TimeoutError`.
- With the fix: 14 passed, then 14 of 14 in each of 5 more runs. With `-W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning` it also passed 14, with no "never retrieved", "never awaited", "Task was destroyed" or "Event loop is closed" lines.

**TASK-45977 guarantees kept:** a waiter's cancellation never reaches the shared start; both wrappers are read; `GeneratorExit` and the close's own cancellation re-raise; a readiness future cancelled by someone else is joined; a late start never runs, which is stronger than being stopped. All 8 of its tests pass.

**Runs (macOS, scratch-profile runner):**
- `Tests/Plugins` at -n 4: 1310 passed, 4 skipped, 3 failed. The 3 failures (`test_declared_variables::test_bridge_validates_captured_requirements_without_availability_rows` and `test_native_components::test_actual_console_dependency_failure_blocks_owned_skill_only`, both `OriginalSourceChanged`; `test_surviving_process_recovery::test_actual_native_fields_stable_in_separate_processes`, a subprocess `CalledProcessError`) fail the same way with dev's `service.py`, serially and at -n 3.
- `ruff --select F` and `ruff format --check` on both files: clean. `Tests/lint/ruff_gate.py`: exit 0. `scripts/preflight.sh`: all checks passed.

**Limits.**
- On other platforms the new tests skip, and the per-PR macOS plugin job does not run this file (TASK-45977 N1).
- Superseded by review round 1 below. The bullet first here called the queue-after-stop gap "unchanged from before" and limited it to agent threads. It was worse than that: this round's `finish` stopped the loop right after finalize, which cut off calls accepted during finalize, from `_call` too. Review round 1 fixed it (TASK-46528).

**Review round 1 (2026-12-13, at 09fda3f55b).** The review found two regressions, both caused by `finish` stopping the loop on the worker right after finalize's result. The old close had stopped it from the main thread after a round trip.
- **Important 1:** a terminal call queued while finalize ran hung forever. Its step ran in the stop batch and was refused, but its done callback, in the next batch, never ran.
- **Important 2:** a waiter whose start landed just before close resumed after `finish` had stopped the loop and `_worker` had closed it. It got `RuntimeError('Event loop is closed')`, or hung on a stopped loop that was not yet closed.
- Reproduced on 09fda3f55b with new bounded tests: 3 failed, 14 passed.
  - `test_a_terminal_call_queued_during_finalize_still_resolves[event-loop]` hit `TimeoutError`.
  - The `[agent-thread]` node's call never returned. It runs on a daemon thread, so it cannot hold the run.
  - `test_a_waiter_whose_start_landed_before_close_is_refused` got `RuntimeError: Event loop is closed`, plus "coroutine '_invoke' was never awaited".

**Fixes:**
- `_worker` drains after `run_forever()` returns: `loop.run_until_complete(_settle_queued())` waits, up to 5 s, for every task still on the loop. Handles left in the ready queue (a done callback from the stop batch) run before that first step. Each queued `_invoke` is then refused by `_require_open` and still resolves its caller. This matches `_invoke`'s rule that nothing queued before shutdown runs after the final clean checkpoint.
- `_submit` holds `self._lock` while it checks admission and queues every call (`_call`, `_call_from_agent` and close's finalize). `finish` marks the service closed under the same lock before it queues the stop, so the drained set is final. A later call is refused with `PluginUnavailable` and never reaches a stopped or closed loop.
- `_finalizing` is read and set under the lock.
- A close cancelled, or whose coroutine is closed, while finalize runs now registers `_log_unseen_refusal`. A later refusal is logged as a warning, giving only a `PluginUnavailable` code or else the exception's type name, because other errors may name profile paths.
  - The new diagnostic was reviewed with `check_persistent_diagnostic_inventory.py --statements` and recorded with `--write`: one row, `tldw_chatbook/Plugins/service.py`, count 1.
- Test nits:
  - Every await of a cancelled close is bounded (`wait_for(closing, 10)` inside `pytest.raises`).
  - The #1 test now requires `plugin_service_closed`.
  - Two TASK-45977 tests are renamed, because the late start is now refused rather than stopped: `test_a_cancelled_close_leaves_the_start_alone_and_stops_it_later` is now `..._and_its_worker_ends`, and `test_a_close_whose_coroutine_is_closed_still_stops_a_late_start` is now `..._still_ends_a_late_start`.
- New test `test_a_refused_finalize_after_a_cancelled_close_is_logged_and_retryable` pins the reworded AC #2: the refusal is logged, the service stays closing with its worker alive, and a retried `aclose` closes it.

**Controls (round-1 fixed file, one change reverted at a time):**
- No drain: both terminal nodes fail. The event-loop node times out, and the agent-thread call never returns.
- No admission check in `_submit`: only the waiter test fails, with `RuntimeError('Event loop is closed')`.
- No refusal log: only the logging test fails.
- No retry join: only the retry test fails. The retry's second finalize is refused with `plugin_service_closed`.
- `finish` run only by a close still waiting: 4 fail.
  - The #2 test fails.
  - Both terminal nodes run their call ("ran") instead of refusing it, because closed is set later.
  - The waiter test times out: nothing stops the worker before close resumes.
- No closed check at publish: the same 6 as round 0.

**Runs after review round 1 (macOS, scratch-profile runner; no log has an "Operation not permitted" line):**
- The file passed 18 of 18 in each of 6 runs, with `-W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning`. No run logged "never retrieved", "never awaited", "Task was destroyed" or "Event loop is closed".
- `Tests/Plugins` at -n 4: 1314 passed, 4 skipped, 3 failed. The 3 are the same dev reds as above, with the same errors.
- `ruff check`, `ruff --select F` and `ruff format --check` on both files: clean. `Tests/lint/ruff_gate.py`: exit 0. `scripts/preflight.sh`: all checks passed, with the reviewed diagnostic-inventory row.
- `service.py` is now 2813 lines; it still has no size-ratchet row.

**Review round 2 (2026-12-13, at ac8225a55f).** Both round-1 Importants were confirmed fixed. One new Important came from round 1's refusal behaviour.

**Behaviour change from base.** A terminal call queued while finalize runs is now refused with `plugin_service_closed` (round 1: `finish` marks the service closed, and the drain refuses each queued `_invoke`). On base such a call usually ran after `usage.shutdown()` had saved the clean checkpoint, or hung if it landed behind the stop. The refusal follows `_invoke`'s rule that nothing queued before shutdown runs after the final clean checkpoint.

**Important: a refused `complete_run` settle left the run "maybe live" on disk.**
- `complete_run` popped its `_live_runs` record before it queued its terminal settle. Close therefore passed `plugin_owned_work_not_drained` and finalized ahead of the settle, then refused it.
- The rootless run does not block `usage.shutdown()`, so its process row stayed `published` in `registry.sqlite3`. Backups then report `plugin_writers_active` until a later plugin unlock settles the row. If a checkpoint save fails with no data roots, the next session's `_reserve_launch` refuses the installation.
- Fix: `complete_run` still adds `_terminal_runs` and sets `completed` first, but keeps the record until the settle returns, then pops it in a `finally`. A close meanwhile refuses `plugin_owned_work_not_drained` (retryable, as for any live run), or comes after the settle is recorded.
- Hook (`hooks.py`) and MCP (`connection_ownership.py`) settles already pop their records inside the worker settle, so a close waits for an in-flight settle the same way. That holds only for settles, not for the reservation race (round 3 below). `settle_data_user` has no production caller.
- **Trade-off:** an app shutdown that races a finishing run now sees a retryable `plugin_owned_work_not_drained`. Dev already produces that for a run that is still live.
- Test `test_a_close_during_a_runs_settle_waits_for_the_settle_to_be_recorded`:
  1. Builds a published, rootless run with a live record.
  2. Pauses `complete_run` on an agent thread after its terminal record, before its settle.
  3. Closes, expecting `plugin_owned_work_not_drained`.
  4. Lets the settle land, retries the close, and reads the row from `registry.sqlite3`.
  - On ac8225a55f the first close succeeded, the settle was refused (`plugin_service_closed`), and the row stayed `published`.

**Nits:**
- `_log_unseen_refusal` now also allow-lists `RootUsage.shutdown`'s fixed `PermissionError` codes (`root_users_not_drained`, `root_authority_unavailable`, `root_cleanup_or_recovery_pending`). Any other error still logs only its type name.
  - The `logger.warning` statement itself is unchanged, so its inventory digest did not move. The inventory check passes without `--write`.
- A refusal is now logged at most once per finalize, and only when no close raises it. A `_Finalize` record holds the finalize future, a count of the closes waiting on it, and a `reported` flag, all changed under the service lock.
  - `finish` logs the refusal only if no close is still waiting.
  - A close that receives the refusal marks it reported and raises it.
  - The last close to give up logs it only if finalize had already settled.
  - The `reported` flag also covers a close giving up in the instant between the future's result and `finish`. No test pins that thread race.
- Tests:
  - `test_a_refused_finalize_after_a_cancelled_close_is_logged_and_retryable` is parametrized over a typed refusal, a root-usage `PermissionError` code, and an OS `PermissionError` that names a path (only "PermissionError" is logged).
  - `test_a_refusal_is_logged_once_and_only_if_no_close_raises_it[waits]`: a joined retry raises the refusal and nothing is logged. On ac8225a55f one wrong log appeared.
  - `[gives-up]`: two closes give up and exactly one log appears. On ac8225a55f there were two.
  - `test_a_close_that_gives_up_after_the_refusal_landed_logs_it`: the close is cancelled only after `finish` ran.

**Reproduced on ac8225a55f's `service.py`:** the 4 round-2 tests that cover the old behaviour failed (the root-usage logging node, both once-only nodes, and the `complete_run` test). The typed and OS-error logging nodes passed, as they should.

**Controls (round-2 fixed file, one change reverted at a time):**
- Pop the run before the settle: only the `complete_run` test fails.
- No `PermissionError` allow-list: only the root-usage logging node fails.
- `claim_unseen_refusal` ignores waiting closes: the `[waits]` node and the late-give-up test fail.
- The last close to give up never logs: only the late-give-up test fails.

**Runs after review round 2 (macOS, scratch-profile runner; no log has an "Operation not permitted" line):**
- The file passed 24 of 24 in each of 6 runs, with `-W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning`. No run logged "never retrieved", "never awaited", "Task was destroyed" or "Event loop is closed".
- `Tests/Plugins` at -n 4: 1320 passed, 4 skipped, 3 failed. The 3 are the same dev reds, with the same errors.
- `check_persistent_diagnostic_inventory.py`: verified with no drift. `ruff check`, `ruff --select F` and `ruff format --check`: clean. `Tests/lint/ruff_gate.py`: exit 0. `scripts/preflight.sh`: all checks passed.
- `service.py` is now 2872 lines; it still has no size-ratchet row.

**Review round 3 (2026-12-13, at 68f00ee1eb).** The round-2 Important and both nits were confirmed fixed. One Minor remained, already present on dev: a close could pass its live-run check while a run was being bound.
- **The race:**
  1. `bind_run`'s worker step checks `_closing`, then calls `reserve_launch` and `publish_process` without the lock.
  2. A close in that gap finds `_live_runs` empty and queues finalize behind the step.
  3. The step records the run.
  4. Finalize succeeds, since `_ordinary_calls` is empty by then and the run is rootless.
  5. The later `complete_run` settle is refused, and the row stays `published`.
- Hook and MCP reservations (`hooks.py` `reserve`, `connection_ownership.py` `reserve`) have the same gap. They are ordinary worker calls that add their `hook:` or `mcp:` record to `fences.runs`, the same dict as `_live_runs`.
- **Fix:** `finalize` re-checks `_live_runs` under the lock after its `_ordinary_calls` check, and refuses with `plugin_owned_work_not_drained` (retryable). Finalize runs on the worker only after any binding step ahead of it has finished, so this one check covers `bind_run` and both reservation paths.
- **Test** `test_a_close_during_a_runs_binding_refuses_until_its_settle_lands`, from the reviewer's `rv_r3_probe_bind_race.py`:
  1. Holds a `bind_run`-shaped worker step after its closing check and its reserve and publish, before its record.
  2. Starts a close in that gap.
  3. Lets the step record its run, then requires the close to refuse with `plugin_owned_work_not_drained`.
  4. Settles the run with `complete_run`, retries the close, and reads the row from `registry.sqlite3`.
  - It also asserts that `_live_runs` is `fences.runs`, which the hook and MCP coverage relies on.
- **Control:** with 68f00ee1eb's `service.py`, which lacks only this re-check, the test fails: the close succeeds, the settle is refused, and the row stays `published`.
- **Runs** (macOS, scratch-profile runner; no log has an "Operation not permitted" line):
  - The file passed 25 of 25 in each of 6 runs with `-W error::RuntimeWarning -W error::pytest.PytestUnraisableExceptionWarning`, with none of the four warning lines.
  - `Tests/Plugins` at -n 4: 1321 passed, 4 skipped, 3 failed. The 3 are the same dev reds, with the same errors.
  - `ruff check`, `ruff --select F` and `ruff format --check`: clean. `ruff_gate.py`: exit 0. Preflight, including the diagnostic inventory: all checks passed.
  - `service.py` is now 2877 lines; it still has no size-ratchet row.
<!-- SECTION:NOTES:END -->
