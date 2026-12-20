---
id: TASK-47818
title: Stop the compact-setup gates racing their own probe release and the App startup timers
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 23:58'
updated_date: '2026-12-20 07:09'
labels:
  - flaky-test
  - perf-guard
  - dev-red
dependencies: []
references:
  - Tests/Performance/test_compact_setup_ownership.py
  - Tests/Performance/test_compact_model_original_checked_read.py
  - Tests/Performance/_compact_original_config_gate.py
  - Tests/Performance/_compact_setup_ownership_controls.py
  - backlog/tasks/task-45832 - Compact-setup-ownership-test-flakes-at-the-action-task-check-under-load.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Perf Guard's "UI latency guardrails" job keeps failing at
`test_compact_setup_retains_owner_source_choices_and_native_callback`, child line 224:
`assert gate.action_task is not None and gate.action_task.done()`, a bare AssertionError. Two recent cases:

- PR #4293, run 50531640189, job 155919247694, `[missing_providers]` (attempt 1; attempt 2 passed).
- PR #3569, run 50538772048, job 155941587304, `[recancel]`.

Between 2026-12-16 and 12-19, about 300 perf-guard runs had 15 compact-step failures. All were latency misses: about
12 at that line, and the rest at `test_compact_model_original_checked_read.py` line 104 ("blocked its actual shared
loop"). #4070 (TASK-36511), which TASK-45832 expected to fix this, had merged on 2026-12-12.

The goal is to find out whether the product or the test races, fix that at the root, and keep the owner-ruled 100 ms
probe bound (TASK-36390/36511) and every ownership assertion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is named and reproduced red on demand with an injected delay or forced order under dev's code
- [x] #2 The same injection is green with the fix, and the 100 ms bound still fails a loop that misses it
- [x] #3 Negative controls: removing the new hold, or breaking the product's retire-before-cancel ownership, goes red
- [x] #4 A latency miss names itself, its lag and the UI-thread stack lead instead of a bare AssertionError
- [x] #5 Both compact files pass repeatedly CI-style, and the light tier and Architecture show nothing dev lacks
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pull both CI logs and the perf-guard failure history; classify every failure by assertion.
2. Instrument a scratch copy: UI-loop steps over 4 ms, milestones around install/mount/probe, the deferred startup
   jobs' start/end, and all-thread stacks at the 100 ms timeout. Run the file under load until it fails.
3. Force the order with injections (a loop stall at the probe; deferred jobs forced into the window; a slow action)
   and classify each as product or test race.
4. Fix the test races in the gate and the two tests; keep the bound and every assertion.
5. Red/green with each injection, negative controls, soak, light tier, Architecture by node id, lint and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: two races in the test, not in the product.**

1. *The gate arms beside the App's overdue startup jobs.* `gate.install()` runs on the UI loop and holds it for
   3.5-5 s while it compiles each pinned module. The App's two 5 s deferred timers (Notes wiring, which seeds the
   agent-lessons root in an IMMEDIATE transaction, and media cleanup) fall due under it. In an instrumented run they
   ran between install and the probe in all 12 gated outcomes, and straddled the probe for `choice` and `dispose`.
   Stack leads at local misses named `initialize_agent_lessons_folder` (a 901 ms step with 24 ms of CPU) and a
   1,678 ms `perform_media_cleanup`. In the app these jobs run 5 s after start, not while a compact bar is mounted.
   They only collide with the probe because the test's own install delays them.
2. *The 100 ms covered the probe and the whole action.* `CompactSetupControlGate._act` set `progress` only when the
   action finished. A probe answered in time but followed by a slow action got the release anyway, and the action's
   intervention then ran after the worker had moved on. Under an injected 150 ms action delay, dev fails with
   `reader_started != 0` (`queued_reader`), the swapped body executing (`queued_body`), or the action still unfinished
   at line 224 (`body`). These are the same three assertions the TASK-36511 lessons entry lists.

The product's ownership is correct. `CompactModelBar.on_mount` awaits `run_preparation_read`, which returns only
after physical retirement. Every failure was the gate or the loop timing, never a retirement check.

**Fix.**
- `finish_deferred_startup_jobs(app)` (in `_compact_original_config_gate.py`, called by both tests before arming)
  awaits those two Timer tasks, then a `call_next` sentinel on the App. Textual runs a fired timer's callback from the
  App's callback queue, so the sentinel runs only after both jobs have finished. This follows the tests' existing
  settling of skill trust and the AgentRuns readers. Nothing sleeps or polls, and every wait is bounded (15 s, 30 s).
  The timers come from `record_startup_timers(app)`, which each test calls right after constructing the App: it
  keeps every `(callback, Timer)` the App's `set_timer` creates. `app._timers` is a WeakSet, so a one-shot timer that
  has fired can drop out of it; the record still has it. If either job was not scheduled as itself (renamed, wrapped
  in a lambda, moved off `set_timer`), the helper fails with `deferred_startup_job_not_found` and the job's name
  (review r2). Media cleanup is also legitimately unscheduled when `[media_cleanup] enabled` or `cleanup_on_startup`
  is false, or Backup_Recovery refuses `db.media.primary`, so both fixture configs pin the two keys true and the
  message names those cases (review r3).
- The match no longer reads Textual's wrapper, but the drain does. The `call_next` sentinel runs after the jobs only
  because Textual 8.2.8 delivers a fired `set_timer` callback as `partial(app.call_next, job)` and the App flushes
  that queue in order; awaiting the timer tasks alone left both jobs still queued in every run of review r3's probe.
  So each recorded job timer must carry exactly that delivery, or the helper fails with
  `('textual_set_timer_delivery_changed', <job>, <callback repr>)`. Round 3 dropped round 2's canary on the claim
  that the helper no longer read that wrapper; the claim was wrong. With delivery moved to `call_after_refresh`, that
  helper passed and both jobs ran 1.5-2.3 s after it returned, inside the probe window (review r3, probe B). This
  check replaces the canary and pins the recorded job timers themselves. The record
  is an instance attribute that delegates to the stock `set_timer`; no product code reads `set_timer` from the App's
  instance dict, so this does not repeat TASK-42140's lesson, where replacing a stock service's method on the instance
  made the Console refuse the send. A timer that does not fire is named by its job.
- The bound is unchanged: `progress.wait(0.1)` still has to see the probe answer. The subclass now sets `progress`
  when the probe runs. A `_after_probe` hook in the base controller holds the read until that action has finished.
  The hold is bounded at 8 s, inside the worker's own 10 s `release.wait`, so its timeout is the one reported:
  `compact_control_action_unfinished_while_held` in `invalid`. A lock makes the probe's decision to act and the
  controller's decision to stop waiting atomic. `actual_loop_probe_called_after_release` keeps its meaning (after the
  release); a probe after the controller's decision is refused but not counted there.
- Line 224 (child line 231 after this change) now also requires `gate.probe_answered_in_bound`. Its message gives the
  lag in ms and `gate.stack_lead()`: the first frames in `tldw_chatbook/` or `Tests/` (not the gate's own monitoring
  callbacks), then the innermost distinct frames with recursion collapsed, both bounded. The lead is now captured on
  every miss (up to 64 frames), not only under `TLDW_LOCAL_COMPACT_STACKS=1`.
- The checked-read receipt's `actual_loop_progress_while_original_checked_read_held` now also requires
  `probe_answered_in_bound`. A probe landing after the bound but before the release, during the stack walk, can no
  longer pass (review r1). Its message carries the lag in ms and the same lead (review r2, AC#4).

**Why this does not loosen anything.** The probe still has to answer within 100 ms, and an injected 150 ms loop stall
at the probe still fails all 12 gated outcomes (below). The test still proves the original callback's producer
finished and retired before the checks (`_physically_retired` and the other assertions are untouched). It now also
proves the intervention ran while the read was held, which before was true only when the action was fast enough.

**Evidence** (base `b2b8d24ce4`, `-n 4 --timeout=180`, `RUN_NO_CONFIG_PATH=1`, load 38-86). The injections were
scratch-only edits applied to the dev copy and the fixed copy of the same files. The forced-order rows ran on the
committed code. The action-delay and stall rows and the negative controls ran on an earlier copy with identical hold
and assertion code, where the settle was inline rather than the shared helper:

| injection | dev | fix |
|---|---|---|
| none (load 45) | 15 passed | 15 passed |
| forced order: the media job blocks the loop 400 ms, starting as the gated read starts if the gate is armed when the job runs, else at once | 10 failed of 15 (9 at line 224, 1 refusal check) | 15 passed (all 15 stalls ran before arming) |
| same, checked-read test | 2 failed of 2 (line 104 message) | 2 passed |
| action delayed 150 ms after an on-time probe | 3 failed (`body` line 224, `queued_body` line 243 `custom_all_calls`, `queued_reader` line 248 `reader_started`) | 15 passed |
| 150 ms loop stall queued just before the probe | 12 failed (line 224, bare) | 12 failed (line 224, `'loop_probe_missed_100ms_bound_while_read_held', 154, (('events.py', 'Handle._run', 88), ...)`) |

Negative controls on the fix:
- action delay with the hold removed: 10 failed;
- product mutation (`run_preparation_read` re-raises cancellation without waiting for the producer, in place of
  `cancelled = error`): `[recancel]` failed with `compact_control:AssertionError`.

**Same load, interleaved** (dev source in a detached base worktree, then the branch, three times; ownership file,
load 93-129):
- dev: 5, 3 and 2 failed, 10 of 45 nodes, every one the bare line-224 assert;
- fix: 1, 0 and 0 failed, 1 of 45, the named miss below.

That is p = 0.007 on nodes (two-sided Fisher).

**Soak on the final code** (both compact files, 17 nodes a run): three runs at `-n 4` (loads 79-110) and one serial
run the way perf-guard runs them (`-p no:xdist -v --timeout=300`, load 75-83). Two runs passed. With the light tier's
serial ownership run and the comparison's fix arm, five nodes missed the bound in 135 node runs, each named:
- loop idle in `KqueueSelector.select`, three times: `missing_defaults` 110 ms (load 93), serial `queued_body`
  148 ms (load 80), `remove` 115 ms (load 93);
- `queued_reader` in Textual `Compositor.reflow` from `Screen._refresh_layout`, twice: 180 ms (load 110), 165 ms
  (light tier, load 95).

None was a deferred startup job or a released action. A loop idle in `select` 100 ms after `call_soon_threadsafe`
was running no UI step. The likely wait is the OS scheduler or the GIL, on a machine 5-7 times oversubscribed (18
cores). The light tier, Architecture and lint commands are in the PR body.

**Review r1 follow-ups** (six Minors, on the round-2 code, `-n 4 --timeout=180` unless noted; child line numbers here
are one lower than on the round-3 code, which adds one line before them). Each injection was a scratch edit, reverted
and checked byte-identical afterwards:
- wrapper shape (Minor 1): with `set_timer`'s callback replaced by a plain lambda, 17 of 17 nodes fail with
  `('textual_set_timer_wrapper_changed', '<function ... <lambda> ...>')`;
- late probe (Minor 2): a 150 ms stall queued before the probe fails 14 nodes (12 gated outcomes and both checked-read
  nodes, which now fail through `probe_answered_in_bound`); the 3 direct-route outcomes have no gate and pass;
- hold timeout ordering (Minor 4): with the action sleeping 12 s, `[normal]` (serial) fails first at child line 227
  with `(True, ('compact_control_action_unfinished_while_held',))`, not at the worker's own 10 s wait;
- stack lead (Minor 5): a 150 ms stall in a function compiled as `tldw_chatbook/app.py` puts
  `(('app.py', 'owned_stall', 3),)` first in all 12 gated messages. An unforced miss named
  `install_owner_local_box_models.<locals>.get_box_model` (`tldw_chatbook/__init__.py`) the same way;
- still green and red where they were: the 150 ms action delay passes 15 of 15, with the hold removed it fails
  (`queued_body`, `queued_reader`), and the recancel product mutation still fails `[recancel]` with
  `compact_control:AssertionError`.

Soak after these changes (load 15-60): both compact files three times at `-n 4` and once serial
(`-p no:xdist -v --timeout=300`), 68 of 68 node runs passed. A plain run before that, at load 59-90, had three named
misses (`queued_reader` 145 ms in `Compositor.reflow`, `body` 131 ms idle in `select`, `normal` 131 ms in
`Signal.publish` from `Screen._refresh_layout`), all of the owner class below. The light shard passed in full (load
40-60).

**Review r2 follow-ups** (four Minors, on the round-3 code, load about 20-24 for the injections). The product edits were
scratch-only, reverted, and `git diff -- tldw_chatbook` was empty afterwards:
- job not found (Minor 1): with the Notes timer's callback wrapped in a lambda at `app_startup.py:114`, the round-2
  helper passed 17 of 17 nodes silently (the gap), and the round-3 helper fails 17 of 17 with
  `('deferred_startup_job_not_found', ['_deferred_wire_notes_sync_services'])`. Wrapping `perform_media_cleanup` the
  same way at `app_lifecycle.py:1500` fails `[normal]`, `[malformed]` and checked-read `[compose]` with
  `('deferred_startup_job_not_found', ['perform_media_cleanup'])`;
- checked-read lag (Minor 3): a 150 ms stall before the probe now prints `('Original compact model settings read
  blocked its actual shared loop', 151, ...)` and `160` for the two checked-read nodes; before, the message had no lag;
- Minor 4 is the `Raises:` docstring only (the 30 s sentinel wait's bare `TimeoutError`); Minor 2 is PR-body wording.

Soak on the round-3 code (load 15-22): both compact files three times at `-n 4` and once serial
(`-p no:xdist -v --timeout=300`), 68 of 68 node runs passed. The record found both jobs in every run. The light shard
passed in full (load 12-17).

**Review r3 follow-ups** (one Important, one Minor; round-4 code, `-n 4 --timeout=180`, load 15-19). Mutations were
scratch-only, reverted, and `git diff -- tldw_chatbook` was empty afterwards:
- delivery guard (Important): with Textual's `MessagePump.set_timer` patched in the child to deliver a fired callback
  through `call_after_refresh` (review r3's probe B), the round-3 helper passed `[normal]`, `[body]`,
  `[queued_reader]` and checked-read `[compose]` silently, and this helper fails all 4 with
  `('textual_set_timer_delivery_changed', 'perform_media_cleanup', "functools.partial(<bound method
  MessagePump.call_after_refresh ...")`. On real Textual 8.2.8 the soak below passes;
- config named (Minor): both fixture configs pin `[media_cleanup] enabled = true` and `cleanup_on_startup = true`.
  The not-found message names the config and Backup_Recovery cases. The Notes lambda wrap fails `[normal]`,
  `[malformed]` and checked-read `[compose]`; the media lambda wrap fails `[normal]`, `[recancel]` and checked-read
  `[mount]`, each with `deferred_startup_job_not_found` and the job's name;
- unchanged reds: the recancel product mutation fails `[recancel]` at child line 228 with
  `(True, ('compact_control:AssertionError',))` (`remove`, `dispose`, `closing` pass), and a 150 ms stall before the
  probe fails `body`, `queued_body`, `normal` (lags 150-151 ms) and both checked-read nodes (152 ms), all named.

Soak on the round-4 code (load 17-23): both compact files three times at `-n 4` and once serial
(`-p no:xdist -v --timeout=300`), 68 of 68 node runs passed, so the delivery guard holds on real Textual 8.2.8 in
every node. The light shard passed in full (load 16-19).


**Not fixed (owner).**
- The other loop holders seen at misses (compositor reflow, `_sync_native_console_chat_ui`, the workspace context
  tray recompose) are real attach-time UI-loop work. That is TASK-36511's open AC#1, against the owner-ruled 100 ms
  bound. So is scheduling delay on an oversubscribed machine. Either can still fail a CI run, and the failure now names
  the step or shows `select`.
- The two startup jobs this change steps around still stall the product, and no test times them now. Both are filed
  as TASK-47819 (To Do):
  - the deferred Notes wiring opens an IMMEDIATE SQLite transaction on the UI thread (`Notes/agent_lessons.py:281`;
    901 ms with 24 ms of CPU seen here);
  - `perform_media_cleanup` is a timer pointed straight at an async method, so the App's message pump awaits its
    thread work (1,678 ms seen). This is the pattern TASK-47318 fixed for the DB-size update.
- TASK-45832 (To Do) covers the same flake. Its 40-run soak ACs are not run here, so it stays open.

Files: `Tests/Performance/_compact_original_config_gate.py`, `Tests/Performance/_compact_setup_ownership_controls.py`,
`Tests/Performance/test_compact_setup_ownership.py`, `Tests/Performance/test_compact_model_original_checked_read.py`,
`backlog/docs/lessons-testing-evidence.md`, and the follow-up `backlog/tasks/task-47819 - …md`.
<!-- SECTION:NOTES:END -->
