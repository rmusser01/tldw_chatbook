---
id: TASK-47377
title: Run the periodic DB-size update off the App message pump
status: Done
assignee: []
created_date: '2026-12-14T17:55:00Z'
updated_date: '2026-12-30'
labels:
  - performance
  - responsiveness
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every 120 s the DB-size telemetry runs through `lambda: app.call_later(update_db_sizes)`. Textual awaits a `call_later` callback on the App's message pump, so each tick holds every App message, typed keys included, for as long as the update's stat thread takes to finish. TASK-47318 moved the start-up update off the pump, where that thread took 0.3-2.0 s, and left the periodic one as a follow-up because it had only been read, not measured. This task measures whether a tick delays keys in a running app, idle and while a reply streams, and moves it off the pump only if it does, keeping every backup protection the update carries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A private-profile measurement shows, per periodic tick, how long the App message pump is held and how long keys typed during the tick wait, idle and while a reply streams, before and after any change
- [x] #2 If a tick delays keys, the tick no longer runs the update on the App message pump, and the update's maintenance admission, accounting and shielded stat worker are unchanged
- [x] #3 At most one timer-started DB-size update runs at a time (the message pump ran them one after another)
- [x] #4 Shutdown cancels an update a tick started, together with the app's other deferred startup tasks
- [x] #5 A test that fails before the change pins it, and the timer census still finds the tick's real callback
- [x] #6 The findings open with wall-clock time per action before and after, and list what was not verified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the TASK-47318 notes and the timer census that pins the tick's shim.
2. Extend the TASK-47318 harness: a stand-in provider streaming a long reply, keys typed through several ticks, and a probe that times each key's wait on the App pump and each tick's hold.
3. Measure PR 4213's head (the tick still on the pump), idle and streaming, at least 5 runs per condition.
4. If the tick delays keys, point the interval at the tracked task TASK-47318 added, keep one update at a time, and pin it with a test that is red before the change.
5. Re-measure with the same harness and write the findings, per-action times first.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Wall-clock time per action, before and after

Each run is `python -m tldw_chatbook.app` in a fresh private profile under a 120x40
pseudo-terminal (ConPTY, Windows 10, 20 logical CPUs), with a stand-in llama.cpp
provider on loopback. After the first frame and 3 s of quiet, the **streaming** runs
send one message, and the stand-in streams a 2400-word reply. The **idle** runs send
nothing. Then the harness types `x` and Backspace in turn, every 50 ms for 90 s. The
probe sets the DB-size interval to 6 s, so a run sees about 15 ticks; each tick does
the same work as at 120 s. `before` = PR 4213's head `b9958ea469` (the tick still runs
`lambda: app.call_later(update_db_sizes)`); `after` = this branch. Conditions
alternate run by run; 5 rounds. Median (range or p90) in milliseconds.

The machine was not quiet: the owner's own programs (a game and a browser) kept it at
18-90% CPU (run medians), unevenly. The first table uses only the runs whose median
machine CPU stayed under 40%; the second uses all 20 runs.

Runs under 40% machine CPU (streaming 3+3 runs, idle 3+2 runs, 45 ticks a condition, 30 for idle after):

| action | streaming, before | streaming, after | idle, before | idle, after |
|---|---|---|---|---|
| ticks that held the App message pump 50 ms or more | 8 of 45, 51-444 ms | 0 of 45 | 1 of 45, 52 ms | 0 of 30 |
| key typed during a tick: wait before the App handles it | 22 (p90 270, max 349) | 15 (p90 83, max 219) | 9 (max 50) | 0 (max 1) |
| key typed in the same span just before a tick: wait | 0 (p90 7) | 2 (p90 37) | 0 (p90 1) | 0 (p90 1) |
| key typed during a tick: echo on screen | 60 (p90 280, max 482) | 69 (p90 287, max 686) | 28 (max 53) | 15 (max 22) |
| key typed in the same span just before a tick: echo | 18 (p90 72) | 32 (p90 133) | 14 (p90 25) | 14 (p90 19) |
| extra App wait per tick (keys during it, over the span before it) | median 0, p90 48, max 1342 | median 0, p90 52, max 3115 | median 0, p90 7, max 55 | median 0, p90 0, max 1 |
| key typed at any other moment: echo, median / p95 | 18 / 116 | 20 / 117 | 13 / 32 | 14 / 29 |

All 20 runs (machine CPU run medians: before 18-85%, after 20-90%):

| action | streaming, before | streaming, after | idle, before | idle, after |
|---|---|---|---|---|
| ticks that held the App message pump 50 ms or more | 32 of 75, 51-1043 ms | 0 of 75 | 15 of 75, 52-368 ms | 0 of 71 |
| key typed during a tick: wait before the App handles it | 144 (p90 529, max 995) | 17 (p90 80, max 368) | 41 (p90 180, max 324) | 25 (p90 87, max 814) |
| key typed in the same span just before a tick: wait | 1 (p90 78) | 8 (p90 57) | 0 (p90 10) | 14 (p90 99) |
| key typed during a tick: echo on screen | 218 (p90 761) | 82 (p90 294) | 59 (p90 558) | 88 (p90 304) |
| extra App wait per tick | median 12, p90 1096, max 7644 | median 0, p90 449, max 3631 | median 0, p90 42, max 676 | median 0, p90 39, max 580 |
| key typed at any other moment: echo, median / p95 | 27 / 193 | 26 / 174 | 16 / 52 | 18 / 71 |
| typed keys that never reached the app | 0 of 9,005 | 0 of 9,005 | 0 of 9,005 | 0 of 9,005 |

At the real 120 s interval (one streaming run per side, interval left alone, keys
typed through the tick; both at about 90% machine CPU from the owner's programs):

| action | before | after |
|---|---|---|
| the 120 s tick's update | 461 ms | 1493 ms |
| App message pump held by it | 461 ms | not held |
| keys typed during it: wait before the App handles them | 458, 425, 344, 326, 252, 188, 137, 124, 79, 27 (queued behind the hold) | 0.5-92, median 10 (n 30) |

A key's **wait** runs from the moment Textual's input thread makes the Key event to
the moment the App's message pump starts handling it. Its **echo** runs from the
harness writing the key to the first screen whose composer shows it (`x` there, or
gone again after Backspace). Between 13% and 35% of the keys, depending on the
condition, share a screen with the next key and have no echo of their own. A key is
**during a tick** when its Key event was made while a tick's update ran. The **extra wait per tick** sums each key's wait during
the tick, minus the average wait of the keys typed in the same length of time just
before the tick.

### What the tick did, and why it waited

- Before: the interval's lambda called `app.call_later(update_db_sizes)`. Textual's
  `MessagePump.on_callback` awaits a `call_later` callback, so the App pump waited for
  the update's stat thread, and every App message waited behind it. Of the 158 keys
  that waited 30 ms or more during a streaming tick, 156 sat behind that one
  `Callback` message on the App pump.
- After: the interval calls `DBStatusManager.start_update_task`, the method PR 4213
  added for the start-up timer. It starts the same `update_db_sizes()` as a task the
  app tracks in `_deferred_startup_tasks`. None of the 435 keys that waited 30 ms or
  more during an after-change tick sat behind an App message of 50 ms or more, and in
  the probe's samples the main thread was mostly idle in the event loop or rendering.
- Why a tick takes 10 ms one time and 14 s another: the three DB-path getters run
  under the guarded config helpers (`Backup_Recovery/config_participants.py`
  `operation`). Those take `_settings_rebuild_lock` and `_config_file_lock` with
  `acquire(timeout=0.05)` in a loop. During a stream, other worker threads take the
  same locks: Console's readiness projection (`console_spend_projection.read_current`),
  the scheduler heartbeat, the emergency-stop path, and the user-data-dir stamp check.
  Storage admission (`Backup_Recovery/admission.py`, `storage_admission.py`) does Windows
  handle opens, stats, security queries and `realpath` meanwhile. Under machine load
  those slow down, and the stat thread waits seconds for the lock: up to 1.0 s before,
  up to 5.9 s streaming and 14.3 s idle after. Ticks ran longer after the change. Two
  things differ, and I did not separate them: the after runs had more machine load,
  and the App keeps working during a tick, where before the held pump paused much of
  that work. The update is telemetry for the Library Details disclosure, so a late
  value costs nothing visible.
- What the remaining gap is: keys typed during an after-change tick still wait a few
  milliseconds more than keys just before it (median 15 vs 2 ms in the quieter
  streaming runs). The probe puts those moments in storage-admission bursts on other
  threads, which are also what makes the tick long. I did not separate how much of the
  gap the stat thread's own lock polling adds; it is not the App pump.

### Protections

`update_db_sizes` is unchanged: the maintenance admission check it runs first (so an
update a tick started after a backup closed admission returns at once), the
`_maintenance_calls` count the backup drain waits for, the tracked stat worker and its
`asyncio.shield`, and the guarded getters with their storage checks. The backup review
`Docs/Development/backup-uat-remediation-evidence-20260913/db-size-maintenance-causal-review-20260914.md`
asked for the gate to cover already queued timer deliveries: a task a tick created is
such a delivery, and it passes the same gate. Shutdown cancels the task with the app's
other deferred startup tasks (`_drain_app_unmount_services`). No tick can start one
afterwards: Textual stops the App's timers before it sends Unmount, and a tick does
nothing once `app._exit` is set; `on_unmount` also stops the interval. A cancel leaves the stat worker tracked until its thread
returns, as for the start-up update in TASK-47318: quit no longer waits for that
thread (before, the quit key waited behind the held pump), and the first part of
`on_unmount` can overlap it. If the thread finishes before the drain cancels the task,
the update still publishes `db_sizes_status` as before; after the cancel its result is
discarded. Each config getter it calls runs its own storage admission, and the Windows
folder pins are borrow-counted, so no protection waits on it. One timer-started update runs at a time: a tick that comes
while an update still runs starts nothing (`_update_task`), and the next tick collects
again. The pump used to queue such ticks and run them one after another. Library's
Details refresh calls `update_db_sizes` directly, as before; this one-at-a-time rule
does not cover it, though its maintenance admission and count do.
Skipping dropped 4 of 15 ticks in one idle after-change run, the one whose ticks took
up to 14 s at 90% machine CPU, with the interval at 6 s. (AC #3 said "one DB-size
update"; a review pointed out the Details refresh and the queueing, and it now says
"one timer-started update".)

### Changes

- `tldw_chatbook/Utils/db_status_manager.py`: the interval calls `start_update_task`;
  `start_update_task` skips while its last update still runs.
- Tests, each red on PR 4213's head:
  `Tests/Utils/test_db_status_manager.py::test_periodic_tick_starts_the_tracked_task_instead_of_awaiting_on_the_pump`
  (the interval's callback was the lambda),
  `::test_a_tick_while_an_update_runs_starts_no_second_one` (4 updates started, not 1),
  `Tests/Performance/test_app_startup_performance.py::test_periodic_db_size_tick_leaves_the_app_message_pump_free`
  (booted app, stat thread held, an App callback must still run; before, the wait for
  that callback timed out), and
  `::test_shutdown_cancels_a_periodic_db_size_update_still_waiting` (the app quits while a
  tick's stat thread is held; the update is cancelled and its count settles). The last
  one looks for the update the way shutdown sees it, as the one pending
  `deferred_db_size_update` task in the app's registry; before the change there is none,
  because the tick's update ran on the App pump instead.
- `Tests/Utils/test_db_status_manager.py::test_a_tick_while_admission_is_closed_collects_nothing`
  (added after review): a tick while a backup has closed admission counts no call,
  starts no stat worker and publishes nothing. It passes before the change too; it pins
  that the timer path keeps going through the gated entry.
- `Tests/Architecture/test_timer_path_static_update_inventory.py`: the clock-root pin and
  the known-roots check name `start_update_task`; the two rows for the old shim are
  gone. `test_deferral_shim_callback_resolves_through` still covers `call_later` shims
  with its own fixture.

### Tests run

- New tests red on PR 4213's head `b9958ea469`, green here: the four named above, plus
  the timer census's `test_census_actually_finds_the_known_clock_roots` and
  `test_clock_root_set_is_pinned`.
- Affected tests on this branch (Windows private profile): 63 passed:
  `test_db_status_manager.py`, `test_db_status_maintenance.py`, the timer census file,
  `test_footer_token_timer_retired.py`, the footer-scheduling tests in
  `test_ui_responsiveness.py`, `test_app_lifecycle_events.py`,
  `test_app_startup_delegation.py`, Library's DB-size Details test, and the start-up and
  periodic app tests. The shutdown test passed 3 of 3 runs on its own.
- PR 4213's start-up test (`test_startup_db_size_update_leaves_the_app_message_pump_free`)
  failed once, in a combined run while another test run and the owner's programs loaded
  the machine; its output was not kept. It has passed every run since: alone, after the
  periodic test, starved onto one CPU, and in the 63-test run.
- `Tests/Architecture -n 4`: the same 60 failures as dev `1f43e1a5a6` in this environment,
  plus one worker killed by the 300 s timeout in
  `test_persistent_diagnostic_inventory.py::test_task_15103_review_ledger_canonical_schema_and_arithmetic`
  (125-138 s on the earlier quiet runs, 248 s for its siblings today). Alone it passed in
  282 s.
- `ruff check tldw_chatbook --select F` passes. `scripts/preflight.sh` passes every check but
  Canvas Mermaid, which needs the pinned Python build (as on PR 4213).
- After rebasing onto dev `a687dcc72b` and the review fixes (2026-12-14), the affected
  set, now with the timer-census and size-ratchet files whole, ran on this branch:
  284 passed, and the reworked shutdown test passed 2 more times on its own.
  `Tests/Architecture -n 4` on that head: 60 failed and 1553 passed, the same 60 nodes
  that fail on dev `a687dcc72b` here. One of them is new since the earlier baseline
  (`test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`,
  a `Chatbooks/chatbook_creator.py` rename on dev) and fails on dev with the same diff.
- 2026-12-28: #4213 merged on 2026-12-18 (`5e24839b17`), so this PR's own 7 commits
  were rebased onto dev `fa318394fb` without #4213's old ones. The rebase was clean and
  its added and removed lines matched the reviewed version. Two of its tests then raised
  `TypeError`: dev `b191e02399` removed `_wait_until`'s `pause=` parameter (it always
  sleeps on the loop now), as #4213's own test met before it merged (`ad7d1ce047`). The
  periodic and shutdown tests drop `pause=` and the pilot the same way; they already
  slept on the loop while the stat thread was held. Negative control: with the tick
  pointed back at `lambda: app.call_later(update_db_sizes)` the periodic test fails at
  the App-callback wait ("condition was not met within 10.0s"). Affected set on the
  rebased tree (this file's DB-size, shutdown and TTS nodes; `test_db_status_manager.py`,
  `test_db_status_maintenance.py`, the timer-census and size-ratchet files,
  `test_footer_token_timer_retired.py`, `test_app_lifecycle_events.py`,
  `test_app_startup_delegation.py`, `test_ui_responsiveness.py`, Library's DB-size
  Details test): 301 passed and 3 failed; the two `TypeError` tests then passed with
  the start-up test (3 passed). The third,
  `test_timer_path_static_update_inventory.py::test_no_timer_path_update_defaults_to_layout_true`,
  names a Chat approval-card site reached from the Buddy conversation modal's poll and
  fails the same way on unchanged dev `fa318394fb`. The shutdown drain now lives in
  `app_shutdown.py`; it still cancels and gathers the deferred startup tasks after the
  exit watchdog is armed, and no tick can start an update after it (Textual stops the
  App's timers before Unmount). The wall-clock
  figures above were measured on the dev of 2026-12-13 and not re-run.
- Later on 2026-12-28: rebased onto dev `097186b3c3` (all 8 commits unchanged, checked
  with `git range-diff`), reviewed again by a fresh Opus reviewer in passes until one was
  clean (each pass is in the PR comment; the test and docstring fixes are `Review pass 1
  (2026-12-28)`, the text fixes are in these notes and the PR description), then rebased onto `51c7766b23` (4 backlog-only commits, so these
  runs stand for it).
  On `097186b3c3`, Windows private profile, the machine at up to 100% CPU from other
  programs:
  - Affected set (this PR's 3 test files; 11 other test files that reach
    `DBStatusManager`, picked by a grep for `start_update_task`, `_periodic_db_size` and
    `db_status_manager` outside `Tests/Architecture` (which ran whole): `Backup_Recovery/test_db_status_maintenance.py`, `DB/test_sync_log_retention.py`, `Performance/test_footer_token_timer_retired.py`, `TTS/test_tts_app_ownership.py`, `UI/test_app_footer_shortcut_context.py`, `UI/test_footer_token_counter_retired.py`, `UI/test_library_crit10_notes_details.py`, `UI/test_library_crit9_rail.py`, `UI/test_library_honesty_accessibility.py`, `UI/test_ui_responsiveness.py` and `UI/test_writing_helper_runtime.py`; the size-ratchet file): 496 passed and 33 failed in 29 min. 31 of
    the 33 fail on unchanged dev too (footer, Library honesty, footer-token, TTS ownership,
    and the census layout test). The other two pass on their own on both sides: Library's
    emergency-return test, and `test_db_status_maintenance.py`'s `cancel_drain` case, which
    also passed on the head right after the whole start-up performance file, the order it
    failed in (32 passed; dev 30). Its one failure, in the combined head run, was a child
    process refused at profile binding (`close_unenrolled_clients_and_restart`, a 0.1 s
    maintenance-admission wait timing out) before the DB-size code ran.
  - Library's DB-size Details tests in `test_library_honesty_accessibility.py` are among
    the 31 here, so `test_library_shell.py::test_details_recomputes_db_sizes_on_open`,
    which opens Details and recomputes through the direct `update_db_sizes` call, was run
    instead: it passes on both sides.
  - `Tests/Architecture -n 4`: 68 failed and 1622 passed on the head (40 min), 76 failed
    and 1614 passed on dev (54 min). Every head failure also fails on dev; dev's 8 extra are
    backup-inventory and diagnostic-inventory tests on a run that lost 10 workers to load
    (the head's lost 5).
  - After the review fixes: the two booted tests, `test_db_status_manager.py` and #4213's
    start-up test, 16 passed. Negative controls on unchanged dev with the new test file:
    the periodic test fails at the App-callback wait (`lambda: ran`), and the shutdown test
    fails at the pending-task check and quits in 13 s, so a failure before the quit no
    longer waits out the held thread.
  - ruff 0.16.6 `check`, the backlog checks and `check_markup_interpolation.py` pass.
  - The census layout test failed on dev and head alike: dev `3751118836` added the approval
    card's `warning_widgets[0].update(...)` without a census row. #4556 adds that row. CI
    runs that file for this PR because the PR edits it.
- 2026-12-29: #4556 had not merged after a day (armed, behind dev, the merge queue off), so
  at the owner's word this PR carries the same census row, byte for byte, beside its
  `effect_widgets` and `reason_widgets` siblings in the same function; whichever PR lands
  second picks up an identical change. Rebased onto dev `0dd8cc6063` (all 12 commits
  unchanged, checked with `git range-diff`). On that base, Windows private profile: before
  the row, the census file, `test_db_status_manager.py` and the start-up file's DB-size
  tests gave 35 passed and 1 failed (the card row); with it, 36 passed.
- 2026-12-30: merged as #4224 (`b8060d5508`), after two more conflict-free rebases onto dev.

### Not verified

- Every number comes from one Windows 10 machine that the owner's own programs (a game
  and a browser) loaded unevenly, 18-90% CPU. The quieter subset is 2-3 runs per
  condition; nothing ran on a quiet machine, Linux or macOS.
- The 6 s interval is the probe's; the real 120 s interval was measured once per side
  (the second round waited for a quiet machine that did not come, and I stopped it).
- Whether the stat thread's own lock polling adds to the few milliseconds keys still
  wait during an after-change tick was not separated from the storage-admission work
  around it.
- Why ticks take longer after the change (more machine load in those runs, or the App
  working through the tick) was not separated.
- A backup capture or restore with a tick in flight was not run; the admission and drain
  path is unchanged and covered by `test_db_status_maintenance.py`.
- A real quit while a tick's stat thread runs, overlapping the first part of
  `on_unmount`, was traced in the code; the shutdown test covers the cancel, not the
  overlap with each unmount step.
- Not run: the full suite.
<!-- SECTION:NOTES:END -->
