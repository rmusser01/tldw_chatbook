---
id: TASK-47318
title: Shorten UI-thread work after the first screen mounts
status: Done
assignee: []
created_date: '2026-12-14T07:20:00Z'
updated_date: '2026-12-28 19:00'
labels:
  - performance
  - startup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ADR-385 terminal-client spike traced a slow first show to the app's own remaining start: the UI thread stayed busy for seconds after the first screen mounted, the first frame came 1.2-2.3 s after mount, and the screen pre-import thread held the interpreter for about 0.9 s at a stretch. Those numbers came from the spike's hidden host, not an ordinary start, and nobody had shown that moving any of that work off the UI thread brings the first frame sooner. This task measures an ordinary `python -m tldw_chatbook.app` start in a private profile, explains each long stretch of UI-thread work and what protects it, and moves only what the measurements support, without weakening any check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A repeatable harness measures an ordinary start in a private profile: launch to first frame, launch to first settled frame, and key-echo latency for keys typed at 0.5 s steps through the first 10 s, with at least 5 alternating runs per condition
- [x] #2 Each UI-thread stretch over about 100 ms after the first screen mounts is explained: what it does, why it runs on the UI thread, what waits on it, and what any check inside it protects
- [x] #3 The recommendation (move to a worker, defer, or leave) for each stretch and for the screen pre-import is backed by measured numbers
- [x] #4 Every product change keeps every protection it touches, and has a test pinning the behaviour it changes that fails before the change
- [x] #5 Before and after numbers per action come from the same harness, and the findings open with them
- [x] #6 What was not verified is listed plainly
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the testing-evidence and live-verification lessons, TASK-21113, TASK-22214, ADR-097 and ADR-198.
2. Build a private-profile harness: ConPTY launch, terminal replay for the first and settled frames and key echo, an in-process probe for UI callbacks, paint holds, interpreter holds and the DB-size thread.
3. Run 5 alternating ordinary starts per condition: dev, this branch, this branch without the pre-import.
4. Explain each UI-thread stretch over about 100 ms and what protects it.
5. Change only what the numbers support; pin each change with a test that is red on dev.
6. Re-measure with the same harness and write the findings, before and after per action first.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
### Wall-clock time per action, before and after

Every run is an ordinary start: `python -m tldw_chatbook.app` in a fresh private
profile (a stand-in provider is configured so Console opens without the setup card),
bytecode cache present, splash off, 200x50 pseudo-terminal (ConPTY), Windows 10, 20
logical CPUs, conditions alternating run by run. A key is typed every 0.5 s from the
first frame for 10 s.

On a quiet machine (11-14% CPU), dev `1f43e1a5a6` against this branch's final
commit, 3 alternating runs per side, median (range) in ms:

| action | dev | this branch | change (median) |
|---|---|---|---|
| launch to first frame | 5905 (5897-5905) | 5883 (5852-6006) | none |
| launch to settled frame | 6297 (6289-6360) | 6125 (6048-6184) | -172 ms |
| first frame to settled frame | 392 (392-455) | 178 (166-273) | -214 ms |
| first screen mounted to first frame | 481 (464-484) | 477 (455-546) | none |
| key typed at the first frame: echo | 382 (373-440) | 48 (37-51) | -334 ms |
| key typed at +0.5 s: echo | 8 (6-9) | 6 (5-9) | none |
| keys typed at +1.0 to +9.5 s: echo | 4-7 medians | 5-8 medians | none |
| keys lost | 0 of 60 | 0 of 60 | |

Even on a quiet machine the DB-size stat thread took 329-462 ms of wall time for
0-31 ms of CPU, which is what the first key used to wait for.

On a loaded machine (other programs kept it at 29-74% CPU, median about 50%), 5
runs per condition: the main batch, on this branch's earlier commit (the same change,
with the method on the app). `base` = dev `1f43e1a5a6`, `head` = this branch:

| action | base | head | change (median) |
|---|---|---|---|
| launch to first frame | 12512 (9399-14600) | 12423 (9724-15834) | none measurable |
| launch to settled frame | 13508 (9907-15433) | 12637 (9822-16881) | -0.9 s |
| first frame to settled frame | 833 (508-1022) | 214 (98-1047) | -619 ms |
| first screen mounted to first frame | 1164 (716-1274) | 1066 (849-1608) | none measurable |
| key typed at the first frame: echo | 819 (490-1009) | 123 (68-251) | -696 ms |
| key typed at +0.5 s: echo | 332 (84-520) | 18 (9-124) | -314 ms |
| key typed at +1.0 s: echo | 14 (11-54) | 14 (13-219) | none |
| key typed at +1.5 s: echo | 12 (11-29) | 23 (11-29) | none |
| key typed at +2.0 s: echo | 12 (6-17) | 12 (10-18) | none |
| key typed at +2.5 s: echo | 22 (10-70) | 15 (11-24) | none |
| keys typed at +3.0 to +9.5 s: echo (70 keys) | 14 (6-202) | 17 (8-195) | none |
| keys lost | 0 of 100 | 0 of 100 | |

"Settled" is the last change of the screen (typed keys masked out) before 2 s with
no change. The first frame is the first screen after the alternate-screen switch
with 200 or more visible characters.

Head with the screen pre-import turned off (`TLDW_SCREEN_PREIMPORT=0`), same batch:
first frame 12868 (11791-14718), settled +221 (144-275) after it, key at the first
frame 100 (56-140), at +0.5 s 29 (10-38). Against head with the pre-import on, no
action moved by more than the run-to-run spread, so on a start with a bytecode
cache the pre-import does not delay the first frame or the first keys.

### What changed

`_schedule_footer_status_updates` armed `set_timer(0.1, self.update_db_sizes)`.
Textual runs an App timer's callback on the App's own message pump
(`MessagePump.set_timer` wraps it in `call_next`), and the callback was the async
`update_db_sizes`, so the pump awaited the DB-size stat thread. That thread does
about 15 `stat`/`exists` calls (0-78 ms of CPU) but took 0.3-2.0 s of wall time
(quiet machine 329-462 ms; loaded, base 593-1133 ms and head 828-2023 ms) because it waits for the interpreter after
each call while the screen pre-import and the boot workers run. While it waited,
every App message waited too: the timer's callback that held it measured
450-1465 ms, and keys created by the input thread 17-30 ms after they were typed
were dispatched 360-680 ms later.

The timer now calls `DBStatusManager.start_update_task`, which starts the same
`update_db_sizes()` as a task in the app's `_deferred_startup_tasks`. (The method
first sat on the app; `Tests/Architecture/test_module_size_ratchet.py` pins
`app.py` and `app_startup.py` at their measured sizes, so it moved to the manager
that owns the update.) Nothing in
`DBStatusManager.update_db_sizes` changed: the maintenance admission
(`_maintenance_closed` during a backup), the `_maintenance_calls` accounting the
backup drain waits on, the tracked stat worker and its `asyncio.shield` all behave
as before. Shutdown cancels and gathers the task with the other deferred startup
tasks (`app_shutdown._drain_app_unmount_services`); a cancel during the stat wait
leaves the worker tracked until it finishes, and its done callback still collects a
late error. That changes the order at quit. Before, quit could not overlap the
update: the quit key and the App's exit message waited behind the held pump until
it finished. Now the first part of `on_unmount` (recovery service, backup
maintenance monitor, folder pins, app-owned lifecycles, ingest pool) can run while
the stat thread still runs, and nothing joins that thread until `asyncio.run`
shuts down the loop's default executor (the exit watchdog armed in `on_unmount`
bounds that). If the thread finishes before the drain cancels the task, the update
still publishes `db_sizes_status` as before; after the cancel its result is
discarded. Each config getter it calls runs its own storage admission, and the
Windows folder pins are borrow-counted (`windows_files._pinned_stat`), so no
protection waits on it. `TldwCli.update_db_sizes`,
whose only caller was the start-up timer, is removed.
The 120 s periodic update already ran through `call_later` and is unchanged.

Files: `tldw_chatbook/Utils/db_status_manager.py` (`start_update_task`),
`tldw_chatbook/app_startup.py` (timer target), `tldw_chatbook/app.py` (the orphaned
`TldwCli.update_db_sizes` removed),
`Tests/Performance/test_app_startup_performance.py`
(`test_startup_db_size_update_leaves_the_app_message_pump_free`: boots the real app,
holds the stat thread, and requires an App callback to run while it is held; red on
base at that wait with "condition was not met within 10.0s", green on head),
`Tests/UI/test_ui_responsiveness.py`, `Tests/Performance/test_footer_token_timer_retired.py`
(timer-target pins).

### Every UI-thread stretch over about 100 ms after the first screen mounts

From the head runs, UI-loop callbacks of 60 ms or more between the first screen's
mount and 10 s after the first frame (5 runs). Wall time is much longer than CPU
time in all of them: the UI thread is waiting for the interpreter behind the boot
worker threads (storage admission's file stats, ChaChaNotes reads) and, from about
0.2 s after `_ui_ready`, the screen pre-import.

| work | runs | wall ms median (range) | CPU ms median | before first frame |
|---|---|---|---|---|
| post-mount guardian and dreams wiring | 5 of 5 | 263 (231-316) | 31 | 5 of 5 |
| workspace agent provisioning | 4 of 5 | 130 (71-442) | 39 | 4 of 4 |
| speech-stack diagnostics | 4 of 5 | 129 (114-262) | 78 | 4 of 4 |
| Console archive-recovery import | 5 of 5 | 96 (91-158) | 62 | 3 of 5 |
| Textual layout and render (no product frame) | 5 of 5 | 46-116 | 47-78 | about half |

- **Guardian and dreams wiring** (`_wire_dreams_scheduler_integration`,
  `_wire_guardian_scheduler_integration`, end of `_post_mount_setup`): imports
  `Scheduling/services/dreams_projection.py` and `guardian_projection.py` and reads
  their settings. ADR-097 put them after `_ui_ready`. Both are gated inside on their
  `enabled` settings; the scheduler worker started just before them is gated on
  `execution_allowed(("db.scheduled_tasks",), ...)`. Nothing on the first frame waits
  for them. Recommendation: leave for now (31 ms of CPU; the rest is waiting), see
  "Moving post-ready work after the first frame" below.
- **Workspace agent provisioning** (`_deferred_wire_workspace_agent_provisioning`,
  0.2 s timer): `is_agent_backfill_complete()`, `list_workspaces()`, then
  `_wire_workspace_agent_provisioning()`, which builds the storage-admission evidence
  (file stats) and the MCP control plane's `permission_store`. Both are protections:
  storage admission decides whether a write is allowed, and the permission store is
  the per-tool Allow/Ask/Off layer an agent run consults. Moving them to a worker
  would need a readiness gate that every consumer waits on. Recommendation: leave;
  any change needs its own review of every consumer of the permission store.
- **Speech-stack diagnostics** (`_record_speech_stack_diagnostics`, 0.1 s timer):
  imports `Chat/console_voice_input.py`, runs `installed_local_providers()` (uncached
  `find_spec` scans) and `find_spec("webrtcvad")`, and persists one diagnostic
  event, all inside `try/except: pass`. It protects nothing and nothing waits for it.
  It is the one stretch that could move to a worker thread without a readiness
  question. Not done here: it falls before the first frame in 4 of 4 runs, and the
  experiment below shows the post-ready work as a whole delays the first frame by
  about 0.9 s after mount (through the Console recomposes that wait behind it), but
  this callback's share of that was not measured, and a 78 ms change is smaller than
  the run-to-run spread on this loaded machine. Recommendation: move it with its own
  A/B (see follow-ups).
- **Console archive-recovery import** (`ChatScreen._archive_recovery_view` from
  `_sync_native_console_chat_ui` in `_reconcile_console_after_attach`): a lazy
  first import of `UI/Console_Modules/archive_recovery.py` and
  `Chat/archive_recovery/runtime.py`, kept lazy for the ADR-097 boot census.
  Recommendation: leave; at most it could join the pre-import list, which starts
  after it runs.
- **Spike items that do not reproduce here**: `_build_local_skill_trust_service`
  (0.21-0.65 s in the spike) and the collections capture wiring (0.19-0.38 s) do not
  appear in any UI-thread callback of 30 ms or more in the 10 ordinary-start runs:
  on this path the trust service is built through `run_preparation_read`, off the
  UI loop, 1.1-2.1 s after the first frame.

### What actually gates the first frame: Console recomposes hold paints

Textual paints nothing while `App._batch_count` is above zero. The boot's own hold
ends 1.0-1.1 s before the first frame; after that, Console widgets recomposing
keep the count up until about 0.1 s before it. `Widget.recompose` runs inside
`self.batch()`, which holds the whole App's paints, and awaits the removal of the old
children and the mount of the new ones, so the hold lasts as long as the slowest
child's message pump takes to answer, and those pumps wait behind the busy UI loop
and the interpreter. In the traced runs (d2, d3, ab1-head-1, ab1-head-3):

- `ConsoleWorkspaceContextTray#console-workspace-context` recomposed 3-5 times
  during start; one recompose held paints from -1391 to -277 ms (removal of 6
  children 481 ms, mount of 4 buttons 395 ms);
- `ConsoleRunInspector#console-run-inspector-state` -467 to -133 ms;
- `ConsoleTranscriptEmptyPanel#console-transcript-empty-state` -455 to -284 ms.

The count reached zero 20-100 ms before the first frame in every traced run. This
is a design problem in how Console builds its first screen (several widgets rebuild
their children while the app is still starting, and each rebuild holds every paint),
not a slow function, and it is raised here for the owner before any change.

### Moving post-ready work after the first frame (measured, not adopted)

An uncommitted experiment ran everything after `_ui_ready` in `_post_mount_setup`
(scheduler start, dreams and guardian wiring, `_schedule_deferred_startup_work`, the
speech diagnostics timer) only after the first frame was painted with no paint hold.
Four runs each, alternating with head, machine at 29-79% CPU, median (range) in ms:

| action | head | post-ready work after the first frame |
|---|---|---|
| first screen mounted to first frame | 1528 (1269-1662) | 605 (389-1329) |
| first frame to settled frame | 249 (188-594) | 1216 (966-1909) |
| key typed at the first frame: echo | 160 (123-353) | 1123 (918-1698) |
| key typed at +0.5 s: echo | 25 (8-64) | 634 (426-1320) |
| key typed at +1.0 s: echo | 17 (8-61) | 171 (21-817) |
| key typed at +1.5 s: echo | 31 (7-202) | 176 (10-359) |
| keys typed at +2.0 s and later | 16-38 medians | 17-23 medians |

The first frame came about 0.9 s sooner after mount, which shows that this work does
delay the first frame. It did not go away: it ran right after the first frame, the
Console recomposes it set off then held paints for 371-1100 ms of the first 3 s
(head: 3-102 ms), and the first two keys waited 0.4-1.7 s instead of 8-353 ms. The
screen was finished (settled) no sooner. Not adopted: a first frame that does not
answer typing for a second is not a faster start, and the work it moves includes the
scheduler start (`execution_allowed` check) and the boot workers, whose effect on
anything a user does in that second was not reviewed. It is recorded here because it
measures how much of the mount-to-frame time this work accounts for.

### The screen pre-import's long holds

With a bytecode cache the pre-import thread's longest hold on the interpreter after
`_ui_ready` was 58-185 ms in every run (base 58-185, head 80-164, pre-import off
55-136 ms, where boot workers' file stats were the holders). The 0.86-0.93 s holds
the spike saw come from compiling source: the spike's worktree had no `__pycache__`,
and the agent shells on this machine set `PYTHONDONTWRITEBYTECODE=1`, which keeps it
that way. Without a bytecode cache
(one run, `b1-nocache-0`), the pre-import held the interpreter 1147.8 ms during the
Settings route (1865 ms wall, 1641 ms CPU), and keys typed then waited 1135 and
634 ms. Compiling `UI/Screens/settings_screen.py` (35,040 lines) is one 994 ms call;
`library_screen.py` (33,658 lines) 391 ms; `chat_screen.py` (24,656 lines) 230 ms.
One compile cannot be split by yielding between imports, so yielding would not
shorten these holds. Recommendation: leave the pre-import as it is for starts with a
bytecode cache. Python writes the cache on the first import when it can (pip also
writes it at install time; uv does not unless asked), so the case without one is the
first start after an install or upgrade, or every start where the cache cannot be
written or `PYTHONDONTWRITEBYTECODE=1` is set. For that case the options are
compiling the route modules in a child process before importing them, or splitting
`settings_screen.py`; neither was built or measured.

### Recommendations

1. Done here: the start-up DB-size update no longer holds the App's message pump.
2. Raise with the owner: the first frame waits for Console's start-up recomposes,
   which hold every paint until their children have unmounted and mounted. How long
   that takes depends on how busy the UI loop and the interpreter are; on this
   machine the post-ready work accounts for about 0.9 s of the mount-to-frame time,
   and moving that work later only moves the wait onto the first keys.
3. Follow-up: move `_record_speech_stack_diagnostics` to a worker thread, with an
   A/B on the first frame and the first keys.
4. Follow-up: the 120 s periodic DB-size update reaches the same await through
   `call_later(update_db_sizes)` (Textual's `MessagePump.on_callback` awaits the
   callback), so each run holds the App pump for as long as the stat thread takes:
   a few stat calls when the app is idle, longer while other threads keep the
   interpreter busy, as at start. Read, not measured.
5. Leave: workspace agent provisioning (protections), guardian/dreams wiring,
   archive-recovery import, the pre-import (with a bytecode cache).
6. Not adopted: running the post-ready work only after the first frame (measured
   above).

### Tests run (Windows private profile, `run_private.py`)

- `test_startup_db_size_update_leaves_the_app_message_pump_free`: red on dev
  `1f43e1a5a6` ("condition was not met within 3.0s", the test's wait before the
  review raised it to 10 s), green on this branch. After the rebase onto dev
  `4b2bd65944` (2026-12-17), with the timer pointed back at the async update, it
  fails at the App-callback wait: "condition was not met within 10.0s".
- Green on this branch: `Tests/Architecture/test_timer_path_static_update_inventory.py`
  (19), `Tests/Backup_Recovery/test_db_status_maintenance.py` (8),
  `Tests/Utils/test_db_status_manager.py` (10), `Tests/UI/test_app_startup_delegation.py`
  (11), `Tests/Performance/test_footer_token_timer_retired.py` (4),
  `Tests/Performance/test_boot_worker_census.py` (4),
  `Tests/Performance/test_app_startup_performance.py` (29),
  `Tests/App/test_app_lifecycle_events.py` (4), `Tests/UI/test_library_crit9_rail.py`
  (17), 5 of 6 in `Tests/Performance/test_ui_ready_module_census.py`, 13 of 15 in
  `Tests/UI/test_ui_responsiveness.py`, and `test_library_shell.py`'s
  `test_details_recomputes_db_sizes_on_open`.
- Red on dev too, with the same nodes: 15 of 21 in
  `Tests/UI/test_app_footer_shortcut_context.py` (`RecoveryRequired:
  raw_source_selection_changed` and missing footer nodes, the local profile trap),
  `test_console_interaction_helpers_load_only_on_first_use`, 24 nodes across
  `Tests/UI/test_library_crit10_notes_details.py` and
  `Tests/UI/test_library_honesty_accessibility.py` (per-node outcomes identical on
  both trees), and the two `test_ui_responsiveness.py` console-sync tests that hit
  the pytest timeout (`test_console_sync_records_worker_lifecycle`,
  `test_console_sync_records_finished_even_when_a_stage_raises`).
- `test_library_shell.py::test_library_graduation_late_restore_does_not_steal_newer_user_focus`
  hit the timeout inside a long run under load and passed alone on both trees.
- `Tests/Architecture -n 4`: on the final commit 60 failed and 1551 passed, the
  same 60 nodes that fail on dev `1f43e1a5a6` in this environment. An earlier
  commit failed two more, `test_module_size_ratchet.py` for `app.py` (+20 lines)
  and `app_startup.py` (+3); the method moved to `DBStatusManager` and both are
  back inside their budgets (`app.py` unchanged then, 4 lines shorter after the
  review fix; `app_startup.py` one line shorter). The affected-test set above was
  re-run on `89f4233e98`: 42 passed.
- Rebased onto dev `a687dcc72b` on 2026-12-14 and reviewed locally by a fresh reviewer
  agent (the PR comment lists each finding). After the review fixes, the affected set
  (now with the timer-census and size-ratchet files whole) ran on this branch: 278
  passed, and `test_db_status_maintenance.py::test_native_telemetry_intake_and_worker_lifetime[cancel]`
  failed once. Its child process stopped in `control_records._enrollment`, whose
  maintenance admission waits 0.1 s, before any DB-size code ran, while the machine was
  loaded (`test_timer_path_static_update_inventory.py::test_census_actually_finds_the_known_clock_roots`
  took 533 s in that run, which allowed 1500 s per test, and 78-101 s in the others).
  `test_db_status_maintenance.py` passed 3 of 3 times alone, and in both runs on PR
  4224's head.
- CI's light-tier smoke job runs every test file a PR edits. Two tests in
  `Tests/UI/test_ui_responsiveness.py`, a file this PR edits, hung there until the
  180 s timeout: `test_console_sync_records_worker_lifecycle` and
  `test_console_sync_records_finished_even_when_a_stage_raises`. They hang the same
  way on unchanged dev `042fd3b149`; no open dev-red PR covered them. Their screen is
  a `MagicMock`, and three dev changes broke it: FULL's presentation preparation now
  awaits the readiness projection's `warm()`, whose read is a worker the mock never
  runs (`3e618d7119`); the sync awaits the archived-chat recovery view's `sync()`
  (`dd8d60c9e8`); and the core-state push takes the real config locks, which the
  per-test sandbox refuses with `raw_source_selection_changed` (`876500fbcf`). Fixed in
  the test only: the stand-in reports its config as not disk-loaded, returns an
  awaitable recovery view, and both tests carry `bootstrap_profile`. After rebasing
  onto dev `042fd3b149`: that file 15 passed, in fixed and random order (also on dev
  itself, twice each); the DB-size, maintenance, start-up and lifecycle tests 38
  passed; `scripts/check_ui_pr_gate_census.py` passes.
- `ruff check tldw_chatbook --select F` (the CI gate) passes; plain `ruff check` on
  `app.py` reports 4 findings that dev has too.
- Preflight (`scripts/preflight.sh`): every check passes except Canvas Mermaid
  generated assets, which needs the pinned Python build (local 3.12.10).
- Not run: the rest of `Tests/UI/test_library_shell.py` (868 nodes) and the full suite.

### Not verified

- Every number comes from one Windows 10 machine. The main batch ran while other
  programs kept it at 29-79% CPU; the quiet-machine confirmation has only 3 runs
  per side. Nothing was run on Linux or macOS.
- The start without a bytecode cache was measured once (`b1-nocache-0`), not five
  times, and the after-first-frame experiment ran 4 rounds, not 5.
- The measured runs end with Ctrl+Q while the composer holds the typed keys; the app
  did not exit within the harness's 5 s and was killed. Start-up numbers are taken
  before that; shutdown was not part of this measurement.
- First visits to other screens were not re-measured: nothing here changes the
  pre-import or the routes.
- A quit within about 0.2 s of `_ui_ready` (the DB-size timer firing during
  shutdown) was not exercised; the new task is created on the App pump as the old
  inline await was, and shutdown cancels it with the other deferred startup tasks.
- A quit while the stat thread still runs, overlapping the first part of `on_unmount`,
  was traced in the code, not run.
- The hidden-host case from the ADR-385 spike was not re-measured with this change.
- The 120 s periodic DB-size update was not measured.
- AC #1 is left open: the start-up harness (ConPTY launch, terminal replay, in-process
  probe) is not in the repository and these notes give no path to it, so nobody else
  can repeat the tables above; the 2026-12-17 review could not re-run them. The
  criterion is met once the harness is committed or the owner accepts the tables as
  they stand.
- **Closed 2026-12-28.** The change landed in PR #4213 (merged 2026-12-18); the
  periodic-tick follow-up is draft PR #4224. AC #1: the owner asked for this task to be
  marked Done, which the note above names as the alternative to committing the
  harness, so the tables are accepted as they stand. The harness itself stays
  outside the repository and the tables cannot be re-run from it.
<!-- SECTION:NOTES:END -->
