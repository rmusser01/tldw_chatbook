---
id: TASK-47460
title: Measure whether config-lock contention delays anything a user sees
status: Done
assignee: []
created_date: '2026-12-14T22:30:00Z'
updated_date: '2026-12-28 13:59'
labels:
  - performance
  - responsiveness
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47377 found that, under machine load, a DB-size stat tick takes from 10 ms to 14 s, mostly waiting for the two config locks, `_settings_rebuild_lock` and `_config_file_lock`, that `Backup_Recovery/config_participants.py` `operation()` takes around every guarded config read. Its stat thread waited up to 1.0 s for them before that task's change, and up to 14.3 s after. Meanwhile other worker threads hold them: Console's readiness projection, the scheduler heartbeat, the emergency-stop path and the user-data-dir stamp check. Nobody measured what those waits cost anything other than the stat worker. This task measures who holds the two locks, for how long, and who waits for them, idle and while a reply streams, on a quiet and a loaded machine, and ties each wait to what a user sees. Nothing changes unless a user-visible delay is measured.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A private-profile run of the real app records every hold of and wait for the two config locks (holder, where it took the lock, hold time, waiter, wait time), idle and while a reply streams from a stand-in provider, with the app's CPUs quiet and shared with busy loops
- [x] #2 Each wait is tied to the user action it can delay, or marked as background work: Console readiness, sending a message (Enter to provider request), time to first streamed word, opening Settings, key echo
- [x] #3 The findings open with wall-clock time per action and list what was not verified
- [x] #4 If a user-visible delay is measured, the design question goes to the owner before any change; otherwise no product code changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the testing-evidence and live-verification lessons and the TASK-47377 hand-over; reuse its ConPTY harness and probe.
2. Add to the probe a recording proxy over `config._SETTINGS_REBUILD_LOCK` and `config._CONFIG_FILE_LOCK`: the same underlying RLock, recording per outermost hold the holder thread, an interned stack, the wait (all timed attempts of one `operation` loop as one wait) with whoever held the lock when it began, the hold's wall and CPU time, and each refused non-blocking probe.
3. Drive one launch per run: idle typing, a Settings round trip, a send, typing while the reply streams, a Settings round trip while it streams. Pin the app to four P-core CPUs, with and without two busy loops per CPU.
4. Run current dev (DB-size tick every 120 s) and PR 4224's head (tick off the App pump, every 6 s to add contention), alternating, three rounds each.
5. Attribute each wait to the action it falls in, write the findings per action, and raise any user-visible delay with the owner before changing code.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Answer: no, except while the DB-size update runs on the App's message pump: at start-up on dev before PR 4213, and at each 120 s tick on dev until PR 4224.** Waiting for the config locks adds 0-17 ms to a send on a quiet machine, at most 1.6% of Enter -> provider request, and nothing to opening Settings or to key echo. On a busy or overloaded machine it adds at most 228 ms, and never more than 4.3% of a send.

The exception works like this: a key typed while the DB-size update holds the App's message pump waits behind it, and that update waits for the config locks. Other tasks measured it: TASK-47433 at start-up, and TASK-47377 at the tick. Both are in the last two rows of the table and in the section after it. No product code changed.

### Wall-clock time per action

The figures below are medians, with the range in brackets. Runs are grouped by the CPU each one actually saw:

- **Quiet:** machine CPU median 11-18%. 5 runs, 17 sends.
- **Busy:** machine CPU 31-59%, mostly the owner's other programs. 7 runs, 11 sends.
- **Busy loops:** two busy loops on each of the app's four pinned CPUs, so those CPUs ran at 100%. 4 runs, 12 sends.
- **Overloaded:** machine CPU 92%, mostly other programs. 1 run, 5 sends.

Machine CPU is whole-machine (20 logical CPUs) and includes the app's own share: about 1.5-3 points, its CPU time averaged over each run. The last two rows come from other tasks' runs, not these.

| action | quiet | busy | busy loops | overloaded | config-lock wait inside it |
|---|---|---|---|---|---|
| Send: Enter -> provider request, ms | 566 (387-1,394) | 1,410 (404-3,237) | 2,102 (443-7,491) | 5,023 (1,819-12,621) | **Quiet:** none in 11 of 17 sends; 3.7-17 ms in 6 (at most 1.6%). **Busy:** 6-60 ms in 8 of 11 (at most 1.9%). **Busy loops:** 6-228 ms in 7 of 12 (at most 4.3%). **Overloaded:** 28-189 ms in 4 of 5 (at most 2.8%). The holder was a Console readiness read in 30 of 34 attributed waits; the others were the tool-cost path (3) and the DB-size stat (1). 8 more waits had no recorded holder. |
| Send: Enter -> first reply word on screen, ms | 940 (697-1,745) | 1,754 (724-3,483) | 2,663 (1,122-8,020) | 6,023 (2,558-16,153) | In each run's long send, the part from the provider's first chunk to the word on screen (305 / 329 / 607 / 1,000 ms, n 5 / 7 / 4 / 1) had no config-lock wait in it, in all 17 runs. |
| F4 -> Settings drawn, idle / while streaming, ms | 256 / 158 | 507 / 365 | 999 / 766 | 1,099 / 6,011 | 0 in all 34 navigations |
| Ctrl+2 -> Console drawn, idle / while streaming, ms | 100 / 127 | 137 / 331 | 387 / 527 | 443 / 7,805 | 0 in all 34 navigations |
| Key echo median, idle / while streaming, ms | 11 / 13 | 20 / 31 | 25 / 129 | 286 / 430 | The UI thread does not wait for a config lock when it handles a key. It holds one for 154-464 ms per run while a reply streams (group medians 154-291 ms), and 5-18 ms while idle. Those holds are at most 4 ms (quiet) to 58 ms (busy loops), plus one 211 ms `stat` of config.toml on a busy machine. |
| Key echo p95, idle / while streaming, ms | 24 / 72 | 49 / 182 | 283 / 1,089 | 5,608 / 4,502 | - |
| Console readiness and provider status | within 55 ms of the first frame | within 55 ms of the first frame | within 55 ms of the first frame | within 55 ms of the first frame | "Provider: llama.cpp" and the model showed within 55 ms of the first frame in all 17 runs. Readiness reads waited up to 346 / 936 / 728 / 2,840 ms, start-up reads included. In at least three of the five quiet runs, the longest wait was a read before the first frame. A read with no earlier value has nothing to serve: `ConsoleReadinessConfigProjection.run` defers it. The longest quiet wait known to fall after the first frame is 147 ms (a read at +37 ms). The busy 936 ms (+1.3 s) and the overloaded 2,840 ms (while streaming) came after the first frame; the busy-loops 728 ms cannot be placed from the summaries. After the first frame the previous value is served while a re-read waits, so nothing on screen changed. |
| First key typed at the first frame: wait / echo, ms (TASK-47433's runs, gated on machine CPU under 35%) | dev before PR 4213: 273 (185-538) / 347 (234-644); on top of PR 4213: 1 / 51 | - | - | - | On dev before PR 4213 the key waited behind the start-up DB-size update on the App's message pump. That update's collect spent most of its 0.4-0.6 s waiting for the config locks (58-78 of its 67-87 samples). |
| Key typed during a periodic DB-size tick: wait, ms (TASK-47377's runs on PR 4213's head, tick on the App's message pump) | runs under 40% CPU, streaming: 22 (p90 270, max 349); idle: 9 (max 50) | all loads (CPU 18-85%, under-40% runs included), streaming: 144 (p90 529, max 995); idle: 41 (p90 180, max 324) | - | at the real 120 s interval, about 90% CPU: one tick held the pump 461 ms; keys typed during it waited up to 458 ms | Across all loads, the ticks that held the pump 50 ms or more (32 of 75 streaming, 15 of 75 idle) held it 51-1,043 ms. The stat thread's wait for the config locks is part of that hold: up to 1.0 s on that tree (not split out per tick there). The quiet and busy columns used a 6 s interval set by that task's probe; the overloaded column used the real 120 s. |

### The exception: the DB-size update on the App's message pump

While the DB-size update runs on the App's message pump, the pump awaits its stat thread, and that thread waits for the config locks. A key typed then waits too. These runs typed no key during the start-up update and did not tie keys to the tick; two other tasks measured both.

- **At start-up (TASK-47433, PR 4228).**
  - On dev before PR 4213, the start-up update ran on the pump (`app_startup.py`, `set_timer(db_size_delay, self.update_db_sizes)`). A key typed at the first frame waited a median of 273 ms (185-538) and showed in 347 ms (234-644).
  - The update's collect spent most of its 0.4-0.6 s waiting for the config locks: 58-78 of its 67-87 samples were in `operation`. A convoy of start-up readers held the locks, each resolving a path under them.
  - On top of PR 4213 the same key waited 1 ms and showed in 51 ms. PR 4213 took the start-up update off the pump and merged on 2026-12-18.
- **What these runs saw at start-up.** Typing began 30 s after the first frame, so no key met that wait. The stat thread's start-up wait for the config locks was recorded, though. In the dev runs (update on the pump) it totalled per run:
  - quiet: 441 and 348 ms;
  - busy: 399, 725 and 1,941 ms;
  - busy loops: 17, 39 and 289 ms;
  - overloaded: 1,453 ms.

  On a busy or overloaded machine it reached 0.7-1.9 s in three of four runs; with busy loops on the app's CPUs it was 17-289 ms.
- **At the periodic tick (TASK-47377, PR 4224, still open).** Every 120 s, dev runs `lambda: self.app.call_later(self.update_db_sizes)` on the pump (`Utils/db_status_manager.py`, still so on dev `fa318394fb`). TASK-47377 measured it on PR 4213's head, mostly with a 6 s interval set by its probe (see the table's last row):
  - across all loads, the ticks that held the pump 50 ms or more (32 of 75 streaming, 15 of 75 idle) held it 51-1,043 ms;
  - its stat thread waited up to 1.0 s for the config locks;
  - at the real 120 s interval at about 90% CPU, one tick held the pump 461 ms and keys typed during it waited up to 458 ms.

  In these runs each dev run caught one tick, and its collect took 10.5-140 ms. Its lock wait was 8.5 ms in one run and 0 in seven. It was not recorded in the ninth (the overloaded run), whose tick fell between the short sends, outside both measured windows; its whole collect took 42 ms. Keys were not tied to the tick here.
- **What the answer covers.** Sends, navigation, and typing after start-up outside the tick, on the two trees measured:
  - dev `a687dcc72b` (2026-12-14), where both the start-up update and the tick ran on the pump;
  - PR 4224's head of that day, `9cafb68262`, which took both off it.

  PR 4224 has since been rebased, and `9cafb68262` is not an ancestor of its current head. Current dev (with PR 4213, without PR 4224) was not re-measured.

### Where the lock time goes: holding, not waiting

- **The send's own work inside `operation()`.** The send itself holds the locks for 197 ms per send on a quiet machine (85-492) and 309 ms on a busy one (97-911), a fifth to a third of Enter -> request.
  - Most of that time is two `locked_hooks_config_snapshot` reads under the config write lock. The first is the received dispatch's authority read. The second is, by the code path, the final pre-dispatch hook admission; the probe stacks that would show which admission it was are gone. Together they take a median of 119 ms on a quiet machine and 246 ms on a busy one, up to 710 ms.
  - Guarded path getters (sensitive paths, DB paths) add 46 / 57 ms.
  - This is the send waiting for its own reads, not for another thread.
- **Readiness reads hold the locks longest.** The longest readiness hold per run was 0.2-2.4 s; the median of those per-run maxima was 0.7 s on a quiet machine and 1.3 s on a busy one. That time is mostly off-CPU: 9-22% of it was on the thread's CPU in the three runs checked. What was seen during these holds:
  - a start-up gen-2 garbage collection of 872 ms;
  - Windows file-security calls in storage admission (`windows_files._Native.info` / `.security`);
  - CPU scheduling on a loaded machine.

  Holds were about two to four times longer on a busy machine than on a quiet one.
- **The DB-size stat after PR 4224:** it collects every 6 s in these runs. That is a stress setting, set by the probe through `SUPROBE_DBSIZE_INTERVAL`, not the 120 s default.
  - Each of its holds took a median of 5-16 ms, up to 1.0 s, and a whole collect took up to 2.5 s on a busy machine.
  - In the PR runs, the UI thread's probes were refused because of it 29 times: 28 Console syncs and 1 skill-discovery probe. The dev runs, at the real interval, had 2 such refusals.
  - One send waited 5.7 ms for it.
  - At the real 120 s interval it is 20 times rarer.

### UI thread

- **Blocking waits.** The UI thread blocked on a config lock 3 times in 17 runs: 1.7, 5.7 and 8.5 ms. Two of these are `ConsoleChatController._global_context_policy_overrides` -> `read_global_context_policy_overrides`, which runs `operation()` with a blocking acquire on the UI thread during a send whenever its memo misses. They waited behind a readiness read and behind the DB-size stat. The worst case would be the holder's whole hold, and readiness holds reached 2.4 s; the measured worst was 8.5 ms.
- **Refusals and replays.** The UI thread's non-blocking probes were refused 0 times while idle, and a median of 3-5 times (up to 21) while a reply streamed; 20 times in the overloaded run. A refused Console-sync probe hands a whole Console sync to a replay. 14 of the 93 idle and streaming refusals were skill-discovery probes instead, 13 of them in the overloaded run.
  - probe6 timed each replay's UI-thread steps across its awaits. A replay took 14 ms on a quiet machine (max 30), 21 ms under busy loops (max 100) and 44 ms when overloaded (max 258).
  - Per run that is 73-287 ms over about 130 s. The poll-driven full syncs over the same window took 4.7-8.2 s. In the overloaded run replays took 1.5 s, 17% of the poll's time.
  - Keys typed while a replay ran:
    - 1 on a quiet machine (5 ms wait);
    - 3 under busy loops (31 ms or less);
    - 162 in the overloaded run (App wait median 553 ms, max 5,575 ms). That run's key rows are unreliable (16 more keys handled than made), but its key echo times point the same way (median 286 / 430 ms, p95 up to 5,608 ms).
  - The refused core-state push (`_sync_console_chat_core_state`) does three things:
    - it pushes the workspace and provider selection into the native Console services;
    - it refreshes the `[console] agent_runtime` gate;
    - it refreshes the agent bridge.

    A send makes its own push, so the deferral shows only if one of those changed in that window.
- **Start-up.** There were 2-32 refusals per start, and the refreshes they deferred ran up to 6.7 s late. Even so, the provider status was on screen within 55 ms of the first frame in all 17 runs, and the composer within 161 ms in the 3 runs checked. From launch to the start of typing (about 30 s after the first frame), the UI thread also ran 43-47 guarded operations, 242-4,034 ms per run, with no blocking waits. No key was typed during start-up in these runs. The start-up exception comes from TASK-47433's runs (see the exception section above).

### Design questions for the owner (nothing changed)

1. **Two hooks-config reads per send.**
   - **The cost.** Each send reads the hooks config twice under the config write lock, about 119 ms on a quiet machine and 246 ms on a busy one, roughly a fifth of Enter -> request.
   - **What is already shared.** The received dispatch's `HookPermissions.authority_read()` already answers the submission's hook admission (ADR-230 decision 3): `console_received_dispatch.py` passes it as `_hook_read`, and `submission_hook_admission` returns it without reading again while `attempt_read_current` holds.
   - **The read that is left.** By the code path, the second read is the final pre-dispatch admission: `ConsoleChatController.hook_admission_reason()` in `resume_durable_postcommit`, after the turn's durable commit and before the provider call, which reaches `authority_read()` through `console_automatic_submission.hook_admission_reason`. That read is fresh on purpose. `HookAuthorityRead`, `attempt_read_current` and `submission_hook_admission` all say so, because only a fresh read sees a consent change made by another process before dispatch. Which admission the runs recorded is inferred from the code; the probe stacks are gone.
   - **The question.** Is part of 119-246 ms per send worth revisiting that deliberate fresh gate? Doing so would weaken a permission check, so this is recorded, not proposed. Whether to keep the question at all is the owner's call.
2. **A blocking acquire on the UI thread.** `read_global_context_policy_overrides` takes the locks with a blocking acquire on the UI thread when its memo misses. Measured harm is 8.5 ms at most, so this is recorded rather than recommended.

### Not verified

- **Machine load.** No run had a fully quiet machine: the owner's programs were running throughout, and the quiet gate gave up after its wait. Each run's machine CPU median, by group:
  - quiet: 11.1, 12.2, 13.2, 13.9 and 17.7%;
  - busy: 31.1, 33.9, 35.2, 45.9, 54.1, 55.5 and 59.2%;
  - busy loops: 44.0, 49.7, 54.8 and 55.3%;
  - overloaded: 91.9%.
- **The overloaded group is one run,** and its key rows are unreliable: 1,824 keys were handled for 1,808 made.
- **Paths not exercised:**
  - a provider or model switch while a worker holds the locks (the deferred core push);
  - a provider status change, such as a key added, while a readiness read waits;
  - an unparseable config.toml (TASK-39145's replay episodes);
  - configured hooks;
  - a real profile with large databases;
  - hosted providers.

  Only a fresh private profile and the llama.cpp stand-in were used.
- **DB-size interval.** PR 4224's runs used a 6 s DB-size interval, a stress setting set by the probe (`SUPROBE_DBSIZE_INTERVAL`), not by a config setting. Dev used the real 120 s.
- **Windows only.** Storage admission's file-security calls are Windows-specific.
- **Typing.** Keys were x and Backspace alternating every 50 ms, not natural typing.
- **Keys at start-up.** Typing began 30 s after the first frame in all 17 runs, so no key met the start-up lock waits. TASK-47433 measured that case.
- **Probe overhead was not measured:**
  - the Python proxy on every acquire and release;
  - the timed wrapper on every full Console sync;
  - Windows `thread_time`'s 15.6 ms granularity, which makes the CPU shares coarse.
- **Not profiled:** why a hooks-config snapshot costs 31-710 ms (TOML parse, disk or file lock).

### How it was measured (deviations from the plan)

The plan said dev and PR 4224 alternating, three rounds each. What ran:

- **Batch b1:** 3 rounds of 4 conditions (dev, PR 4224, each with and without busy loops), one send per run. 10 of 12 runs completed:
  - one hit no first frame within 240 s at 100% machine CPU;
  - one lost its harness `pyte` package to a temp-folder cleanup.
- **Batch b2:** 2 rounds of 3 conditions, with four short sends before the long one. These runs used probe6, which adds full-sync timing by trigger.
- **A pilot.**

Busy loops were skipped when the machine was already at 80% or more. Three b1 runs went without busy loops. In two of them, the check read the second right after the warm-up quit, which read high (95.9 and 87.5%). The third came after the check was fixed to take the lowest of three 1 s samples: the machine read 99.7% just before it, although the run itself then had a median machine CPU of 55.5%. All three are counted under the load they actually had.

### Picking this up (state on 2026-12-28)

- **Done.** The measurement this task asked for is finished; the findings are above. The owner marked the task Done on 2026-12-28. This branch does not depend on PR 4213 or PR 4224. The two trees measured were dev `a687dcc72b` and PR 4224's head of 2026-12-14, `9cafb68262`; nothing here needs PR 4224 merged. PR 4213 merged on 2026-12-18, and this branch was rebased onto dev on 2026-12-28.
- **Left.**
  - The owner's answers to the two design questions above.
  - Optional runs for the not-verified items. The most useful three:
    - a provider or model switch while a worker holds the locks;
    - configured hooks, which make the two hooks-config reads per send matter more;
    - a run on Linux.
- **Kept only on the owner's desktop machine** (a local session notes folder), not in this repository:
  - **probe4**, a `sitecustomize.py` loaded through `PYTHONPATH` in the app process. It replaces `config._SETTINGS_REBUILD_LOCK` and `config._CONFIG_FILE_LOCK` with a recording proxy over the same RLock, so exclusion and reentry are unchanged. Per outermost hold it logs the thread, an interned stack, the wait (with the holder when the wait began), the hold, and the thread's CPU; it also logs every refused non-blocking probe.
  - **probe5**, which adds who asked for each whole Console replay and each coalesced control-bar sync.
  - **probe6**, which adds every `ChatScreen._sync_native_console_chat_ui` run with its trigger and the UI-thread time of its steps.
  - **The run drivers.** Each launches the app in a fresh private profile under ConPTY (pywinpty, replayed with pyte), with a stand-in OpenAI-compatible llama.cpp server on loopback. They pin the app to four P-core CPUs and add optional busy loops, then type, open Settings and send.
  - **A batch runner**, **the per-run analysis and table scripts**, and **small per-question scripts** (send timeline, screen diff at a deferred refresh, first-show times, UI-thread lock sites).
  - **`findings.md`**, which holds the full per-load and per-batch tables, beyond the summary here.
  - **`HANDOVER.md`**, which covers the tools and the traps met.
  - **The per-run summaries for all 17 runs.** The raw probe logs were in a temp folder and are gone.

  Rebuilding the probe needs only the description above. The numbers in these notes are the record.

Files changed in the repo: this task file; one lesson, as a rule in `backlog/docs/lessons-live-verification.md` and its incident in `backlog/docs/lessons-archive/lessons-live-verification-archive.md`.
<!-- SECTION:NOTES:END -->
