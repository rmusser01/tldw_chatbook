---
id: TASK-47433
title: Run the start-up speech-stack diagnostic off the UI thread
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14T22:03:00Z'
labels:
  - performance
  - startup
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47318 (draft PR 4213) measured every UI-thread stretch after the first screen mounts on an ordinary start. One of them is the speech-stack diagnostic, which a 0.1 s timer runs on the App's message pump just past readiness: it imports the voice-input module, scans for local speech-to-text packages and webrtcvad, and writes one persistent diagnostic line. It held the UI thread 129 ms median (114-262 ms), before the first frame in 4 of 4 runs. Nothing waits for that line and it guards nothing, so it can run on a worker thread without a readiness question. The same study found that moving post-ready work later can just move the wait onto the first keys, so the move is kept only if an A/B on the first frame and the first keys shows it helps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The start-up speech-stack diagnostic no longer holds the App's message pump: with its resolver held, an App callback still runs; the pinning test fails on the unchanged code
- [ ] #2 The diagnostic records the same line with the same fields as before (healthy, fallback and degraded cases)
- [ ] #3 Quitting while the diagnostic runs neither records its line after quit began nor waits for its thread beyond a short bound
- [x] #4 A private-profile A/B of the real app, at least 5 alternating runs per side on a quiet machine, reports launch to first frame and the wait and echo of a key typed at the first frame, before and after
- [x] #5 The change is kept only if it helps without moving the cost onto the first keys; the findings, with per-action wall-clock times first and a not-verified list, are in the Implementation Notes
<!-- AC:END -->

## Implementation Plan

1. Read the diagnostic's whole path: the voice-input resolver and what it reads, `persist_event` and its handlers, the app's deferred-task drain at shutdown, the boot-worker and UI-ready censuses.
2. Move the body to a new module (app.py is at its size budget) and run it with `asyncio.to_thread` from a task in the app's deferred start-up tasks; a cancel stops it and waits briefly.
3. Pin it: a test that fails on the old code (an App callback runs while the resolver is held), a quit-while-held test, and the existing healthy/fallback/degraded tests.
4. A/B on the real app in private-profile starts: dev vs dev + change, and PR 4213 vs PR 4213 + change, at least 5 alternating runs per side on a quiet machine; first frame, and the wait and echo of a key typed at the first frame.
5. Keep the change only where it helps without moving wait onto the keys.

## Implementation Notes

**Closed 2026-12-14 as not kept (owner's decision).** The worker-thread change was measured and not kept. On top of PR 4213, over 10 alternating runs per side, the first frame and the first key had equal medians (mount -> first frame 550 vs 558 ms, first-key echo 51 vs 49 ms). The worker's `find_spec` scans held CPython's global import lock, and start-up imports on the UI thread waited on it for 5-35 ms in every run. On dev alone the change made the key typed at the first frame slower. AC 1-3 describe that change and held on its commit (`edbda288bb`); they stay unticked because it does not land. The two untested options below are followed up under a new task.

**Result: not kept.** Moving the diagnostic to a worker thread took about 45 ms off the UI thread, but neither the first frame nor the first key arrived sooner on top of PR 4213. On dev alone, the key typed at the first frame waited longer. This branch therefore carries only these findings and a lesson update. The code change is commit `edbda288bb` in this PR's history from before the findings-only force-push, with its tests.

### Per-action wall-clock times

Private-profile starts of the real app in a pseudo-terminal on Windows 10 (20 logical cores), with no speech packages installed. A key was typed at the first frame and another 0.5 s later. Times are in ms, median (min-max, n). "Wait" is from Textual's input thread making the Key event to the App's message pump starting on it; "echo" is from writing the key to the screen showing it. Runs alternated, and each waited for three 5-second samples of whole-machine CPU under 35%. Load could still rise during a run, so "quiet" below means machine CPU at or under 25% while the run ran.

**Primary pair, on top of PR 4213** (before = dev + 4213's product change, after = that + this change; 10 runs per side):

| action | before, all | after, all | before, quiet | after, quiet |
|---|---|---|---|---|
| launch -> first frame | 7024 (6306-10590, 10) | 7034 (6026-8704, 10) | 6435 (6306-7071, 5) | 6396 (6026-8704, 7) |
| first screen mounted -> first frame | 550 (494-938, 10) | 558 (473-878, 10) | 533 (494-594, 5) | 542 (473-878, 7) |
| key typed at the first frame: wait | 1 (0-36, 10) | 1 (0-16, 10) | 0 (0-1, 5) | 1 (0-4, 7) |
| key typed at the first frame: echo | 51 (37-123, 10) | 49 (35-114, 10) | 43 (38-55, 5) | 50 (45-88, 7) |
| key typed 0.5 s later: echo | 11 (6-33, 10) | 8 (5-17, 10) | 7 (6-15, 5) | 8 (7-15, 7) |
| speech diagnostic on the UI thread | 52 (42-82, 10) | 7 (3-12, 10) | 51 (42-52, 5) | 10 (4-12, 7) |
| speech diagnostic on its worker thread | - | 89 (54-124, 10) | - | 89 (54-124, 7) |

**Secondary pair, on dev alone** (5 runs per side, machine CPU 7-20%):

| action | dev | dev + change |
|---|---|---|
| launch -> first frame | 6426 (6203-9484) | 6352 (6131-7311) |
| first screen mounted -> first frame | 551 (532-1066) | 506 (478-579) |
| key typed at the first frame: wait | 273 (185-538) | 388 (359-623) |
| key typed at the first frame: echo | 347 (234-644) | 460 (403-734) |
| key typed 0.5 s later: echo | 6 (5-154) | 20 (6-240) |
| first frame -> settled frame | 367 (246-655) | 476 (422-742) |
| speech diagnostic on the UI thread | 49 (45-63) | 4 (4-6) |

Keys typed from +1.0 to +9.5 s echoed in 6 ms (median, n = 90 per condition) in the first 20-run batch, with and without the change.

### Why

**No gain on top of PR 4213.** While the worker ran (54-124 ms), the UI thread was not idle: start-up callbacks of 30 ms or more filled that whole window in every run with the change. In all 10 of those runs, the UI thread waited 5-35 ms (1-7 samples at 5 ms) for CPython's global import lock. The worker held it in `local_stt_providers.module_installed`: `find_spec` takes that lock around each finder call, and every absent package scans every `sys.path` entry. The 10 runs without the change show no such waits. The freed UI-thread time did not show up as a sooner first frame or first key.

**Slower first key on dev alone.** On dev, the key typed at the first frame waits for the DB-size update, which holds the App pump while its executor collect runs. That collect spends 0.4-0.6 s of wall time, at 0-47 ms of CPU, waiting for the config lock. A 5 ms sampler on the collect thread put 58-78 of its 67-87 samples in `config_participants.operation`, waiting for the settings-rebuild/config-file lock. The lock owners, read from the RLock's `owner=`, were a convoy of start-up executor readers, each resolving a path under the lock: the scheduler's emergency-stop path, tool-cost path, hook permissions, the Console readiness projection, the collections-capture DB path.

With the diagnostic off the pump, the update started about 60 ms sooner and the key arrived about 40 ms sooner. The collect's median end came about 90 ms later, so the key waited about 125 ms longer. PR 4213 takes the update off the pump, so there the key never waits on it.

### What was built and checked (on the code commit, not landing)

- `app_speech_diagnostics.py`: the same body, run with `asyncio.to_thread` from a task in the app's deferred start-up tasks. A cancel sets a stop flag, so nothing is recorded once quit has begun, and the task waits for the thread at most 1 s.
- Tests: an App callback posted while the resolver is held runs before it returns. That test failed on the old code ("an App callback posted while the resolver was held ran only after it returned"). Also: quitting while held records nothing and exits within its bound, and the healthy, fallback and degraded lines are unchanged.
- On the branch rebased onto PR 4213, these passed: ruff; the size-ratchet and patch-target tests (223); and 70 of 71 tests across the lifecycle, boot-worker census, UI-ready census, stagger-policy, start-up hygiene and speech-maintenance files. The one failure, `test_console_interaction_helpers_load_only_on_first_use` with `recovery_scope_uncertain` in its child process, also fails on clean dev on that machine. Preflight failed only its Canvas Mermaid check, also a known local failure.
- AC 1-3 held on that commit, but the change is not kept, so they are left unticked.

### Batches

- The 20-run four-way A/B (dev, dev + change, 4213, 4213 + change; 5 rounds), then two more rounds for the 4213 pair (3 and 2).
- A 4-run diagnostic batch that sampled the DB-size collect thread and the config-lock owners (not part of the A/B).
- Discarded: one batch where another session's test run took the machine to 74% CPU (one run started at 48% after its quiet wait ran out), and one where the harness venv lost a package and no app ran.

### Tools that exist only on the measuring machine

These are not in the repo: a pty launcher that replays the terminal to find the first frame and each key's echo; a `sitecustomize` probe on PYTHONPATH that records UI-loop callbacks of 30 ms or more, GIL stalls, key arrival and pump start, and the speech and DB-size spans; a variant that samples the DB-size collect thread and names config-lock owners; batch, table and pooling scripts. The description above is enough to rebuild the measurement.

### Not verified

- macOS and Linux: the resolver has a darwin-only branch, and `find_spec` costs differ.
- A venv with speech packages installed. The measuring venv has none of onnx_asr, parakeet_mlx, faster_whisper, torch, transformers, nemo or webrtcvad, so the line records `degraded`. Installed packages stop the scan early.
- Why the DB-size collect ends later with the change on dev. Hypothesis: more start-up readers join the config-lock convoy at the same moment.
- Two untested options, not claims: running the diagnostic later, past the start-up import burst (nothing waits for its line), or a cheaper package probe. Either would need the same A/B, first keys included. Both were then measured under TASK-47434; neither was kept.
- Quitting during the diagnostic in the real app: only the Pilot test covered it.
