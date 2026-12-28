---
id: TASK-47434
title: Run the start-up speech-stack diagnostic later or with a cheaper package check
status: Done
assignee:
  - '@claude'
created_date: '2026-12-15T03:46:00Z'
labels:
  - performance
  - startup
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47433 moved the start-up speech-stack diagnostic to a worker thread and did not keep it: on top of PR 4213 the first frame and the first key did not come sooner: other start-up callbacks filled the freed UI-thread time, and the worker's package scans held the interpreter's import lock, which start-up imports on the UI thread waited on for 5-35 ms a run. The owner asked to try the two options that task named but did not test: running the diagnostic after the start-up imports finish, and a cheaper package check. Either is kept only if it measurably moves the first frame or the first key and weakens nothing the diagnostic checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 What the diagnostic checks is written down before any change, and each variant records the same line with the same fields in the healthy, fallback and degraded cases
- [x] #2 A private-profile A/B of the real app on top of PR 4213's head, at least 5 alternating runs per side on a quiet machine with the CPU each run saw, reports launch and mount to first frame and the wait and echo of keys typed at the first frame and later, for each variant against the unchanged diagnostic
- [x] #3 A variant is kept only if it measurably moves the first frame or the first key without slowing later keys or weakening what the diagnostic checks; a kept variant is pinned by a test that fails before it
- [x] #4 The findings, per-action wall-clock times first, with run counts, machine load and a not-verified list, are in the Implementation Notes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write down what the diagnostic checks, from the code, before changing how it checks:
   - `TldwCli._record_speech_stack_diagnostics` imports `Chat/console_voice_input.py` and calls `resolve()`. That function calls `installed_local_providers()` (`Utils/local_stt_providers.py`), which walks the providers in declaration order and looks up each one's required modules with `find_spec`, stopping at its first missing module. Two providers are Apple-only and are skipped elsewhere before any lookup. `qwen2audio` needs `torch` and then `transformers`, so `transformers` is not looked up when `torch` is absent. `parakeet` and `canary` both need `nemo`, which is looked up once for each of them. With nothing installed on Windows that makes five lookups: `onnx_asr`, `faster_whisper`, `torch`, `nemo`, `nemo`. If nothing is installed, the effective config is None. Otherwise the configured provider (`transcription.default_provider`, then `STT_settings.default_stt_provider`) is used when installed, and the first installed provider when not.
   - It then checks `find_spec("webrtcvad")`.
   - It records one `dictation/speech_stack_available` line with `status` (`ok`, `degraded` without webrtcvad, `fallback` / `degraded-fallback` when the configured provider was substituted), `provider` (`none` when nothing is installed), `model` (`provider-default` when unset), and `configured_provider` on substitution. The level is WARNING on substitution and INFO otherwise.
   - Nothing waits for the line and it gates nothing.
2. Split its cost on top of PR 4213's head, with a probe on the import, each package lookup and the resolver.
3. Variant A, later: on the same UI-thread timer, re-arm every 0.25 s while the whole-registry pre-import pass (screen routes, then the Console's first-send modules, which include `console_voice_input`) is pending or running, or input arrived in the last 0.15 s. Run after 30 s regardless. Same body.
4. Variant B, cheaper check: the resolver stops at the first installed provider and looks up a shared module once. The provider choice is checked to be identical to the old one for every installed set, platform and configured value.
5. Run a private-profile A/B of the real app with the three trees alternating, quiet-gated, recording the CPU each run saw and the recorded line on every side.
6. Keep a variant only if it moves the first frame or the first key without slowing later keys or narrowing what is recorded. Otherwise record the result and keep no code.
<!-- SECTION:PLAN:END -->

## Implementation Notes

### Per-action wall-clock (ms, median (min-max, n))

Private-profile starts of the real app in a pseudo-terminal on Windows 10 (20 logical cores), with no speech packages installed. A key was typed at the first frame, then every 0.5 s to +9.5 s. "Wait" runs from Textual's input thread making the Key event to the App's message pump starting on it; "echo" runs from writing the key to the screen showing it. Runs alternated between the trees: all three in the first two batches, base and A in the third. Each run waited for three 5-second samples of whole-machine CPU under the gate (35% for the first batch, 25% after); two third-batch runs still ran loaded (see Measurement). "Quiet" below means machine CPU at or under 25% while the run ran.

All runs (base 13, A 13, B 10):

| action | base (PR 4213) | A: after start-up imports | B: cheaper check |
|---|---|---|---|
| launch -> first frame | 7737 (6804-23235) | 7473 (6692-14288) | 8737 (6909-13476) |
| first screen mounted -> first frame | 632 (529-2552) | 559 (501-2728) | 659 (612-2202) |
| first frame -> settled frame | 352 (166-488) | 373 (130-837) | 308 (224-513) |
| key typed at the first frame: wait | 1 (0-33) | 0 (0-27) | 0 (0-19) |
| key typed at the first frame: echo | 60 (39-153) | 53 (38-127) | 55 (37-174) |
| key typed at +0.5 s: echo | 15 (6-102) | 16 (6-76) | 17 (7-62) |
| keys typed at +1.0 to +9.5 s: echo (pooled) | 8 (5-276, 234 keys) | 7 (4-78, 234 keys) | 8 (4-268, 180 keys) |
| worst of those echoes, per run | 36 (10-276) | 35 (10-78) | 41 (22-268) |
| speech diagnostic body on the UI thread | 57 (48-124) | 4 (3-8) | 51 (30-117) |
| package lookups in it: count, summed wall | 5, 32 (22-61) | 5, 2 (2-4) | 4, 24 (10-51) |
| speech line written, ms after the first frame | -312 (-1518 to -215) | 4864 (4493-7416) | -320 (-1194 to -250) |
| machine CPU % during the run | 19 (13-83) | 18 (11-73) | 21 (12-42) |

Quiet runs (base 9, A 9, B 6; machine CPU 11-24%):

| action | base | A | B |
|---|---|---|---|
| launch -> first frame | 7408 (6804-8983) | 7249 (6692-7586) | 7328 (6909-9695) |
| first screen mounted -> first frame | 574 (529-926) | 536 (501-581) | 637 (612-2202) |
| key typed at the first frame: wait | 1 (0-23) | 0 (0-1) | 0 (0-19) |
| key typed at the first frame: echo | 52 (39-109) | 48 (38-60) | 53 (37-96) |
| key typed at +0.5 s: echo | 13 (6-102) | 18 (6-76) | 10 (7-62) |
| keys typed at +1.0 to +9.5 s: echo (pooled) | 8 (5-58) | 7 (4-78) | 7 (4-268) |
| speech line written, ms after the first frame | -241 (-584 to -215) | 4835 (4493-5273) | -320 (-1194 to -290) |

Median difference against base, with a 90% bootstrap interval (5000 resamples of each side's runs):

| | mount -> first frame | first-key echo | +0.5 s key echo | worst later echo |
|---|---|---|---|---|
| A, all runs (13 vs 13) | -73 [-250, +16] | -7 [-24, +8] | +0 [-18, +10] | -1 [-8, +29] |
| A, quiet (9 vs 9) | -38 [-184, -2] | -4 [-19, +5] | +5 [-19, +32] | +4 [-15, +9] |
| B, all runs (10 vs 13) | +27 [-133, +817] | -5 [-21, +30] | +2 [-18, +17] | +5 [-5, +14] |
| B, quiet (6 vs 9) | +62 [-85, +966] | +1 [-14, +21] | -3 [-25, +22] | +2 [-12, +114] |

All 36 runs recorded the same line: `dictation/speech_stack_available`, INFO, `status=degraded`, `provider=none`, `model=provider-default`.

### Result: neither variant kept

Measured on top of PR 4213's head as it was then (`a272b08f61`). PR 4213 merged into `dev` on 2026-12-18 with no product change after that head (its later commits touch tests, size rows and backlog only), and this PR's findings commits were rebased onto `dev` on 2026-12-28. The variant commits keep their measured base.

- **A, run after the start-up imports.** Mount -> first frame came 38 ms sooner over the quiet runs (interval [-184, -2]); over all runs the interval spans zero. The first key and later keys were unchanged.
  - Cost: the speech-stack line is written 4.5-7.4 s after the first frame instead of 0.2-1.5 s before it. A session that ends or crashes in that time records no line, so the diagnostic covers fewer sessions.
  - Not kept: the keep rule is "measurably moves the first frame or the first key **and** weakens nothing the diagnostic checks".
- **B, cheaper package check.** It made 4 lookups instead of 5, with an identical answer, and moved nothing measurable. Not kept.
- **Code.** Both exist only in this PR's force-push history. GitHub still serves them, but a fetch needs the full SHA: `git fetch origin <sha> && git cherry-pick <sha>`.
  - A, with its tests: `c0867d9ff9a3d7ae61951515a917fe3b9d5c135f`. It touches different files from B, so it applies without B.
  - B: `d57a807d37234719348957705ef9356062747935`.
  - The build of A that was timed (`983f4ddc37`) was never pushed and is gone; the committed form differs from it as described under What was built and checked.
  - A's pin test fails on PR 4213's code and passes on A's. Keeping A anyway is the owner's call.

### What the diagnostic checks (read before changing it)

See the Implementation Plan, step 1. Neither variant changes what is checked or recorded:

- **A** runs the unchanged method body, only later.
- **B** changes how the resolver finds the first installed provider. Its choice of provider, and whether the configured one was substituted, was compared with the old code for every set of installed modules, on darwin, linux and win32, for 11 configured values (4,224 cases, all equal). The existing healthy, fallback and degraded-fallback speech-line tests pass on A's code.

### Why

- **Where the cost is.** On PR 4213's head the diagnostic's timer fires 0.1 s past `_ui_ready`, before the first frame. A cost split over two probe runs:
  - the `console_voice_input` import: 21-28 ms;
  - five absent-package `find_spec` lookups: 28-59 ms, each 2.6-18 ms of wall time at almost no CPU;
  - webrtcvad and the write: 8-13 ms.
- **A.** Quiet runs, 9 a side:
  - The UI-loop callback that ran the diagnostic took a median 92 ms of the stretch from readiness to the first frame (the 7 quiet base runs of the first two batches). The diagnostic itself was 53 ms of it (48-76). The rest, about 40 ms, was other start-up work queued in the same callback, which A does not move.
  - With A the whole diagnostic left that stretch in 12 of 13 runs, its `console_voice_input` import included. The Console's composer bar imports that module itself (`_reconcile_console_after_attach` -> ... -> `sync_dictation_state` -> `_load_console_voice_states`), but 0.2-0.6 s after the first frame; in one run (28% CPU) about 0.2 s before it.
  - Inside the stretch the diagnostic's time fell from 53 to 5 ms (A's re-checks). The stretch shrank by about 37 ms (567 to 530). The time outside long callbacks was about equal (200 vs 195).
  - Run late, after the pre-import pass, the whole body took 3-8 ms.
- **The cost of A.** The pre-import pass ended 4.5-7.4 s after the first frame in these runs, with a key typed every 0.5 s. It paces itself, parks during navigation and waits out typing, and A's own check waits out input too. Until then no line is written. On a slower machine or with faster typing it is later still, up to the 30 s cap.
- **B.** It saves one lookup (`nemo` is needed by two providers). With nothing installed it cannot stop early, so all other lookups remain. Its body still runs before the first frame. No action differed from base.

### What was built and checked

- **Variant A** (`c0867d9ff9`):
  - New module `tldw_chatbook/app_speech_diagnostics.py`: `run_after_startup_imports(app, record)` returns the timer callback. It re-arms itself every 0.25 s while the whole-registry pre-import pass is pending or running, or input arrived in the last 0.15 s. It runs `record` after 30 s regardless, and does nothing once quit has begun.
  - In `app.py`, the 0.1 s timer now calls a 4-line `_schedule_speech_stack_diagnostics`, so the new module is imported at the old timer, not at `_ui_ready` (UI-ready module census). `app.py` measures 5,769, its ratchet row.
  - Tests:
    - `Tests/App/test_app_speech_diagnostics.py`: 7 unit tests, one per rule.
    - `test_speech_stack_diagnostic_waits_for_the_startup_imports` in `Tests/App/test_app_lifecycle_events.py`: a stand-in pass held open means no line; the line comes once it ends.
    - `app_speech_diagnostics` is added to `EXTRACTED_MODULES`.
  - Results:
    - The pin test fails on PR 4213's code and passes on A's.
    - Before B was committed beneath it, A's code passed:
      - the 7 unit tests;
      - all 5 tests in `test_app_lifecycle_events.py`: the pin test (after its ready wait was lengthened), the start-up event and the healthy, fallback and degraded-fallback speech-line tests;
      - the UI-ready module census, all but `test_console_interaction_helpers_load_only_on_first_use` (see Not verified);
      - the extracted-module patch-target, app string-lookup and module size-ratchet guards.
    - In that run, two failures are not this change's (see Not verified).
    - On the committed tree (A over B) the 12 A tests pass again.
  - Difference from the measured build: the timed build re-armed the method itself and stored its first-check time on the app. The committed form keeps the same checks and intervals in a closure, to avoid new private state on the app.
- **Variant B** (`d57a807d37`):
  - `first_installed_local_provider()` in `Utils/local_stt_providers.py`: preference order, stop at the first installed, one lookup per module.
  - `resolve()` uses it, checking the configured provider only when it is not the first installed.
  - Its tests were not updated. On the committed tree (A over B) 96 voice-input tests fail:
    - 85 in `Tests/Chat/test_console_voice_input.py` and 11 in `Tests/Chat/test_console_voice_dictation_model.py`;
    - they fake installed providers by patching `console_voice_input.installed_local_providers`, which B's resolver no longer calls, so the resolver, warm-up and dictation-state tests built on that seam fail;
    - A touches no resolver code, so B's commit alone should fail the same 96 (not run separately);
    - keeping B would also mean moving that seam.
  - The guards (size ratchet, censuses) were not re-run with B.

### Measurement

Three batches:

| batch | rounds | gate | trees |
|---|---|---|---|
| ab6 | 5 | 35% | all three |
| ab7 | 5 | 25% | all three |
| ab8 | stopped after 3 rounds | 25% | base and A only |

- **ab8** was stopped because other programs held the machine at 60-86% CPU for over an hour. Two of its six runs are in the all-runs figures only: base round 3 ran at 83% after the gate gave up, and A round 3 passed the gate but ran at 47% (61% at launch).
- **Probes.** The probes recorded UI-thread callbacks of 30 ms or more with stacks, each package lookup, the resolver, the voice-input import, and the recorded line itself.
- **Machine-only tools.** The harness, probes and analysis scripts exist only on the measuring machine.

### Not verified

- **With a speech provider installed.** B's early stop would save more lookups there; only the no-packages case was measured.
- **Other machines.** On a slower machine the pass, and so A's line, comes later.
- **An idle start.** Every run typed a key every 0.5 s; when A's line comes on a start with no typing was not measured.
- **Real sessions.** How many sessions end within the first 5-30 s, which is what A's coverage cost depends on.
- **A's committed form in the harness.** It was not timed; the measured build differs only as described above.
- **Two failures in A's test run that the variants do not cause:**
  - `test_console_interaction_helpers_load_only_on_first_use` fails on this machine on clean dev as well.
  - `test_app_string_lookups_match_their_pin[UI]` counts 1,309 against a pin of 1,310, in a package (`UI/`) neither variant touches. It was not run on PR 4213's code.
