---
id: TASK-41041
title: "The construct-time import allowlist test is red on dev with 15 unreviewed modules"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 18:26
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- performance
- boot
priority: low
references:
- Tests/App/test_construct_runtime_imports.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/App/test_construct_runtime_imports.py::test_construct_time_runtime_imports_stay_within_the_allowlist` fails on dev ecad404bd4 (2026-11-15). `TldwCli.__init__` imports 15 repo modules that are not on its reviewed allowlist, among them:
- `Backup_Recovery.async_file_participants`
- `Canvas.config_policy`
- `Chat.prompt_history`
- `MCP.recovery_activation`
- `Media_Generation`

TASK-36947.2's review found the test red at 5ca7ec6a03 (2026-11-06), with 18 modules. A guard that is always red cannot catch the next unreviewed construct-time import. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed module is either moved off the construct path or added to the allowlist with its reason
- [x] #2 The test passes on dev
- [ ] #3 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

At base f25b733e25 the test reports 16 unlisted modules, traced on a warm scratch profile with an import hook that records the importing frames.

1. Move four off the construct path. `Backup_Recovery.raw_participants._raw_participant` imports `Notes.file_notes_replica`, `Widgets.emoji_picker` and `Chat.prompt_history` (which brings `Backup_Recovery.async_file_participants`) only to ask whether its source is one of their types, and `LocalChatGrammarsService.__init__` reaches it during construct. A source's own module is always loaded, so a module that is not loaded cannot own it. Look the three up in `sys.modules`, as the same function already does for `ChatScreen`, and never import them there.
   - `Chat.prompt_history` and `async_file_participants` then load with `chat_screen`, which imports both at module level (the splash-time pre-import thread, when that runs).
   - Nothing at boot needs `emoji_picker` or `file_notes_replica`. They load at first use: opening the Console appearance picker, and opening the Library file-notes workspace. Both are UI-thread imports; measure them.
2. Add a row with its reason for each of the other twelve: construct itself uses them.
3. Check the boot ratchets, and that the raw-participant tests still pass.
4. AC#3: no PR lane runs `Tests/App`. Report the file for a lane entry and leave AC#3 unticked.

## Implementation Notes

- At base f25b733e25 the test reported 16 unlisted modules. Four are off the construct path and twelve have a row with their reason, placed by feature.
- **Off the path:** `Notes.file_notes_replica`, `Widgets.emoji_picker`, `Chat.prompt_history` and `Backup_Recovery.async_file_participants`. `raw_participants._raw_participant` imported them to ask whether its source was one of their types, and building the chat-grammars service reaches it. It now looks them up in `sys.modules`, as it already did for `ChatScreen` and as `config_participants` does for the emoji picker. A source's own module is loaded, so the answers do not change. The backup registry already expects stores whose module is not loaded (`participants.repository_types`).
  - `prompt_history` and `async_file_participants` load with `chat_screen`, which imports both at module level, so they are still in the UI-ready census.
  - `emoji_picker` (with the third-party `emoji` package) and `file_notes_replica` leave boot entirely. They now load on the UI thread at first use: opening the Console appearance picker, and opening the Library file-notes workspace. Measured in five fresh interpreters on a busy machine (load average about 70), the emoji import took 14 to 26 ms, with one outlier of 213 ms, and `file_notes_replica` took 1 to 3 ms, next to about 1 s for the rest of the file-notes workspace's imports. Both were paid at every boot before.
- **Rows:** construct itself uses each of the other twelve; the comments in `ALLOWED_CONSTRUCT_IMPORTS` name the caller. One row drags a third-party closure (review r1): `Media_Generation.config_machinery` imports `keyring` at module level, which brings `jaraco` and `more_itertools`. They are 19 of the 26 third-party modules a warm construct newly loads (the others are six textual modules and `idna`), and take 5 to 7 ms, one run 15 ms, on a busy machine. Only `keyring_get` uses it. Deferring it is outside the criteria and is proposed as a follow-up.
- Boot ratchets: boot import 686 of 688. UI-ready census 1037 of 1040; the snapshot was refreshed by its script and loses exactly the two modules. ADR-097's tightening rule starts above 30 modules, so the limits stay. Pre-import payload 558 of 558 and first-send warm-up 90 of 90, both within their limits.
- Red/green: `test_construct_time_runtime_imports_stay_within_the_allowlist` failed and named the 16 modules; it passes now. Measured on macOS only.
- The covering run (39 files: raw participants, hooks, prompt history, file notes, appearance picker, Console controller) gave 11 failed, 1189 passed here and 10 failed, 1190 passed at base. The differences are order-dependent under xdist on both builds (`test_raw_source_coordinator_io.py` is 10 of 10 alone on both). Serially, `test_raw_participant_lifetimes.py` (55 passed), `test_raw_native_retirement.py` (9 passed) and `test_raw_related_source_preparation.py` (7 failed) give the same result on both builds.
- **AC#3 is open.** No PR lane runs `Tests/App`, and a lane entry is a workflow edit, which the coordinator batches. The entry needed is `Tests/App/test_construct_runtime_imports.py`.
- Files: `tldw_chatbook/Backup_Recovery/raw_participants.py`, `Tests/App/test_construct_runtime_imports.py`, `Tests/Performance/boot_budget_snapshots/ui_ready_modules.txt`.
