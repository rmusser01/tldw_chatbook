---
id: TASK-49190
title: Toggling a rail while hands-free starts refuses it
status: Done
created_date: 2026-12-25 17:00
assignee:
- '@claude'
labels:
- bug
- console
- voice
priority: medium
dependencies:
- TASK-48853
references:
- tldw_chatbook/config.py
- tldw_chatbook/Chat/console_chat_controller.py
- backlog/decisions/285-native-phased-agent-workflows.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Hands-free (speculative voice) refuses to start as "stale" when the user only opens or closes a Console rail while it starts. The start pins the config it began with, and every config write counts as a change of it, including the save of a rail toggle. TASK-48853 gave running agent work a rule that ignores view state; voice entry still uses the old one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Hands-free starts when a Console rail is opened or closed at any point of its start, and a session that already runs stays current.
- [x] #2 A real setting change during the start, also one that is changed back, is still refused.
- [x] #3 A switch to another config file during the start is refused.
- [x] #4 An outside edit that a rail save brings in, or that a read took up before the rail save, is still refused.
- [x] #5 The last check still runs with config publication held off, so no write can land between the check and the entry.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests for a rail save, a setting change, another file and an outside edit during the start, at the controller and through the mounted Hands-free switch.
2. Add a guard to config that runs an action under the publication lock while the config source is unchanged.
3. Stamp voice entry with that source, and check it in both places.
4. Record the ruling in ADR-285.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Voice entry stamped the plain config generation, which every write raises. It now stamps `config.config_source_stamp()` and checks it through `config.run_if_config_source_current()`, which runs its action under the same publication lock as `run_if_runtime_config_generation_current()`. The separate comparison of the snapshot's generation is gone: the check that follows it covers the same change.

**Why not only `config_source_identity()`.** The start itself reads the config, and a read can take up an outside edit without a new generation. A probe on the old code showed that such an edit followed by a rail save was refused. The source identity alone would have let it through, so after a save the settings are compared as well, without view state.

**Running sessions.** The same check guards the previews and draft recovery of a session that already runs, so a rail toggle used to stop those too, without a message. It is called for every preview update, so the stamp moves on to the settings that passed: one comparison per save, not per call.

**Not changed.** An outside edit with no save after it raises no generation and is not noticed, as before. Preparing each spoken turn has its own checks and is not part of this task.

**Tests.** A rail save, a setting, another file and both kinds of outside edit at three points of the start; the guard itself, including the lock and a stamp taken inside a save; the mounted Hands-free switch with the real rail action. The rail cases and the other-file cases failed before the fix. The test that faked a changed generation during provider resolution was replaced by the real-save case. Not checked in the running app with a microphone.

**Known failures here, not from this change.** 15 tests in `test_console_speculative_voice_session.py` need the native module `tldw_voice_aec`, which is not installed. The older mounted voice tests stop at `raw_source_selection_changed` because their files are not enrolled in `bootstrap_profile`; with that marker added for one run, 4 fail, and the same 4 fail on the base. `test_task_15103_review_ledger_canonical_schema_and_arithmetic` ran into its 300 s limit on a loaded machine, here and on the base; it passes with a longer limit.

**Files:** `config.py`, `Chat/console_chat_controller.py`, `Chat/console_voice_preflight.py`, ADR-285.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
