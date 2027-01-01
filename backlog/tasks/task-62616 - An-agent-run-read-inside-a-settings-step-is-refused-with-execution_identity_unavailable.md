---
id: TASK-62616
title: 'An agent-run read inside a settings step is refused with "execution_identity_unavailable"'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 08:45'
updated_date: '2026-12-31 22:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the app.** No data is lost: the read is refused.

**Evidence.** Eleven of the twelve cases of `Tests/Backup_Recovery/test_sqlite_inside_config_scope.py::test_native_sqlite_reopen_has_independent_admission_inside_config` fail, also alone. A read such as `AgentRunsDB.count_subagents_by_conversation` inside `config_participants.operation(config)` raises `ConsoleExecutionUnavailable: execution_identity_unavailable`. The hidden error is `RuntimeError: raw_source_helper_not_supported`.

**Cause.** The test pins the rule that a database opened during a settings step has its own admission and does not borrow that of the settings file. 40dc6c053a ([PR 3345](https://github.com/rmusser01/tldw_chatbook/pull/3345), on dev since 2026-12-24) added an owner check before every read (`ConsoleExecutionOwner.require_current` in `DB/console_execution_owner.py`). It calls `verify_trusted_directory`, which refuses every folder that does not belong to the running settings step.

**Proof.** With the owner check run outside the settings step, for one run and only in memory, all twelve cases of the file pass.

**What a user could notice.** `run_console_config_sync` (`UI/Console_Modules/config_sync.py`) draws parts of the Console inside such a step. An agent-run read in there, on the same thread, would be refused. Whether one happens today was not established. Background threads are not affected, because the step belongs to one thread.

**Direction:** let the owner check work outside the settings step, as the database open in `DB/private_sqlite.py` does. Do not widen the folder list of the settings step.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An agent-run read inside a settings step works, with the connection open and with it closed
- [x] #2 The owner check still refuses a changed folder, lock or store inside a settings step
- [x] #3 All cases of the named file pass
- [x] #4 The task notes say whether the Console makes such a read today, and what it showed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: the owner check follows the rule that SQLite opens already have; the folder list of the settings step is unchanged.

1. Run the owner check outside the settings step's folder list, with the helper that SQLite opens use.
2. Keep every refusal of the owner check, and test them inside a settings step.
3. Find out whether the Console makes such a read today.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed in 86a63e6d34 (2026-12-30). `ConsoleExecutionOwner.require_current` (`DB/console_execution_owner.py`) now makes its checks inside `_independent_sqlite_helpers()` from `DB/private_sqlite.py`. That helper also reports a settings step that ended meanwhile when the caller is already handling another error.

**Tests:** all cases of `Tests/Backup_Recovery/test_sqlite_inside_config_scope.py` passed on 2026-12-31 on the batch branch that carries the fix. `test_owner_check_still_refuses_changed_resources_inside_config` covers the refusals.

**Does the Console make such a read today?** None was found.

- From the code: with a run store on disk, `UI/Console_Modules/agent.py` reads the sub-agent counts and the history of a chat in workers, not while it draws. A settings step belongs to one thread, so those reads are outside it.
- Measured on 2026-12-31: every owner check was logged during five Console test files (`test_console_fleet_historical_detail.py`, `test_console_config_sync_cadence_inputs.py`, `test_console_durable_progress.py`, `test_console_fleet_wake_wiring.py`, `test_console_native_chat_flow_sessions.py`). None of the 317 checks ran inside a settings step; 95 ran on other threads.

This does not prove that no path exists. If one does, the read now works.
<!-- SECTION:NOTES:END -->
