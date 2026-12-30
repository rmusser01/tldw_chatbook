---
id: TASK-62616
title: 'An agent-run read inside a settings step is refused with "execution_identity_unavailable"'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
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
- [ ] #1 An agent-run read inside a settings step works, with the connection open and with it closed
- [ ] #2 The owner check still refuses a changed folder, lock or store inside a settings step
- [ ] #3 All cases of the named file pass
- [ ] #4 The task notes say whether the Console makes such a read today, and what it showed
<!-- AC:END -->
