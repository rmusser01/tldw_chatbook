---
id: TASK-44900
title: Raw CLI loses its run log on a fresh profile
status: Done
assignee: []
created_date: '2026-12-03 18:00'
labels:
  - console
  - raw-cli
  - security
  - backup-recovery
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a fresh profile, every Console Raw CLI command (`! <command>`) loses its private run log, and the transcript shows "Raw CLI persistence was incomplete." The run row and the transcript marker are still saved; only the full private record of the command and its output is lost.

ADR-094 puts these logs in a dedicated app-private directory, `.local-command-runs`, directly inside the profile's user data directory. Nothing creates that directory before the run-log writer binds, and the writer checks its base directory with the same sensitive-path rule the agent file tools use before creating it. That rule refuses every not-yet-existing direct child of the user data directory, because a brand-new name there could be a future app state file. So the bind is refused on every profile that does not already have the directory, which is every fresh profile. The Raw CLI unit tests never saw it, because they use a run-log root that is not the user data directory.

Creating the directory has a second consequence: the backup inventory does not know it. Once it exists, a backup reports it as content with no owner, and the backup is no longer complete.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Raw CLI command on a fresh profile keeps its private run log under the profile's user data directory, and the transcript shows no "Raw CLI persistence was incomplete."
- [x] #2 The sensitive-path rule still refuses what it did before: a not-yet-existing direct child of the user data directory stays refused to agent file tools, and a link or non-directory planted at the run-log directory's name is never written through
- [x] #3 A test that drives the Raw CLI with a fresh user data directory as its run-log root is red before the fix and green after it
- [x] #4 A profile that holds Raw CLI run logs still yields a backup inventory with no unowned content, both for the live profile and for a detached import, and the run logs are declared to the agent run-log owner
- [x] #5 The backup owner inventory records the new directory-creating call
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce: a Raw CLI test whose run-log root is the production root (the fresh user data directory) goes red with "Raw CLI persistence was incomplete."; probe the backup inventory with the directory present.
2. Keep the sensitive-path rule unchanged. The Raw CLI owner creates its own `.local-command-runs` container (one level, owner-only, never through a link, under storage admission) before the writer binds, the way the app creates its other containers in the user data directory. The writer's own link and containment checks still decide.
3. One shared name for the directory in `Backup_Recovery/profile_paths.py`, used by the Raw CLI owner, the live backup owner and the detached import.
4. Declare the directory to `agents.history` in the live inventory and in the detached-import layout; record the new `mkdir` in the backup owner inventory.
5. Tests: user-data-root run log; planted file/link never written through; rule still refuses the name for agents; live and detached inventory; constant agrees with the writer's dotted name. Mutation-check each.
6. Live check on an isolated fresh profile, with a dev negative control.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Root cause.** Both Raw CLI paths (the native custody path production wires, and the `run_log_access` fallback) root the run log at the user data directory, so the base is `<user data>/.local-command-runs`, a direct child. `RunLogWriter._bind_under_scope` checks its base with `is_within`, which applies the agent-facing `is_sensitive_path`, before it creates it. That rule refuses every non-directory direct child of the user data directory, and a path that does not exist yet counts as a non-directory. Nothing else creates the directory, so on every profile without it the bind is refused and the private log is lost. The run row and the marker are still saved. This has been true since the Raw CLI landed (#2151, 2026-08-27): the rule (TASK-848) and the bind check (b39f5aa1fb) are both older. The unit tests rooted the log in `tmp_path / "app-data"`, which the rule does not cover.

**Why the rule protects direct children.** The app keeps loose state files directly in the user data directory (databases, `mcp_permissions.json`, logs) and adds new ones without updating `sensitive_paths`, so the rule refuses every file there by rule rather than by name. A name that does not exist yet fails closed: it may be a future state file, and an agent that plants a directory at that name makes the app's later open fail (`refuses_new_directory_chain`, TASK-849). Existing directories are exempt because the app creates each of its own containers itself (`tool_sandbox` and the rest). A legitimate new container and a planted one cannot be told apart by name.

**Fix.** That is the model the fix follows. `create_local_command_log_container` (`Chat/console_raw_cli.py`) is the Raw CLI owner's own creation of its container, called in `_execute_command` before the writer is built. It creates one directory with mode 0700, under `acquire_storage(root)`, with no `exist_ok`, so an existing entry of any kind (a planted file, or a link to anywhere) is left alone and the writer's `is_symlink` and `is_within` checks refuse it. `is_sensitive_path`, `is_within` and `RunLogWriter` are unchanged. Rejected alternatives: exempting the name in the rule (a security-primitive carve-out that also stops refusing a planted file at that name), and moving the root into `tool_sandbox` (agent-reachable, against ADR-094's app-private root, and refused by the `agents.history` sandbox-children check in both inventories).

**Backup.** With the directory present, the live inventory reported it as an `unknown` owner (`unsupported_owner`, backup incomplete), and a detached import refused with `detached_unknown_content`. Both were probed before the fix. `agents.history` (`Agents/recovery.py`) now declares the exact tree, and retained local-command logs count as evidence of prior use, as the agents' own logs do. `detached_layout.py` adds it to the owner items and the known trees. `LOCAL_COMMAND_RUN_LOG_CONTAINER` in `Backup_Recovery/profile_paths.py` is the one name all three use; `Agents/recovery.py` may not import `Chat.console_*` (`test_agents_chat_boundary`). `backup-recovery-owner-inventory.md` gets the new `mkdir` row, and its agents.history row now names the directory.

**Tests.** Light-tier targets plus the Raw CLI, run-log and backup files they miss (36 targets, 1,041 tests), compared by test id with origin/dev f566302143: no status differences, and 7 new tests that pass. The non-passes are the same 10 on both sides: the census, which reports 16 added and 12 gone on both (#3973); 4 module-size rows (#3973); 4 `opened` errors (#3975); and the native first-send test, which is red on dev and is fixed on fix/raw-cli-first-send-red. Preflight passes. New tests: `Tests/Chat/test_console_raw_cli_persistence.py` (three private-profile tests: production root on a fresh profile; planted file or link; the rule still refuses the name and a new directory chain there), `Tests/Backup_Recovery/test_inventory.py` (live inventory owns it, with an `.other-runs` negative control), `Tests/Backup_Recovery/test_detached_layout.py` (detached import plus a lookalike control), and `Tests/Agents/test_run_log_writer.py` (the shared constant equals the writer's dotted dir). Eight mutations, each caught.

**Live.** On an isolated fresh profile, `! printf …` in the real app produced the transcript block and no persistence error. `.local-command-runs` (0700) held `<run id>/logs.0001.txt`, containing the command and its output, plus a MANIFEST, and the `local_command` row was `done`. On unmodified dev with the same flow, the transcript showed "Raw CLI persistence was incomplete." and the directory stayed absent. The in-app Backup & Restore Review could not be used as live evidence for AC #4. On that scratch profile it failed with the generic `backup_operation_failed`, and it failed the same way with `.local-command-runs` moved aside, so the failure is environmental and not this change. AC #4 rests on the real `discover()` with every installed adapter, and on a real detached archive.

**Review round.** An independent review found three mutations the tests did not catch, and one nit, all now covered:
- Creating through a dangling link at the name: the planted-name test gained a dangling-link case.
- Re-raising when the directory already exists: the fresh-profile test now runs three commands in sequence, each with its own log.
- Dropping storage admission: a maintenance test, modelled on the pet-constructor one, shows the helper refuses and creates nothing, then succeeds once maintenance ends.
- The nit: the controller now creates the directory only when `[agents] run_log_enabled` is on, read through the same `run_log.setting` the writer uses, because an empty directory would read as retained run-log history. That is tested with both settings.

Each new case was red under its mutation and was restored with Edit, so 12 mutations have now been checked. Follow-ups filed: TASK-44940 (the directory falls outside the agent sensitive-path rule once created), TASK-44941 (the writer's check-then-create/write gap) and TASK-44942 (backup Review hides unmapped exceptions). With logging off, the command still reports "Raw CLI persistence was incomplete." because the writer goes inactive. That behaviour predates this task and is unchanged.

**Rebase (2026-12-10).** Rebased onto dev 2fc70869d4. Dev has no other fix: nothing there creates the directory, and the writer, the sensitive-path rule and the run-log root are unchanged. Two dev tasks touch the same symptom:
- TASK-33620.1.10 (Done) saw "run log: base directory escapes root" on its scratch profiles and put it down to the profile location. It was this bug.
- TASK-37660 (To Do) asks in AC #2 that no spurious "Raw CLI persistence was incomplete." row appear. This task removes that row's cause on fresh profiles, while the AC's other half (logging the failing step) stays open there.

Two semantic merges:
- `test_detached_layout.py`: dev's TASK-45610 audio-history lock test and this task's two tests sit side by side.
- `lessons-testing-evidence.md`: this task's entry now points to dev's TASK-45610 entry, which says the same about any new profile file, instead of repeating it.

**Overlap.** `Tests/Chat/test_console_first_send_raw_cli_native.py` still accepts the error as one of two outcomes. Tightening it to `[]` is left to the branch fixing that file's tracer (fix/raw-cli-first-send-red).
<!-- SECTION:NOTES:END -->
