---
id: TASK-38724
title: "Participant module state is reached through an accessor API, not private names"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: 2026-12-04 05:58
labels:
- follow-up
- architecture-review-2026-10-25
- backup-recovery
priority: low
references:
- Tests/Architecture/test_participants_public_names.py
- tldw_chatbook/Backup_Recovery/raw_participants.py
dependencies:
- TASK-36948.2
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36948.2 gave every participants helper read from outside Backup_Recovery a public name. It left module state private and listed it in the guard's STATE_ALLOWLIST: raw_participants `_states`, `_local`, `_unlink` and `_CONSOLE_PERMISSION_LOAD_GUARDS`, mcp_source `_BINDINGS`, persona_visual `_repositories`, and the rag_definition singleton's `participant._condition`. Production code outside Backup_Recovery still reads these by private name. Tests also read `participants._repository_types` and `_installed_repositories`, which the guard does not scan.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Production code outside Backup_Recovery reads participant module state only through public accessors, and STATE_ALLOWLIST is empty and removed
- [ ] #2 Tests that read private participant state use the same accessors, or the task notes say why a test must reach in
- [ ] #3 The participants guard and the Backup_Recovery suites show no new failures against dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Base: the TASK-38723 branch head (stacked). Re-measured there: with an empty STATE_ALLOWLIST the guard finds 38 production reads in 12 files, as the triage said.

1. Open-PR scan first (coordinator ruling): grep the added lines of every open PR for the seven state names, `_installed_repositories` and `_repository_types`. Keep every private name as the accessor's backing store, so an open PR that adds a read still runs. Rename only `raw_participants._unlink` (a function, not state) to `unlink`, and only if no open PR adds a reader of it.
2. Accessors, the smallest each set of production readers needs, typed and with a docstring, on the owning module, placed away from open PRs' hunks:
   - `raw_participants`: `operation_state(operation)` (`_states[operation]`, the record itself, KeyError when retired), `current_operation()` and `set_current_operation(operation)` (`_local.operation`), `unlink` (renamed `_unlink`), `console_permission_load_guards()`;
   - `mcp_source_participants.installed_binding(source)` (`_BINDINGS.get(source)`);
   - `persona_visual_participants.repository_bound(repository)`;
   - `rag_definition_participant.definition_condition()` (the singleton's `_condition`).
3. Move the 12 production readers; readers that hold `storage._lock` keep holding it. Update the owner-inventory row that names `_unlink`.
4. Guard: delete STATE_ALLOWLIST and `test_allowlist_entries_are_still_needed`; show it red with one planted production read, then green.
5. Tests: move every read whose form an accessor serves (`raw._states[op]`, `raw._local.operation` reads and writes, `getattr(raw._local, "operation", None)`, `_BINDINGS.get`, the `_unlink` patch), including subprocess script strings. Leave whole-table checks, fault injection and modules with no production reader, and give the reasons in the notes. Skip a line when moving it would conflict with an open PR (checked with `git merge-tree`).
6. No regression: A/B of failing ids, head against base (detached `p4-base-fu` worktree), over the Backup_Recovery suites, every changed test file and every test file that imports a changed module. Then Tests/Architecture serially, preflight, ruff gate, `ruff --select F`.
<!-- SECTION:PLAN:END -->
