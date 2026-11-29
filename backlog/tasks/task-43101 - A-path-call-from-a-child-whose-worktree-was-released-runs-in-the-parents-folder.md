---
id: TASK-43101
title: A path call from a child whose worktree was released runs in the parent's folder
status: To Do
assignee: []
created_date: '2026-11-29 10:46'
updated_date: '2026-11-29 15:50'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - agents
  - workspace
  - security
dependencies:
  - TASK-34351
  - TASK-41040
priority: high
references:
  - tldw_chatbook/Agents/local_tool_provider.py
  - tldw_chatbook/Agents/local_tool_dispatch.py
  - Tests/Agents/test_agent_worktree_retire_race_copy.py
  - Tests/Agents/test_local_tool_provider.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A sub-agent that asked for isolation has its path tools routed to its own git worktree until its run ends. After that, `_select_admitted_root` finds no worktree for the run and falls back to the parent's roots. A late call from that run, for example from a tool thread that was abandoned before it selected its root, then reads or writes the parent's folder. TASK-41040's review wrote a file there that way.

TASK-34351 already refuses the two later windows of the same race, where the root was selected before the release. Until TASK-41040 the gap was sometimes hidden by accident: while another child's worktree was admitted, every path tool of the turn was refused.

**Held, do not start without a new owner ruling.** A fix was written with TASK-41040 and reviewed, then taken out before merge. Told that it refuses a call which the owner-approved phase-2 design (`backlog/docs/2026-09-02-task-28238-parallel-subagent-safety-design.md`) may allow ("unmapped runs behave exactly as today"), and asked whether it is OK, the owner answered "no" (2026-11-29). So the fallback stays as `test_unmapped_run_unchanged_and_retire_restores` pins it. TASK-41040 ended the accident above, so the fallback is reached more often after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a run's worktree is released (`retire_run_workspace_root`), every path-authority call from that run is refused with LOCAL_RUN_WORKTREE_RELEASED_REFUSAL and touches no file, reads included, with and without `root_alias`; shown red first
- [ ] #2 The parent, sibling children and children that never had a worktree behave as before, shown by tests
- [ ] #3 A run id that is reused or re-admitted works again after admission, or the notes show that cannot happen
- [ ] #4 What is remembered about released runs is bounded by the provider's lifetime, and the notes say how it is cleared
<!-- AC:END -->
