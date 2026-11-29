---
id: TASK-43101
title: A path call from a child whose worktree was released runs in the parent's folder
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 10:46'
updated_date: '2026-11-29 10:46'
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
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a run's worktree is released (`retire_run_workspace_root`), every path-authority call from that run is refused with LOCAL_RUN_WORKTREE_RELEASED_REFUSAL and touches no file, reads included, with and without `root_alias`; shown red first
- [ ] #2 The parent, sibling children and children that never had a worktree behave as before, shown by tests
- [ ] #3 A run id that is reused or re-admitted works again after admission, or the notes show that cannot happen
- [ ] #4 What is remembered about released runs is bounded by the provider's lifetime, and the notes say how it is cleared
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Red tests first, with the real provider: every path-authority tool, with and without `root_alias`, from a released run (both provider shapes: admitted roots, and the single legacy root), checking the refusal, that nothing in the parent's folder changed and that no parent content came back; the parent, a live sibling and a child that never had a worktree unchanged; a re-admitted run working again. Change the last block of `test_unmapped_run_unchanged_and_retire_restores`, which pins the fallback, and rename it.
2. Remember released run ids on the provider, under the lock that guards the admitted ones. `retire_run_workspace_root` adds an id only when it drops a mapping, and `admit_run_workspace_root` removes it.
3. Refuse in `_select_admitted_root`, where every caller gets its root. The shortcut that skips the lookup when no child is admitted must not skip the released check.
4. Give the dispatch path the blocked refusal for this case (it turns other selection errors into an argument error), and let its two existing released-worktree uses and the new one build that refusal in one place.
5. Check each other caller of the selection and any other route to the parent's roots. Run the provider, retire-race, review-hook and fleet-runtime suites and compare any red with dev by node id.
<!-- SECTION:PLAN:END -->
