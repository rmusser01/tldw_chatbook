---
id: TASK-41055
title: "test_failed_spawn_returns_its_slot_only_when_no_child_ran[after_return-True-1] is red on dev"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 05:56'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- agents
priority: low
references:
- Tests/Agents/test_agent_service_review_containment.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Agents/test_agent_service_review_containment.py::test_failed_spawn_returns_its_slot_only_when_no_child_ran[after_return-True-1]` fails on dev ecad404bd4 (2026-11-15) (serially, at `-n 4` and under the bootstrap profile) with "DID NOT RAISE RuntimeError". The other four params pass.

TASK-36950.3's review recorded the same node red at its base on 2026-11-13. The test pins when a failed spawn may give its review slot back: only when no child ran. If the product is wrong, a failed spawn can free a slot that a child still holds, or keep one that nothing uses. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the product or the test is wrong, and name the commit
- [x] #2 All five params pass on dev; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the red param and read the inline spawn path at e8e7822e79 (which wrote the test) and at base, to see where the second `finish_root` went.
2. Check that the slot rule still holds in the product, then repair whichever side is wrong.
3. Show the repaired param red under a temporary product edit that breaks the slot rule.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The test is wrong; the product change was deliberate.**

- **Commit:** 11d71e5db5 (2026-11-02, "Integrate ordinary Console physical ownership"). The param was written three days earlier in e8e7822e79, when an inline child's root was finished twice: by `_run_owned`'s finally and again by the spawn's own cleanup. 11d71e5db5 gave the inline `_run_owned` call `finish_root=False` (the fleet path has had it since 827b622638), so the spawn's cleanup is the only finish. a6c33f6976 and 6125fbc5b8 only moved that code. The fault was scripted to fire on the second call, which no longer happens.
- **Product ruled out:** the spawn's `finally` still finishes the root on every path that returns from `_reserve_child_execution` (which finishes it itself when it fails), so no owner is left open. The slot rule does not depend on `finish_root`: `spawn()` restores `sub_agent_spawns` only when `child_started` is False, and that flag is still set immediately before `_run_owned`.

**Change:** the fault now fires on the child owner's one `finish_root`, which is the inline cleanup after `_run_owned` returned. That is the case the param names.

**Overlap:** TASK-40638 lists this same node (its twelfth file). That task was not edited; its owner can drop this node.

**Evidence** (macOS, `-n 4`, base c1eb4691ab):
- Before: 1 failed, 27 passed, "DID NOT RAISE RuntimeError".
- After: 28 passed (the whole file).
- Negative control: with `self.child_started = True` removed from `AgentRunTools._spawn`, the repaired param fails `[(2, 2, True)] == [(2, 1, True)]`, and so do `run_row` and `after_model_turn`. Reverted.

The file runs on no PR lane.

Files: `Tests/Agents/test_agent_service_review_containment.py`.
<!-- SECTION:NOTES:END -->
