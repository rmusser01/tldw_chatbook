---
id: TASK-46501
title: Decide whether a Replace that restores into a preserved existing folder must select that folder for rollback
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** `Tests/Backup_Recovery/test_restore_container_topology.py::test_existing_synthetic_parent_keeps_required_missing_local_container` plans a Replace into an existing destination folder `root`. `root` is an `included_directory` item that the plan preserves; the plan restores its child `note.txt` and adds a new container `a`. `stage_restore` then refuses `rollback_dependency_selection_required`: `restore_plan.required_rollback_dependencies(plan)` returns `('root',)`. That is because the restored `note.txt` depends on `root`, and a preserved `root` is neither restored, retired nor in the plan's `safety_scope`. The test plans with no `safety_scope` and expects staging to succeed. The rule, the staging refusal and the test all date from b5251e9a6e, and no later commit touches them, so the node has probably never been green.

**Options (a recovery-protocol choice, not decided here):**
- **A: the rule stands.** Restoring a file inside a preserved folder makes that folder part of the original-copy (rollback) scope, so the caller must select it. The test then plans with `safety_scope=('root',)` and keeps its container-topology assertions; the restore review UI must offer that selection.
- **B: relax the rule.** A preserved existing folder that the Replace changes only by adding a container (and restoring members it already covers) does not need its own safety selection. `required_rollback_dependencies` stops requiring it, and rollback must still remove the created container.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner has chosen whether a preserved existing destination folder is a required rollback dependency of the files restored inside it
- [ ] #2 A Replace into an existing folder either stages without a safety selection or names the folder it needs, as the chosen rule says, and rollback still restores the folder to its prior contents
- [ ] #3 test_existing_synthetic_parent_keeps_required_missing_local_container passes under the chosen rule, with a control that fails when the other rule is applied
<!-- AC:END -->
