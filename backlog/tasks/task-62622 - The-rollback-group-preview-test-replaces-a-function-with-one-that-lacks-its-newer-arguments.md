---
id: TASK-62622
title: 'The rollback group preview test replaces a function with one that lacks its newer arguments'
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

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_rollback_group_scope.py::test_preview_carries_groups_through_two_snapshot_generations_and_plan_digest[prompts|required|settings]` fails with `TypeError: preview_scope.<locals>.<lambda>() got an unexpected keyword argument 'cancel'`.

**Cause.** The fixture replaces `later_rollback._verify_snapshot_source` with `lambda *args: ...`. Since 40dc6c053a ([PR 3345](https://github.com/rmusser01/tldw_chatbook/pull/3345), on dev since 2026-12-24) the app also passes `cancel` and `_read_budget`. PR 4482 names the failure but does not repair it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All three cases pass on dev
- [ ] #2 The stand-in accepts the arguments that the app passes
<!-- AC:END -->
