---
id: TASK-49005
title: Keep Finish open when a rollback cannot write the keyring
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-25 15:50
updated_date: 2026-12-25 15:50
labels:
- backup
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When an interrupted Replace is rolled back after a saved password changed, the previous password needs a new keyring entry. If the keyring can be read but not written, the rollback stops, and Finish recovery is refused from then on as well. The user has no way out until the keyring can be written again, although no file has been moved back yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a rollback stopped on a refused keyring write, for server and for CalDAV passwords, the recovery screen offers both Finish recovery and rollback, and Finish completes while the keyring still refuses writes.
- [ ] #2 The same holds when the keyring took part of the change: the first of two passwords, or a value without its index.
- [ ] #3 Once the keyring can be written, rollback completes with the entry name it had recorded, and trying again records no second plan.
- [ ] #4 No keyring entry is written before a journal row names it, and Finish leaves that row in place.
- [ ] #5 Finish stays refused from the moment the rollback is recorded as started.
- [ ] #6 The message for a refused write names the keyring and mentions Finish recovery.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through `replace` and `recover_replacement` with a fake keyring whose writes fail, for server and CalDAV passwords.
2. Compare the designs and record the choice (ADR-435).
3. Let `rollback_started` alone select the rollback, in the journal's transition rules, in `recover_replacement` and in the recovery screen's actions.
4. Give a refused write its own error code.
5. Cover partial writes, a stop between write and receipt, and a Finish that continues publication after a recorded plan.
<!-- SECTION:PLAN:END -->
