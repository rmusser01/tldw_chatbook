---
id: TASK-49005
title: Keep Finish open when a rollback cannot write the keyring
status: Done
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
- [x] #1 After a rollback stopped on a refused keyring write, for server and for CalDAV passwords, the recovery screen offers both Finish recovery and rollback, and Finish completes while the keyring still refuses writes.
- [x] #2 The same holds when the keyring took part of the change: the first of two passwords, or a value without its index.
- [x] #3 Once the keyring can be written, rollback completes with the entry name it had recorded, and trying again records no second plan.
- [x] #4 No keyring entry is written before a journal row names it, and Finish leaves that row in place.
- [x] #5 Finish stays refused from the moment the rollback is recorded as started.
- [x] #6 The guide says what the app shows after a refused write and what each way out does.
- [x] #7 The journal refuses to record a rollback as started while a planned password was not written, and a Finish that waited for another recovery follows what that recovery recorded.
- [x] #8 Trying again after a refused index write adds the missing index entry when the keyring allows it, and does not stop when it still refuses.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through `replace` and `recover_replacement` with a fake keyring whose writes fail, for server and CalDAV passwords.
2. Compare the designs and record the choice (ADR-435).
3. Let `rollback_started` alone select the rollback, in the journal's transition rules, in `recover_replacement` and in the recovery screen's actions.
4. Cover partial writes, a stop between write and receipt, and a Finish that continues publication after a recorded plan.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Rollback journals `rollback_credentials_planned` before it writes a new keyring entry, so that a crash never leaves an entry no record names. The journal, `recover_replacement` and the recovery screen read that row as the choice of rollback. When the write was refused, rollback could not go on and Finish was refused with `rollback_direction_selected`.

**Decision (ADR-435).** Only `rollback_started` selects the rollback. It follows once every planned credential has been written and read back, and before the first file moves back. The rest of the recovery code already used it that way. The plan is still journalled first. Testing the keyring first was rejected: only a write proves it, and that write would itself need a journal row.

**Change.** `Journal._validate` checks a forward row as if the credential rows were not there, until `rollback_started`. The checks in `replacement.py` and `recovery_service.py` follow. A rollback chosen again, also the automatic one after a failed Finish, reuses the recorded plan.

**From the Opus review.** Three weak spots around this flow, all older than this task:
- The journal refuses `rollback_started` while a planned password has no receipt. Until now only the order of the calls ensured that.
- A server password is stored before its index entry. If the index was refused, a retry accepted the value and never added the entry, so clearing the server missed it. `set_recovery_secret_if_absent` now adds it, for rollback and for the restore itself. If the index is refused again, the retry goes on as before. That refusal is logged with the exception class only, never a name or value (diagnostic inventory row reviewed and updated).
- `recover_replacement` reads the journal again once it has its turn, so a rollback that started meanwhile closes Finish.

**Changed on purpose.** `test_interrupted_plan_rejects_changed_value_or_candidate` expected Finish to be refused after a plan. It now expects Finish to complete.

**Limits.**
- If the restore stopped before its own new entries were written and an old password has changed since, Finish refuses as well. Both ways then stay closed until the keyring can be written. No file has been replaced at that point, and rollback works afterwards.
- If a saved password that no plan covers yet changes after `rollback_started`, the rollback needs another plan and a keyring it can write. Files may have moved back by then, so Finish stays closed.
- After Finish behind a stopped rollback, an older version does not start with that profile. It changes nothing, and this version still opens it. The guide and the ADR say so.
- Finish leaves an entry that the abandoned rollback wrote, and rollback's private copy of the previous file.
- The screen and the command line still show only the general recovery message, as for every failed recovery. The guide says so.

**Files.** `Backup_Recovery/journal.py`, `replacement.py`, `recovery_service.py`, `credentials.py`, comments in `rollback_credentials.py`, `runtime_policy/server_credentials.py`, `Tests/Backup_Recovery/test_rollback_credentials.py`, `test_credential_profile_scopes.py`, `test_replacement.py` (its count of password writes now counts real writes), `Docs/Backup-and-Recovery.md`, `Docs/Architecture/protocol-invariants.md`, ADR-435.
<!-- SECTION:NOTES:END -->
