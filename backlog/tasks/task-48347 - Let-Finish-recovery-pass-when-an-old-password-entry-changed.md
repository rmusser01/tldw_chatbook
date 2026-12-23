---
id: TASK-48347
title: Let Finish recovery pass when an old password entry changed
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 02:00
updated_date: 2026-12-23 02:00
labels:
- backup
- recovery
- credentials
- bug
priority: medium
references:
- tldw_chatbook/Backup_Recovery/credentials.py
- tldw_chatbook/Backup_Recovery/replacement.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A restore that replaces a profile saves each password from the backup in a new keyring entry, and the restored data uses only that entry. If the restore is interrupted, Finish still compares the old entry with its value from planning time. When the user has changed or removed the old password since then, or the system refuses to read it, Finish refuses for good. The app offers no Abort at that stage and does not start while the recovery is pending. A rollback can refuse as well, and once the restore is recorded as committed, Finish is the only action left. ADR required: no. Reason: one recheck stops earlier; no contract, storage or dependency change, and no keyring entry is ever overwritten (ADR-126, decision 8).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After an interruption at any point after a password was saved in its new entry, Finish ends in committed although the old entry was changed, removed or cannot be read
- [x] #2 The restored account uses the backup's password, and the old entry stays as the user left it
- [x] #3 The same holds for CalDAV accounts and server connections
- [x] #4 Finish still refuses when the old entry changed before the new one was written, when the new entry is missing or holds another value, and when the restored account really uses the old entry
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the refusal through the real replace and recover functions, stopped at several journal steps, with one server and one CalDAV password in the backup
2. Let the shared check accept a new entry that already holds its value, for both kinds
3. Keep the refusals of criterion 4 covered, and check that a broken rule fails a test
4. Run the recovery and credential tests, and check the fix in the real app
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
`check_replacement_credential` now reads the new entry first. For a `create` plan whose intent is journaled (`allow_existing`), a new entry that already holds its password settles the check; the old entry is compared only while the new one is still empty. CalDAV accounts and server connections had a copy of the rule each and now share one, and `reuse` still compares the old entry, because the restored account really uses it.

The rule asks what the keyring holds instead of reading the `credential_applied` row. So it also covers a crash between the keyring write and that row, and an old password that changes during a restore that was never interrupted.

`test_completed_credential_drift_refuses_before_publication` had a `source` case that pinned the old refusal. It is gone and the test is renamed: the review finding behind it (TASK-32005, first Task22 review) was the deleted **new** entry, and that case stays. ADR-126 decision 8 (never overwrite a shared entry) still holds.

Files: tldw_chatbook/Backup_Recovery/credentials.py, Tests/Backup_Recovery/test_replacement.py (server half of the rule) and Tests/Calendar/test_local_caldav_db_and_recovery.py (calendar half), both run by the job of a pull request that changes them, Tests/Backup_Recovery/test_replacement_recovery.py (nightly recovery lane only), Docs/Backup-and-Recovery.md (what to do when Finish refuses).

Verification (macOS, stand-in keyring, scratch profiles only):

- Four of the five new recovery cases failed with `credential_scope_changed` before the change; the fifth, which must refuse, passed before and after. The new lines in the calendar test fail on the old rule, on a fix for servers only, and when an empty new entry is accepted without looking at the old one.
- The Replace test now changes the old server entry right after the new one is written, in a run that goes through and in one cut off before that write is journaled. Both cases fail on the old rule; the first also fails when the rule looks for the new server entry in the wrong place.
- `dev` at 3386f816d3 plus this change: the 53 closest tests pass with the normal time limits. A wide run of 361 backup, recovery, credential and calendar tests gave 320 passed, 2 skipped and 39 failed; the machine was heavily loaded, and all 39 pass with longer time limits.
- `dev` at acb876154a plus this change, longer time limits: 333 tests pass (30 for Replace and later rollback, the five Finish cases, the calendar credential test and three module size files), and `preflight.sh` passes. The seven cases changed after the review were run again on that code.
- Nightly time: the recovery step took 9.2 of its 20 minutes on 2026-12-23 (run 51298308846, four workers). Under the same load on this machine a new case takes about as long as an older one of its file (84 to 132 s against 109 s), and none of the older ones is among that run's 25 slowest durations, which end at 22 s. So the five cases add about 2.5 minutes at most, setup included, even if one worker had to run them all.
- Real app code (`dev` plus the change of TASK-48343, which a CalDAV restore needs): a Replace cut off once its passwords were saved, then the old entry changed. The old code refused Finish; the fixed code finished the same restore, the account uses its new entry with the password from the backup, and the old entry was left alone.

Limits: passwords are saved one after another, so an old entry that changes before its own new entry is written still stops Finish, as intended. Putting the old password back lets it go on (tried live); Roll back is the other way out. The CalDAV half has no effect in the app until TASK-48343 is merged, because staging refuses such a restore before that.

Review: local, by Fable, in place of CodeRabbit and Qodo. The first round found no fault in the rule and five minor gaps, all closed: the two Replace cases above, the server half in a test that the pull request itself runs, an `unreadable` case that deleted the entry it should have kept, and the unmeasured nightly time. It also asked for the paragraph in the guide. The second round confirmed this and corrected two texts: the nightly time above, and which passwords the guide paragraph is about.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
