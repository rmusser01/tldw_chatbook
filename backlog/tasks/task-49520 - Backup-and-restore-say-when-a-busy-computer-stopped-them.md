---
id: TASK-49520
title: Backup and restore say when a busy computer stopped them
status: Done
created_date: 2026-12-26 02:30
assignee:
- '@claude'
labels:
- backup
- reliability
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chatbook checks each database in a small helper process before opening it, and gives that check five seconds. On a very busy computer the check can take longer. Create backup, Replace and later rollback then stop with "Review the selected file and local folders, then try again." That advice is wrong: nothing is wrong with the file or the folders. The user is not told that waiting is enough, or that their data was left alone.

Seen on a loaded Mac while checking PR #4432: one Replace and one later rollback stopped this way while the backup was still being unpacked and checked, before anything was replaced.

Often the timeout was hidden first. Listing a profile's data checks many databases, and any error there marked the profile as unavailable. So a slow check during Review looked like missing data, and during a backup it stopped with "scope_changed". On a new profile, 120 of the 192 checks in one backup were hidden this way.

The same timeout can also arrive just after a Replace has finished, when Chatbook checks Personal Context's key. The finished Replace is then reported as failed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Replace whose database check times out while the backup is being unpacked and checked ends as failed with its own issue code, changes no stored data, and can be run again successfully in the same session.
- [x] #2 The message says the computer was too busy, that nothing saved was changed, and to try again when it is less busy. It is shown only where that is true.
- [x] #3 A Replace that has finished is not reported as failed because the Personal Context key check timed out; it says the key could not be checked.
- [x] #4 When the check of the restored data times out after a Replace or a later rollback has put it in place, the previous data is put back and the message says so.
- [x] #5 Every other error maps to the same code as before, and an operation that needs recovery still says so.
- [x] #6 No database check in Review or Create backup hides a timeout as unavailable, changed or damaged data.
- [x] #7 The helper's time limit and checks are unchanged.
- [x] #8 The backup guide describes the message.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests in which the real helper process runs out of time: during a Replace's staging, after its data is in place, and during the key check after a restore. Watch them fail.
2. Map the helper's timeout to a new code in `recovery_service.issue_code`, with its own message. Use a second code where a Replace put the previous data back.
3. Let the key check answer "could not be checked".
4. Update `Docs/Backup-and-Recovery.md`.
5. Added after a live run showed "scope_changed" instead of the new message: time out one check per code path in a real review and a real capture, and let the timeout through wherever it was hidden.

No automatic retry. ADR-125 says a timeout refuses the preparation, and trying a check twice would double its limit. Starting the operation again is the user's choice, and the message says when it is safe.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
`issue_code` maps the helper's timeout to `database_check_timeout`. The message can say that nothing saved was changed, because a Replace or later rollback that has swapped data does not end with that code:

- `replace()` checks the restored data once it is in place. If that times out, it puts the previous data back and now raises `replacement_check_timeout`, with its own message, instead of `replacement_rolled_back`, which reads as a generic failure.
- From the start of the safety copy, a timeout that leaves the operation pending ends in `recovery_required`. **Finish recovery** always reports that when it fails, as before.

These places turned the timeout into something else and now let it through:

- `inventory.discover`: "discovery_failure", then "scope_changed" in a backup. This was the common case.
- Persona Visual's four asset checks, the recovered media check and the speech store check: missing or damaged data.
- `check_preserved_group_paths`: a moved path.

`verify_restored_key` now answers "could not be checked", which its message already described, for every failure of the helper. Before, a finished Replace was reported as failed. The recovered media list and asset review name the busy computer too, and the command line prints both messages next to their codes.

The helper, its limit and its checks are unchanged. There is no automatic retry (see the plan), so on a very busy computer the same backup can stop again.

**Tests.** `test_slow_database_check.py` starts the real helper and gives it a limit it cannot meet. One test does that for every code path that checks a database in a review. The same sweep over a whole capture takes over five minutes, so it was run by hand and is not in the suite: all 28 paths outside the inventory report the timeout. On unchanged dev one of them, the speech store, did not. It now has a direct test.

**Live check.** In the real app on a throwaway profile, a backup with slowed checks showed the new message, and the next one finished with a verified archive. The recovered media list showed it too, and opening the list again worked.

**Failures that are also on unchanged dev.** Of the backup, recovery, structure and backup screen tests run for this change, nine fail, and the same nine fail without it:

- Six in `test_preserved_absent_scope.py` and `test_preserved_group_paths.py`, with `preserved_group_path_changed:workspaces` (TASK-48535).
- `test_capture_service.py::test_public_capture_includes_legacy_mobile_and_referenced_artifact`, with `mixed_owner_schema_versions` (TASK-48474).
- `test_builtin_later_snapshot.py::test_fresh_process_rederives_finite_sources_and_executes_later_rollback`.
- `test_backup_restore_destinations.py::test_a_suspended_screen_still_gets_its_summary_update`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
