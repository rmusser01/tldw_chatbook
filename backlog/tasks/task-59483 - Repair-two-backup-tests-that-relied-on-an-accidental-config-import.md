---
id: TASK-59483
title: Repair two backup tests that relied on an accidental config import
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-29 19:10'
labels:
  - tests
  - backup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two backup tests have failed in every nightly run since 2026-12-25. Pull requests do not run them, so nobody saw it.

- `Tests/Backup_Recovery/test_builtin_later_snapshot.py::test_fresh_process_rederives_finite_sources_and_executes_later_rollback` stops at `assert set(storage._startups)=={startup_key}` in its child script.
- `Tests/Backup_Recovery/test_profile_pet_roundtrip.py::test_each_profile_keeps_its_own_pets_through_backup_and_isolated_restore` stops with `PrivatePathError: unsafe_parent: missing_parent` when its seed step opens the workspace database.

One is about the start-up admission of storage, the other about a missing data folder. Either could be a real fault in the app, so the cause has to be known before anything is changed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each test it is recorded whether the test or the app was wrong, and why
- [ ] #2 It is recorded whether a real user's backup or restore can meet the same missing-folder refusal
- [ ] #3 Each test fails on `dev` before the change and passes after it
- [ ] #4 The later rollback test passes whether or not its imports load the configuration
- [ ] #5 The other tests that use the changed helper still pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Print what the start-up registry holds, and trace who creates the data folder, on the last green commit, on the merge of PR 3345 and on `dev`.
2. Decide from that which side is wrong.
3. Check with product code only whether a user's backup or restore can meet the refusal.
4. Repair the wrong side, then run both tests before and after the change, and the other users of the changed helper.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Both tests were wrong; the app was not.** They relied on a `config` import that they never asked for.

Until 2026-12-24, importing the backup test helpers also loaded `tldw_chatbook.config`: `test_held_sqlite_rollback` and `test_operational_owners` import `test_core_owners`, that imports `Chunking._template_conversion`, and `Chunking/__init__.py` pulled in `Chunk_Lib`, the prompt resolver and `config`. PR 3345 (commit 40dc6c053a) made the exports of `Chunking` lazy. That was on purpose, and `test_mobile_chunking_import.py` pins it. Importing `config` does two things these tests needed without saying so:

- It enrols the process for storage (`admit_startup`). The child script of the later rollback test demanded exactly one such admission. Now `storage._startups` is empty, and there is no lease and no hold. That is the right state for this child: a real recovery process (`launcher.recovery_main`) runs before any configuration.
- It creates `<data_dir>/<user>`. In the pets test the three main databases sit in another folder, so nothing else creates this one, and opening the workspace database is refused with `missing_parent`.

Measured with small probes on macOS: the last green commit (f01a234cdb) has one admission and the folder; the merge of PR 3345 (344aeac73f) and `dev` (88764bf709) have neither.

**Changes**

- `Tests/Backup_Recovery/test_builtin_later_snapshot.py`: the child gives a start-up admission back if its imports started one, and then checks as before that nothing is held. More than 20 test files already do it this way.
- `Tests/Backup_Recovery/test_capture_service.py`: `_populate_required_dependencies` creates the folder of the workspace, agent run and file notes databases, as it already did for the three main ones.

**Can a user's backup or restore meet the refusal?** No. Checked with app code only:

- Importing `config` creates the folder, and `get_workspaces_db_path()` creates it again if it is deleted while the app runs. Every caller of `open_profile_storage` takes its paths from there.
- A backup of a profile whose data folder is missing lists the three databases as unavailable and ends in `capture_review_required`.
- No recovery adapter opens a database without checking first that the file exists.
- A custom database path in a folder that does not exist is still refused, by design (ADR-029).
<!-- SECTION:NOTES:END -->
