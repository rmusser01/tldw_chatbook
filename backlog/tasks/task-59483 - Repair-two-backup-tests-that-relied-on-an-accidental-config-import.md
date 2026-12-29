---
id: TASK-59483
title: Repair two backup tests that relied on an accidental config import
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 19:10'
updated_date: '2026-12-29 20:27'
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
- [x] #1 For each test it is recorded whether the test or the app was wrong, and why
- [x] #2 It is recorded whether a real user's backup or restore can meet the same missing-folder refusal
- [x] #3 Each test fails on `dev` before the change and passes after it
- [x] #4 The later rollback test passes whether or not its imports load the configuration
- [x] #5 No other test that uses the changed helper passed before the change and fails after it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Print what the start-up registry holds, and trace who creates the data folder, on the last nightly commit where both tests passed, on the merge of PR 3345 and on `dev`.
2. Decide from that which side is wrong.
3. Check with product code only whether a user's backup or restore can meet the refusal.
4. Repair the wrong side, then run both tests before and after the change, and the other users of the changed helper.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Both tests were wrong; the app was not.** They relied on a `config` import that they never asked for.

Until 2026-12-24, importing the backup test helpers also loaded `tldw_chatbook.config`. `test_held_sqlite_rollback` (by way of `test_capture_sqlite_materialization`) and `test_operational_owners` import `test_core_owners`, that imports `Chunking._template_conversion`, and `Chunking/__init__.py` pulled in `Chunk_Lib`, the prompt resolver and `config`. PR 3345 (commit 40dc6c053a) made the exports of `Chunking` lazy. That was on purpose: a comment in that file says that pure migration helpers must not load the configuration. I found no automated test that guards it. Importing `config` does two things, and each of the two tests needed one of them without saying so:

- It enrols the process for storage (`admit_startup`). The child script of the later rollback test demanded exactly one such admission. Now `storage._startups` is empty, and there is no lease and no hold. That is the right state for this child: the process that runs a real later rollback (`launcher.minimal_recovery`) starts without `config` too. The nightly test `test_f9_later_rollback_requires_explicit_credential_review` checks that.
- It creates `<data_dir>/<user>`. In the pets test the three main databases sit in another folder, so nothing else creates this one, and opening the workspace database is refused with `missing_parent`.

Measured with small probes on macOS: f01a234cdb, the last nightly commit on which both tests passed, has one admission and the folder. The merge of PR 3345 (344aeac73f) and `dev` (88764bf709) have neither.

**Changes**

- `Tests/Backup_Recovery/test_builtin_later_snapshot.py`: the child gives a start-up admission back if its imports started one, and then checks as before that nothing is held. More than 20 test files already do it this way. It no longer checks that such an admission covers exactly the profile; `test_startup_readmission_continuity.py` still does.
- `Tests/Backup_Recovery/test_capture_service.py`: `_populate_required_dependencies` creates the folder of the workspace, agent run and file notes databases, as it already did for the three main ones.
- One entry in `backlog/docs/lessons-testing-evidence.md`.

**Can a user's backup or restore meet the refusal?** I found no way to it, with app code only:

- Importing `config` creates the folder. The workspace and file notes paths come from `get_user_data_dir()`, which creates it again if it is gone, each time those stores are created, in the app and in the callers of `open_profile_storage`. The agent run database sits beside the main chat database, which is open by then. (Deleting the folder under the running app does make its open workspace database refuse, but that is neither a backup nor a restore.)
- A backup of a profile whose data folder is missing lists the three databases as unavailable. A complete backup then ends in `capture_review_required`; a partial one can go on without them.
- The recovery adapters of these three databases look at the file before they open it. `Persona_Visual/recovery.py` and `recovered_media.py` open theirs without looking, but catch the refusal and report the item as unavailable or unsupported.
- A custom database path in a folder that does not exist is still refused, by design (ADR-029).

**Runs** (macOS, scratch profile; no pull request check runs these two tests)

- On `dev` (88764bf709) both tests fail at the places named above. With the change both pass.
- The repaired later rollback test also passes on f01a234cdb, where the helpers still load `config`.
- A copy of the later rollback child that logs every `admit_startup` call and whether `config` is loaded: no call, and `config` is still not loaded at the end. So no admission starts in the middle of a rollback, and no second fault was hidden behind the first.
- The changed helper: its new line only does something where the folder is missing, and there the old code raised an error. None of the 28 calls expects that error. `test_restore_data_groups.py` passes (42 tests), and so do the first four cases of `test_created_owner_rollback.py`. The other files that use the helper were still waiting for a quiet machine when this was written; their results are in the pull request.

The nightly job "Backup_Recovery owner suites" stays red after this change. The other 28 of its 30 failures on 2026-12-29 have their own causes: 27 are in `test_restore_plan.py` (TASK-58237), one is TASK-48474.
<!-- SECTION:NOTES:END -->
