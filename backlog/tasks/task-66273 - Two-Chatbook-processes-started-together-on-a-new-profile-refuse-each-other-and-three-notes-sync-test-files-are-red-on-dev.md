---
id: TASK-66273
title: >-
  Two Chatbook processes started together on a new profile refuse each other,
  and three notes sync test files are red on dev
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 21:45'
labels:
- bug
- backup
- notes
- tests
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When two Chatbook processes start at the same moment on a new profile, one of them usually exits with "Recovery required: bootstrap_creation_unsettled" (or `recovery_scope_uncertain`, or `storage_admission_unavailable`). In a narrower case the profile is left so that no later start works at all. `test_notes_sync_coordinator_process.py` found this and was red for it, but pull request checks do not run that file for most changes.

Two more notes sync test files are red on dev and hide what they would catch: `test_notes_sync_cutover.py` and `test_library_notes_files_sync_journey.py`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Processes that start together on a new profile are no longer refused because one of them is still creating the recovery control folder
- [x] #2 No interleaving of two first starts leaves a profile that refuses later starts
- [x] #3 A first start that was really interrupted still refuses, with the same reason and with its evidence untouched
- [x] #4 A settled control folder with a damaged registry or a lost marker is still refused without a wait
- [x] #5 The legacy sync guards pass on dev and still fail when a retired handler or another legacy setting read comes back
- [x] #6 Each of the three test files passes when it runs alone, three times in a row
- [x] #7 The two companion test files that the pull request's light check now picks, and that were red on dev, pass and still notice a folder that stays open
<!-- AC:END -->

## Implementation Plan

1. Reproduce each group on untouched dev, and find out with real processes whether the app itself is hit.
2. Write tests that stop a first creation at every durable step and let a second start arrive; see them fail.
3. Let the second start wait for the first one, and retire its own creation intent when the folder is already settled.
4. Find out whether the names the cutover scan reports are new or legacy, and exempt only the exact new ones.
5. Give the journey file its neighbours' marker and patch the name where it now lives.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The app is hit, so the first test was right.** The app runs `admit_startup()` when `config.py` is imported, and that goes through the same `admission_authority()` as the test. With real processes on untouched dev, 6 of 12 starts were refused. In one order of events the second process created its own creation intent after the first one had settled the folder, failed on mkdir and left the intent behind; every later start of that profile was then refused.

**App fix** (ADR-126, amendment of 2026-12-29):
- `bootstrap.CreationWait` decides after a refusal whether another process may still be creating the control folder. `startup_permission` and `admission_authority` then look again, for at most ten seconds. The checks themselves are unchanged.
- `control_records._ensure` tolerates that the folder appears between its check and its mkdir, and removes its own intent in that case. It looks for the folder before it walks the ancestors, so it never writes into a folder whose creation is still open.
- An interrupted first creation is refused as before, with its evidence kept, after one wait per process. A damaged registry or a lost marker is refused at once.
- The look at the registry holds the registry lock, because Windows cannot replace a file that another process has open. This was found in the review and checked only by simulation: nobody has run this start-up path on Windows yet.

**Tests:**
- `Tests/Backup_Recovery/test_first_creation_race.py` is new. It stops the first creation before every directory flush in turn and lets a second start arrive, and it starts three real processes together. 14 versions of the fix, each broken in one place, are all caught.
- `test_notes_sync_coordinator_process.py` is unchanged.
- `test_config_companion_missing_record_evidence.py` pins the hash of the whole `bootstrap.py` to be sure of its `_records` function. That function is unchanged, so only the hash moved.
- `test_recovery_entrypoints.py` lists every import of `bootstrap.py`; it got a row for `time` from the standard library.
- `test_config_companion_r4_affected.py` (5 tests) and `test_config_companion_post_reuse_drift.py` (1) were red on dev. They import the file with the pinned hash, so the light check of this pull request picks them. They watch who closes a folder or lock, and PR 3345 moved those closes into two helpers. The watchers now accept exactly these two helpers when the function that opened the file calls them; every other check is unchanged.
- `test_notes_sync_cutover.py`: the reported names are new and legitimate (TASK-34000.17, TASK-34000.30, TASK-32251). Each is exempt only in its exact form. Six kinds of returning legacy code were put back one by one, and all were caught.
- `test_library_notes_files_sync_journey.py`: got the `bootstrap_profile` marker of its neighbours. One test patched a name that had moved, which hid that its fake executor was out of date; both now follow the maintained copy in `test_library_note_import_flow.py`.
  Two more tests failed now and then on a busy machine. One pressed a button in the push dialog before the dialog had its buttons. The other could hang for good: the screen awaits the folder check in its own message pump, the test held that check open, and it waited for it with a pilot pause, which needs the same pump. With a delay of 0.3 s in the right place, both old waits failed and both new ones passed.

**After the rebase onto dev f56e9d40ee (2026-12-31):** PR 4457 lists the rows that need attention first (WF7-02), so the attention button in `test_lasting_review_activation_receipt_and_remount_recovery_journey` has number 0 instead of 1. The test follows it. In the same file, two places pressed "Check selection" one pause after typing the destination. On a busy machine the button was still disabled then and ignored the press, so they now wait for the button. PR 4669 has the same lines.

`test_control_reader_keyword_mutation_keeps_fresh_missing_route` compared all keyword defaults of `_control_records`, and PR 3345 added two. It now checks only the one it changes. This is the line of PR 4606, taken over because the light check of this pull request picks the test.

**Not fixed here:** two copies started together on a new profile can still collide after this point, in the first write of `config.toml` (`FileExistsError`), in the scheduled tasks migration (`duplicate column name`) and with `raw_entry_identity_changed`. In every case seen, the next start worked.
<!-- SECTION:NOTES:END -->
