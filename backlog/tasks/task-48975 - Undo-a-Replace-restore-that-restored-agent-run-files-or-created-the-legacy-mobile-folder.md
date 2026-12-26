---
id: TASK-48975
title: Undo a Replace restore that restored agent run files or created the legacy mobile folder
status: Done
assignee: []
created_date: 2026-12-24 21:20
updated_date: 2026-12-24 21:20
labels:
- backup
- mobile
priority: high
dependencies:
- TASK-48474
references:
- tldw_chatbook/Backup_Recovery/later_rollback.py
- tldw_chatbook/Backup_Recovery/restore_groups.py
- Tests/Backup_Recovery/test_rollback_restored_run_files.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Replace restore, **Review later rollback** is meant to undo it. It refuses with `local_snapshot_absence_unclassified` as soon as the backup held agent run files, because the restore puts those files in an `inert-…` review folder that the rollback does not recognize. Ordinary profiles are affected, not only those with legacy mobile history. The safety copy itself is sound.

Two related refusals concern legacy `--serve` history. The rollback also refuses when the restore created the profile's `mobile` folder. And a Replace of selected groups refuses with `selected_absence_mapping_required` when only the target profile has legacy history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A later rollback succeeds after a replacement that restored agent run files, in a profile without legacy mobile history
- [x] #2 The review folder of restored run files is left as it is, also when the user changed or removed it
- [x] #3 A later rollback succeeds after a replacement that created the `mobile` folder, in the same profile and in another one
- [x] #4 A replacement of selected groups succeeds when only the target has legacy history, and its later rollback brings that history back
- [x] #5 A restored folder that is not exactly one of these two is still refused
- [x] #6 `Docs/Backup-and-Recovery.md` describes the behavior
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the three refusals over the real service, each in its own profile.
2. `later_rollback.py`: recognize the review folder by its owner, its generated name and its place outside the profile, and leave it out of the undo.
3. `later_rollback.py`: name the databases of a created `mobile` folder one by one, after checking that the folder is the published one, and let the existing created-file proof decide about each.
4. `restore_groups.py`: match a legacy database only at its fixed place in the matched profile.
5. Test the refusals that must stay, then update the documentation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three refusals were real, and each is fixed. `Tests/Backup_Recovery/test_rollback_restored_run_files.py` runs a backup, a Replace and its later rollback over the real service in four profiles. Every case fails on the code before this change and passes after it.

**Agent run files (`later_rollback.py`).** The new `_rollback_publications` recognizes the review folder by its owner (every member belongs to `agents.history`), its generated name and its place outside every known storage path, and leaves it alone. It stays on purpose: it lies outside the profile, it is for the user to read or remove, and an undo should not depend on what they did there.

**A created `mobile` folder (`later_rollback.py`).** The archive gives each database its own root, but the folder is published as one unit that no inventory row names. After checking that the folder is the published one, the function names its databases one by one, and the existing checks for created files decide about each. Each database must still be the one that was installed (`installed_paths` in the journal records its identity); one that was swapped is refused, like every other created file.

**Legacy history only in the target (`restore_groups.py`).** A replacement of selected groups now matches a legacy database at its fixed place in the matched profile and retires it like any other recorded absence. Later rollback brings it back.

**What still refuses.** `Tests/Backup_Recovery/test_rollback_publications.py` covers folders with another name, owner or member, a review folder that a profile uses, a replaced `mobile` folder, a link or another file in place of a database, and any other file in the publication. `test_selected_owner_absence.py` covers a legacy database that is not at its fixed place. One refusal is kept and documented: while a run folder that the restored legacy history names is missing, the profile cannot be saved completely, so a new backup and the later rollback both refuse. An empty folder in that place is enough.

**Seen on the way, not changed here.**
- A later rollback also refuses after a restore that created the `chat_dicts` folder.
- A replacement of selected groups in a different profile that already has a `tool_sandbox` folder refuses with `selected_absence_mapping_required`, also without legacy history, because the ids of run folders are made from their paths.

**Code review.** A local review found that the first version took the identity of a database from the live file and so accepted a swapped one, and that nothing tested the promise that the undo keeps later writes. Both are fixed: the `new-computer` case now writes to a restored database after the restore, leaves the change in the `-wal` file, undoes the restore and then undoes the undo.

Modified: `later_rollback.py`, `restore_groups.py`, `Docs/Backup-and-Recovery.md`, `test_selected_owner_absence.py`, `test_mobile_consolidation_preview.py`. Added: the two test files.
<!-- SECTION:NOTES:END -->
