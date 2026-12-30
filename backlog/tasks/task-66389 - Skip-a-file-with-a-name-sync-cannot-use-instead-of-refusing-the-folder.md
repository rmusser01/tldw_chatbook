---
id: TASK-66389
title: 'Skip a file with a name sync cannot use, instead of refusing the folder'
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-29 20:55'
labels:
  - bug
  - library
  - notes
  - sync
priority: medium
dependencies:
  - TASK-66197
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library, Notes, "Keep a folder synced", one file or subfolder with a name that sync cannot use makes the check refuse the whole folder. Such a name has a hidden character or a backslash, or a space at the start or end. The most likely case is the invisible file that Finder makes for a folder with a custom icon: the user cannot see it, so "Rename it or move it out" is hard to follow. An emoji with a joiner in a note's name is another one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A folder with such a file or subfolder can be checked, activated and kept in sync; everything else in it syncs in both directions
- [ ] #2 The review lists the entry as a skipped file, with its name in a form that is safe to show and a text that says why and what to do
- [ ] #3 A synced note whose file gets such a name, or whose subfolder does, is not reported as deleted, and syncs again once the name is changed back
- [ ] #4 A synced note's file that really is gone still leads to the deletion review, also when such an entry is in the folder
- [ ] #5 A file or subfolder that cannot be read still refuses the folder, as before
- [ ] #6 No file name reaches the log
- [ ] #7 The user guide describes the new behaviour
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests with the real runtime: setup check, running sync, renamed synced file, renamed subfolder, deleted file beside such a subfolder, subfolder that cannot be listed.
2. Let the folder walk keep the identity of an entry it leaves out because of its name, and of every file below such a subfolder (only for sync, not for Import once).
3. Turn the code into a skipped file in the runtime, held like a link or a file that is too large.
4. Show the name in a safe form on the review page; remove the two texts that said the folder is refused.
5. Update the guide and check it in the real app with an `Icon` file and two notes.
<!-- SECTION:PLAN:END -->
