---
id: TASK-80347
title: Keep every staged attachment when the Console is rebuilt
status: Done
assignee:
- '@claude'
created_date: '2027-01-01 17:05'
labels:
- bug
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore on an unsent message puts its files next to the ones already staged, so a chat can hold more than five. If the hidden Console had stopped after an error, coming back builds a new one, and that one kept only the first five files and dropped the rest without telling the user.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A chat with more than five staged attachments still has all of them, in order, after the user leaves the Console and comes back, whether the Console was kept or rebuilt
- [x] #2 After a rebuild, an attachment staged after the user left is still there, and one that was sent meanwhile is not staged again
- [x] #3 Attaching a file is still refused, with its message, once five are staged
<!-- AC:END -->

## Implementation Plan

1. Reproduce in the real app through the Console screen, with the Console kept and with it rebuilt.
2. Leave the staged attachments in the chat store, which outlives the screen, instead of refilling them from the saved list.
3. Update the User Guide and run the related tests, preflight and the Ruff gate.

## Implementation Notes

A rebuilt Console refilled the chat store from a list saved when the user left, and stopped at the attach limit of five. The store outlives the screen, so it already held the right files. `_adopt_console_pending_attachments` now only releases that list and settles a finished image edit; the store is left alone. The same change keeps a file staged after the user left and stops a sent one from being staged again.

- An ordinary leave and return never lost anything: the Console is kept and nothing is refilled. Only a Console that died while hidden, and was built again, lost files.
- The attach limit of five and the send path are unchanged.
- Files: `UI/Screens/chat_screen.py`, a docstring in `Chat/console_runtime.py`, `Tests/UI/test_console_pending_attachment_stash.py`, `Docs/User_Guide/console/attachments-images-voice.md`.
- Verified 2027-01-02 on `dev` b63e4a8d8f: the two rebuild tests fail on the old code (5 of 7 files left; the sent file staged again) and pass now.
- Already red on `dev`, not caused here: four tests in `Tests/UI/test_screen_reuse.py` when run alone (`raw_source_selection_changed`), and the 0.5 s stopwatch in `test_mounted_console_unmount_times_out_hung_refresh_and_repairs_on_resume`, which fails at random on the old code and never calls the changed method.
