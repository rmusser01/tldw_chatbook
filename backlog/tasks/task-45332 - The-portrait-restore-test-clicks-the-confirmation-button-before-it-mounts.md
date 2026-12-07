---
id: TASK-45332
title: The portrait restore test clicks the confirmation button before it mounts
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 22:15'
updated_date: '2026-12-06 22:15'
labels:
  - follow-up
  - tests
  - flaky
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Backup_Recovery/test_portrait_performance_restore.py::test_native_full_profile_preserves_six_frames_on_fresh_open` failed in both of its first CI runs (47698098943, 47698606449, the light tier on #4020 and #4021). The open child reported `open_profile` failed at `opening_profile` with `backup_operation_failed`. No lane had run the file before, and it passed on macOS. The red blocks #4020 and #4021 in the merge queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is named with evidence from a Linux reproduction
- [x] #2 The test waits for the confirmation button itself, not only the dialog screen
- [x] #3 The test passes on Linux where it failed before
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause (a test race, not a product bug).**
- Reproduced in a CI-like `ubuntu:26.04` container (SQLite 3.46.1, Pillow 13.0.0, user `runner`, umask 022): 4 of about 20 runs failed with CI's exact signature, never under `-n`.
- The open child's `_CHECK` waited for `isinstance(app.screen, ConfirmationDialog)`, which is true as soon as the dialog is pushed and before its children mount. The next line, `query_one('#confirm-button')`, then raised.
- The exception left `async with app.run_test(...)`, whose `__aexit__` hung on the live dialog. The reader in `child()` (`Tests/ProductionApp/test_backup_restore_end_to_end.py`, `subprocess.run(timeout=45)`) was then killed with an empty `ui-child.log`, and `start_open_profile` recorded the generic `backup_operation_failed`.
- Evidence: marker prints stopped at the `query_one` line, an asyncio task dump showed `main` parked at the `async with` with the dialog's pump alive, and `ui-child.log` was 0 bytes at about 45 s. The raw `NoMatches` traceback was not captured, because the hang hides it.

**Fix.** The wait now also requires `#confirm-button` to be mounted. Linux: 8 of 8 green with the fix, which is weak evidence at a failure rate of about 1 in 5 (it proves little by itself); the evidence is the marker prints and the asyncio task dump above, which place the hang at the `query_one` line. The wait now requires the button to be mounted (`Widget.is_mounted`), not only queryable. macOS: green before and after.

**Ruled out:** the round-33 diff (its only change to the shared journey is inside `if credentials:`; this test passes `credentials=False`), Pillow 13, and CI's minimal install (both green on macOS). Two container traps gave different, false reds: umask 002 under `su runner` (`unsafe_parent: shared_writable_parent`) and a uv Python without pip.

TASK-45333 records the follow-up: make the shared open script fail fast with the child's traceback.
<!-- SECTION:NOTES:END -->
