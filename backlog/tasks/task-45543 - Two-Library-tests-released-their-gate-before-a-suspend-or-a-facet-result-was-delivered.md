---
id: TASK-45543
title: Two Library tests released their gate before a suspend or a facet result was
  delivered
status: Done
created_date: 2026-12-07 21:34
labels:
- tests
- follow-up
- flaky
priority: medium
updated_date: 2026-12-07 21:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-07 nightly failed two Library tests that pass alone. test_a_screen_suspend_and_resume_drops_a_waiting_submit (also red on 12-05) switched tabs away and back and released the held check once host.screen flipped. ScreenSuspend is a queued message, so the screen could still be unsuspended when the check landed, and it imported. test_library_media_durable_mutation_gates_and_refreshes_applied_scope[False] waited for the facet call count, which the fake records when the call starts; type_options is applied later, so the assertion could still see ('document', 'video').
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The suspend/resume test releases its check only after the screen has handled both its suspend and its resume
- [x] #2 The durable-mutation test asserts facet options only after the facet result has been applied
- [x] #3 Each fix has a forced-delay reproduction that fails before it and passes after it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace event order around each failing assertion; reproduce by delaying the late side.
2. Make each test wait for the delivered state before acting or asserting.
3. Prove each fix with the same delay against the original and the fixed test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only.

- `Tests/UI/test_library_ingest_tilde_path_and_enter_waits.py`: after switching away, wait for `screen._library_screen_suspended` (set by `on_screen_suspend`); after switching back, wait for it to clear (`on_screen_resume`), then release the held check. A 6-run trace showed `ARM, RESUME, SUSPEND, DISARM`: the suspend handler ran after the test had already flipped back. `_library_ingest_submit_may_fire` never reads the flag, so waiting on it cannot hide a real drop-after-resume bug. Control: with a 0.4 s sleep in `on_screen_suspend`, the original failed with CI's "imported after a suspend/resume" and the fixed test passed.
- `Tests/UI/test_library_shell.py`: the post-delete refresh wait also requires `not controller.facet_loading`. The fake records `type_calls` when the call starts, and `type_options` is applied after it returns. The following assertion still proves the refresh: the delete removes the only document row, so ('video',) appears only once the refreshed facets are applied. A wait clause on that exact value was dropped so the assertion keeps its meaning. Control: with a 0.3 s sleep after the fake records the call, the original failed 2/2 on CI's `('document', 'video') == ('video',)` and the fixed one passed 2/2.

Evidence: the ingest file passed 6 of 6 whole-file runs, and the shell node passed 6 of 6 runs (2 params each). The whole `test_library_shell.py` file at `-n 6`: 867 passed and 2 failed. Both failures also fail on dev a5d53f5798 alone and serially (3 of 4 runs), and both are owned: `test_library_shell_note_save_then_back_refreshes_list_title_and_age` by TASK-32503, `test_library_shell_blank_note_autosaved_then_emptied_still_gcs_on_back` by TASK-32185.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
