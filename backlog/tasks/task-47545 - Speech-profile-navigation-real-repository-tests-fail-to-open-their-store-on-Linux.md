---
id: TASK-47545
title: Speech profile navigation real-repository tests fail to open their store on Linux
status: To Do
assignee: []
created_date: '2026-12-18 03:31'
labels:
  - testing
  - tts
  - linux
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Linux CI, ten tests in `Tests/UI/test_speech_profile_navigation.py` fail at `repository.open()` in their `_real_openai_profile_service` helper with `ProfileRepositoryError: TTS profile repository failed: operation_failed`. The traceback runs through `profile_repository.py`'s `open` to `_raise_operation_error`. The rest of the file passes there, and the whole file passes on macOS: 36 passed, 2026-12-17, on #4257's branch head 7a1e913bc4, the merge queue's rebase onto dev 0416b4abdb.

Found when PR #4257 (TASK-47110) put the file in UI Fast Lane 13. The merge queue's required check then failed twice on the same ten tests (run 50119454291, job 154575555204), and #4257 was evicted. The file was taken back out of the lane in #4257, so it runs only in the nightly whole-tree run.

Tests hidden from a PR lane on Linux can hide a real Linux failure to open the TTS profile store. The pytest short traceback drops the chained cause, so the underlying error is not known yet.

Failing tests:
- `test_real_profile_verification_reconciles_on_library_remount`
- `test_profile_return_does_not_steal_focus_after_user_input`
- `test_edited_profile_cannot_publish_stale_verified_result`
- `test_deleted_profile_discards_verified_result_and_selection`
- `test_mismatched_sample_never_updates_real_profile_row`
- `test_profile_test_cancel_retires_context_and_restores_library`
- `test_stale_profile_completion_retires_context_without_verification`
- `test_deleted_profile_completion_retires_context_without_verification`
- `test_profile_test_context_retires_when_screen_unmounts`
- `test_out_of_order_superseded_callback_cannot_consume_newer_context`
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The underlying cause of the Linux open failure is named, with the chained exception captured on Linux (CI or ubuntu:24.04 on ext4).
- [ ] #2 The ten tests pass on Linux and macOS. If the cause is in the product, a product fix is pinned by a test that fails before it.
- [ ] #3 `test_speech_profile_navigation.py` is back in a PR lane, and that lane's run is green on Linux.
<!-- AC:END -->
