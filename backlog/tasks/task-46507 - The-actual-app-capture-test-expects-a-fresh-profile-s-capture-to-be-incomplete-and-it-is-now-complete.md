---
id: TASK-46507
title: The actual-app capture test expects a fresh profile's capture to be incomplete, and it is now complete
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.** `Tests/Backup_Recovery/test_runtime_complete_capture.py::test_actual_app_captures_voice_and_reference_bytes_before_packaging` fails at `_LIVE` script line 64, `assert not preview.complete`, commented "Keep the fresh application's genuine missing/unavailable sources visible". On the current tree the fresh app's first `preview_capture` is complete. Later product work evidently made a fresh profile capture complete, but the commit that did it was not identified.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The actual-app capture test asserts the completeness a fresh profile's capture is meant to have now, and cites the change that made it complete
- [ ] #2 The test asserts the current, intended completeness of a fresh profile's capture and still proves the voice and reference bytes are captured before packaging
<!-- AC:END -->
