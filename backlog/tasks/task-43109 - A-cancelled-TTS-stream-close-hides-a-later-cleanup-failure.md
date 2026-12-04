---
id: TASK-43109
title: A cancelled TTS stream close hides a later cleanup failure
status: To Do
assignee: []
created_date: '2026-11-29 19:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tts
dependencies: []
priority: low
references:
  - tldw_chatbook/TTS/adapter_types.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`TTSAudioResponse.aclose` runs the stream close and then each cleanup callback, and raises the first error (`first_error or error`). When the stream close is cancelled, a callback that really fails after it is never reported. Found by reading, by TASK-41034's review; not run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A cleanup callback that fails after a cancelled stream close is logged by type, its message redacted, and the cancellation is still what the caller gets; shown red first
- [ ] #2 The uncancelled path is unchanged
<!-- AC:END -->
