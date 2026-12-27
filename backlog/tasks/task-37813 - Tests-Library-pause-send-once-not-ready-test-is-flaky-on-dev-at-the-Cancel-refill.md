---
id: TASK-37813
title: 'Tests: the Library-pause ''send once, provider not ready'' test is flaky on dev at the Cancel refill'
status: Done
assignee:
  - '@claude'
created_date: '2026-10-29 18:10'
labels:
  - tests
  - flaky
  - console
dependencies: []
references:
  - >-
    backlog/tasks/task-33621.20 -
    Console-Automatic-Library-retrieval-outcome-is-never-shown-and-a-cold-start-timeout-jams-the-conversation.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_library_pause_recovery.py::test_send_once_with_a_provider_that_is_not_ready_never_jams_the_chat` comes from TASK-33621.20. It failed 3 of 4 isolated runs on dev 38c9d2edcf on a loaded host (2026-10-29, load around 8-12). Each failing run timed out at `await until(lambda: composer.draft_text() == FIRST)` after the card's Cancel send on the re-paused (DESTINATION_CHANGED) send; the passing runs took about 9 s and the failing ones about 23 s.

The TASK-33621.17/.18 branch fails it at the same rate (2 of 4). That branch does not change the shelf-releasable Cancel path.

The test is not in the UI PR gate census, but it reads as a regression in any head-versus-dev comparison of that file. Find whether the refill is lost (a product race between the Cancel's draft write-back and the Console sync) or only slow (the wait is too short), and fix whichever it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the missing or late refill is identified and recorded on this task
- [x] #2 The test passes 20 of 20 isolated runs on a loaded host
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the draft writes around the card's Cancel to tell a lost refill from a slow one.
2. Fix with TASK-33621.143 if the cause is shared, then repeat the test 20 times under load.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: shared with TASK-33621.143.** The refill was neither lost nor slow. The message never left the composer while the card sent it, so the test's wait for the text after Cancel was already true, and the next assertion read the store before Cancel had run. TASK-33621.143 makes the card take the message out, and put it back when the send pauses again.

**Test.** It now also waits for the text to return after the re-pause, and for the pause itself to end after Cancel. The original assertions are unchanged.

**Runs.** 20 of 20 separate runs passed at host load 66-134 (2026-12-25).
<!-- SECTION:NOTES:END -->
