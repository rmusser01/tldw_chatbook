---
id: TASK-49707
title: Retry anyway fails in the same app session while Canvas is on
status: To Do
assignee: []
created_date: '2026-12-26 06:30'
labels:
  - console
  - canvas
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a reply cannot be closed after a failure, its chat offers Retry anyway or Discard. With Canvas on, which is the default, Retry anyway fails every time in the same app session: the user reads "Response recovery failed. Try again or discard.", nothing is sent, and the cause is not logged. Discard is then the only choice that works. With Canvas off, the same Retry is sent and its reply finishes.

Found in the running app while checking TASK-49402, which does not touch Canvas. The error is `canvas_assistant_owner_already_registered`, raised when the retry registers a Canvas run for a reply that the failed attempt's run still seems to own. How that ownership should end was not investigated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With Canvas on, Retry anyway sends the request after the write that closes a reply failed, in a saved chat and in a temporary one
- [ ] #2 Canvas revisions made by the first attempt are neither lost nor duplicated by the retry
- [ ] #3 A recovery action that fails leaves its cause in the log, without conversation text
<!-- AC:END -->
