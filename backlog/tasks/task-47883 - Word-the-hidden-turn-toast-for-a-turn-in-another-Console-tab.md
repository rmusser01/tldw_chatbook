---
id: TASK-47883
title: Word the hidden-turn toast for a turn in another Console tab
status: To Do
created_date: 2026-12-19 21:23
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'A Console turn failed while hidden. Return to Console to review.' appeared while the user was on the Console (the turn was in another tab); copy at Chat/console_runtime.py:1810, trigger deliberate (TASK-34100.5 AC#8). Pinned by Tests/UI/test_console_turn_attention.py::test_terminal_notice_is_sanitized_severity_aware_and_retries_after_failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the Console is on screen the toast names the other tab instead of 'Return to Console'
- [ ] #2 Pinned test is updated deliberately
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
