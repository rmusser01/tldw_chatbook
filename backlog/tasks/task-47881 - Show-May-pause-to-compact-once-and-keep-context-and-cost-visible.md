---
id: TASK-47881
title: Show 'May pause to compact' once and keep context and cost visible
status: To Do
created_date: 2026-12-19 21:22
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The status strip showed 'May pause to compact' twice (run chip, chat_screen.py:17517-17521; context chip, console_context_controls.py:802-806) and overflowed at 211 and 235 columns, hiding context and cost. Pinned by Tests/UI/test_console_compaction_hold_flow.py and test_console_compaction_forecast.py.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The note appears once
- [ ] #2 Context and cost stay visible at 211x44 and 235x52 with a long model name
- [ ] #3 Pinned tests are updated deliberately; chat_screen.py does not grow past its budget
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
