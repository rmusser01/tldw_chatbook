---
id: TASK-47854
title: Keep the Console responsive while a long reasoning block streams
status: To Do
created_date: 2026-12-19 21:11
labels:
- console
- performance
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). While a multi-minute thinking block streamed, a click on Workspaces ▸ New took effect about 10 s later. Measure first (CLAUDE.md performance rules); Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Input latency while a long reasoning block streams is measured before and after, with the method recorded
- [ ] #2 Clicks and keys during a long thinking stream are handled within 250 ms at 235x52
- [ ] #3 A regression or benchmark guard covers the fixed path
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
