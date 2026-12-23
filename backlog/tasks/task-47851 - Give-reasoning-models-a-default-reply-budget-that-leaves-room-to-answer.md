---
id: TASK-47851
title: Give reasoning models a default reply budget that leaves room to answer
status: To Do
created_date: 2026-12-19 21:10
labels:
- providers
- agents
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Max tokens defaults to 4096 for every model; a llama.cpp reasoning model spent all of it on reasoning_content and returned no reply (finish_reason length). The server advertises reasoning support (chat_template_caps supports_reasoning_effort, reasoning_content deltas). Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A model known to reason (server-reported capability or observed reasoning output) gets a default Max tokens large enough to think and answer, bounded by the known context window
- [ ] #2 An explicit user Max tokens is never overridden
- [ ] #3 Regression tests cover reasoning and non-reasoning defaults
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
