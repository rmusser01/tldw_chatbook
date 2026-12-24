---
id: TASK-47850
title: Offer only the reasoning-effort levels the server accepts
status: To Do
created_date: 2026-12-19 21:09
labels:
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Providers & Models offered none/low/medium/high/xhigh for llama.cpp while the server's /props chat_template_caps listed reasoning_effort_levels low/medium/xhigh and rejected minimal/high/max. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the server reports accepted reasoning-effort levels, the selector offers only those (plus Inherit)
- [ ] #2 When nothing is reported, today's list is unchanged
- [ ] #3 Regression test covers both cases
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
