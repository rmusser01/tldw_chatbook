---
id: TASK-47864
title: Show a horizontal scrollbar on long code blocks in replies
status: To Do
created_date: 2026-12-19 21:15
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Long code lines in replies look clipped: Textual's MarkdownFence sets overflow scroll hidden with scrollbar-size-horizontal: 0 and the repo never overrides it (Widgets/Console/console_transcript.py:1611).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Console reply code blocks show a horizontal scrollbar when a line overflows
- [ ] #2 The CSS bundle is regenerated and preflight passes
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
