---
id: TASK-47865
title: Copy or save a single code block from a reply
status: To Do
created_date: 2026-12-19 21:15
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Copy copies the whole message (Chat/console_message_actions.py:1239-1244); More… offers Open in Canvas only for html/mermaid fences (:775-783); nothing copies or saves one code block.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 More… offers Copy code N and Save code N… for each fenced block, reusing the existing fence parser
- [ ] #2 Save writes through the existing path validation and reports the saved path
- [ ] #3 Regression tests cover copy and save for an untagged and a tagged fence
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
