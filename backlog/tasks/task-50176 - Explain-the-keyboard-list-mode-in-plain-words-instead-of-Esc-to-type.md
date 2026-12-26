---
id: TASK-50176
title: Explain the keyboard list mode in plain words instead of 'Esc to type'
status: To Do
created_date: 2026-12-26 15:54
labels:
- console
- ux
- copy
- keyboard
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. When the transcript has keyboard focus the Console shows 'Esc to type' (critique, first-timer persona). A first-timer does not know they left the composer, what mode they are in, or that letter keys now act on messages, which is how a typed word became Regenerate and Edit in the walkthrough. Today's 'Transcript keys · Esc to type' hint came from TASK-33622.4.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While the transcript list mode is active, the Console says in plain words that letters act on the selected message and how to get back to typing
- [ ] #2 The hint disappears when typing goes to the composer again
- [ ] #3 A test pins the hint's text in list mode and its absence in the composer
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
