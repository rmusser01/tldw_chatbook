---
id: TASK-47866
title: Show a written file's path with open and reveal actions
status: To Do
created_date: 2026-12-19 21:16
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). After fs_write succeeded the transcript showed 'wrote 1760 characters', a sha256 and a size, but no folder path and no way to open the result; the model told the user to 'double-click it in your file manager'.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A successful file write shows the full path and actions to open it (browser for .html, default app otherwise) and to reveal it in the file manager
- [ ] #2 Hashes and byte counts move behind a details toggle
- [ ] #3 Regression tests cover the result card and the actions' commands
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
