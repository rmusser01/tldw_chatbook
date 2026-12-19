---
id: TASK-47873
title: Show a readable model name instead of a server file path
status: To Do
created_date: 2026-12-19 21:19
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The model appeared everywhere as '../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf', pushing context and cost off the status strip.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Model ids that are file paths display as a short readable name (file stem), with the full id available on hover/inspect
- [ ] #2 Requests still send the exact id
- [ ] #3 Regression tests cover path-like and ordinary ids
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
