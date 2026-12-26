---
id: TASK-50177
title: Trim the Console cockpit's always-visible chrome for a first build
status: To Do
created_date: 2026-12-26 15:54
labels:
- console
- ux
- layout
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. The cockpit shows a 17-destination nav, voice toggles in the header, a rail of about 20 items, a status strip that overflows at 235 columns and a 12-item footer (critique Design Health row 8). The Build view covers the folder path, but a user who stays in the cockpit still has to read past all of it to find the next step.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The header shows voice controls only when voice is set up
- [ ] #2 The status strip fits at 160 columns without overflowing
- [ ] #3 The rail and footer counts are re-measured, every item kept is needed for a first build or moves behind an overflow, and the before and after counts are recorded in Implementation Notes
- [ ] #4 A test pins the header without voice controls on a profile with no voice setup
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
