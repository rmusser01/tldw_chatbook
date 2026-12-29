---
id: TASK-47891
title: Keep '/' and letter hotkeys from stealing typing in Settings
status: To Do
created_date: 2026-12-19 21:26
labels:
- settings
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). In Settings '/' jumps to the category filter unless an Input/TextArea is focused (UI/Screens/settings_screen.py:34885-34902) and each further '/' selects all; typing in Providers with no focus triggered 't' = Test; after Escape, Tab did not move focus into the form ('Focused setting: None').
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 '/' opens the filter only when focus is in the rail or nowhere editable
- [ ] #2 Single-letter hotkeys do not fire while a value is being edited, and Tab after Escape moves into the form
- [ ] #3 Pinned tests (test_slash_refocus_selects_existing_filter_text, test_slash_in_one_pane_mode_opens_the_rail_with_its_filter) still hold or are updated deliberately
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
