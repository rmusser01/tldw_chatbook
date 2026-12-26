---
id: TASK-47863
title: Keep typing in the composer after clicking a transcript message
status: To Do
created_date: 2026-12-19 21:15
labels:
- console
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Clicking a message focuses ConsoleTranscript (no FOCUS_ON_CLICK override), so typed letters fire bare-letter message actions (Widgets/Console/console_transcript.py:2813-2826): typing 'Projects' ran r = Regenerate (a paid call) and e = Edit. ADR-299 keeps the letters for keyboard list mode; the defect is the click path. Widgets/Console/console_session_surface.py:161 already sets FOCUS_ON_CLICK = False.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A click selects a message and shows its actions without moving keyboard focus out of the composer
- [ ] #2 Keyboard list mode (F6 / j / k) and its letter actions keep working
- [ ] #3 Regression test: click a message, type prose, the text lands in the composer and no action fires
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
