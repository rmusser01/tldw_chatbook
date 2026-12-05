---
id: TASK-44203
title: Make mobile conversation, note and media rows operable from the keyboard
status: Done
created_date: 2026-12-02 17:08
priority: medium
references:
- tldw_chatbook/Web_Server/static/mobile/app.js
- tldw_chatbook/Web_Server/static/mobile/index.html
assignee:
- '@codex'
updated_date: 2026-12-02 19:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Use Tab/Enter or a switch-access keyboard to open a rendered row. The content is present and clickable by pointer, yet keyboard users cannot focus or open any existing chat or Library item in these lists.

Reached through /m Chats and Library → Notes or Media list. Affected code is renderSessionList, renderNoteRow, renderMediaRow.

Evidence (measured). Chromium 390×844, 50 items in each list: every sampled row was a plain li with tabIndex -1, and all three lists had zero focusable descendants. Tab from New chat jumped directly to the bottom Chats tab. Pointer activation successfully opened existing chat, note and media rows. See web-mobile-results.json.

Smallest improvement. Give each item a named native link or button with the existing touch hit area and a visible focus indicator. Restore a sensible focus target on return.

Related work. Searched renderNoteRow/renderMediaRow, mobile keyboard, focus and accessibility, and read introduction tasks TASK-35030/35032. No matching active task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keyboard users can reach and open existing chats, notes and media with the same information and affordances as pointer users.
- [x] #2 The accessibility tree exposes rows as named actions, and focus remains visible.
- [x] #3 Tab/Enter, pointer and touch continue to open the correct item at phone width.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. Exercise keyboard, pointer and touch on the shipped lists, use named native controls, and preserve focus on return.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Chat, note and media list items now expose native named buttons, visible keyboard focus and direct access with Enter, pointer and touch. Returning restores the row focus. Six real Chromium regressions and the related mobile API/page contracts passed (62 cases).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
