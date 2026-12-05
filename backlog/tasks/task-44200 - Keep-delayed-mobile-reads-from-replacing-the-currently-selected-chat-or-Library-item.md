---
id: TASK-44200
title: Keep delayed mobile reads from replacing the currently selected chat or Library
  item
status: Done
created_date: 2026-12-02 17:07
priority: high
references:
- tldw_chatbook/Web_Server/static/mobile/app.js
assignee:
- '@codex'
updated_date: 2026-12-02 19:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

On a slow connection, open item A, return, and open item B before A’s request completes. The current chat shows another conversation’s history. On a note, both title and body silently change back to the first note, even though the user selected the second.

Reached through /m → Chats or Library → select an item → Back → select another item. Affected code is loadTranscript, syncOpenSession, openSession, openNote, openMediaItem.

Evidence (measured). Shipped HTML, CSS and JavaScript in Chromium at 390×844 with controlled local REST responses. Chat 2 displayed its correct history, then Chat 1’s late response replaced it under the Chat 2 title. Similarly the Note 2 view changed to title and body of Note 1. The same unchecked continuation is present in openMediaItem and cursor-based sync. See web-mobile-results.json.

Smallest improvement. Associate each read with the current route, entity and navigation generation, discard old successes and errors, and retire the previous view’s content while the new entity loads.

Related work. Searched loadTranscript, syncOpenSession, openNote/openMediaItem and mobile stale selection/response. Completed TASK-35030 and TASK-35032 introduced these routes. TASK-36767 concerns backend execution ownership.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A late full history, delta poll or load failure for a prior chat cannot alter the current title, transcript, cursor or status.
- [x] #2 Out-of-order note and media details never replace a later selection, including A→B→A navigation.
- [x] #3 Both immediate and delayed navigation show content only for the selected identity.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. This repairs the existing mobile REST/WebSocket contract.
Reproduce late Chromium reads. Guard full and incremental history and Library detail results/errors by navigation. Verify stale responses and A→B→A.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A navigation revision fences full and incremental history and Library reads. Chromium covered chat, note, media and A→B→A revisits, pending history clearance, stale successes/errors and the next cursor. The three targeted mobile test modules passed all 83 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
