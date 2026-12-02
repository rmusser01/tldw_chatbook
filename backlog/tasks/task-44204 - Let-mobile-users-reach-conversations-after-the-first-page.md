---
id: TASK-44204
title: Let mobile users reach conversations after the first page
status: Done
created_date: 2026-12-02 17:08
priority: medium
references:
- tldw_chatbook/Web_Server/static/mobile/app.js
- tldw_chatbook/Web_Server/static/mobile/index.html
- tldw_chatbook/Web_Server/mobile_api.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A mobile user's list grows beyond 50 visible conversations. Existing conversations on later pages are inaccessible from Chats despite being returned by the same API. Refreshes and tab switches repeat page one.

Reached through /m → Chats → paginated conversations API. Affected code is refreshSessions, renderSessionList, handle_conversations.

Evidence (measured). 71 synthetic conversations through the production handle_conversations pagination handler, using a deterministic session catalog. Chromium displayed 50, the only root control was + New chat, while a direct ordinary page-two GET returned the remaining 21. The bundle explicitly ignores page and has_more. See web-mobile-results.json.

Smallest improvement. Expose the API’s next page in the chat list, deduplicate when refreshing and retain the loaded chat until the user returns or refreshes intentionally.

Related work. Searched sessions_page, _PERSISTED_LISTING_LIMIT, first 50 and mobile pagination. TASK-15703 concerns the Textual Library conversations list. Current follow-up TASK-36767 concerns backend owner routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With 71 available chats, the user can open entries on both pages from /m.
- [x] #2 The page control appears when has_more is true and disappears after the final page.
- [x] #3 Refresh and navigation after loading another page do not silently remove reachable entries or duplicate visible IDs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. Test opening the last of 71 chats and keeping loaded pages across refresh. Consume the existing paginated HTTP envelope.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Chats consume the existing page/has_more envelope. A 71-chat fixture opened the first and last page and retained all 71 ordered, unique rows across back and refresh. Six real Chromium regressions and the related mobile API/page contracts passed (62 cases).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
