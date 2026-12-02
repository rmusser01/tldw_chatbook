---
id: TASK-44201
title: Preserve the active mobile draft when a send from another chat finishes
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
Audit finding WEB-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

The acknowledgement for Chat A arrives after the user has switched to Chat B and started typing. The acknowledgement clears Chat B’s input and inserts A’s optimistic message into B’s transcript. The actual POST still went to A. A user may retype or resend from the wrong context.

Reached through /m → send in one chat → Back → type in another chat while awaiting the first acknowledgement. Affected code is sendDraft, restoreDraft, appendOptimisticUser, syncOpenSession.

Evidence (measured). 390×844 Chromium: posted “First chat send” to chat 2; while the POST was held, opened chat 3 and typed “Draft for chat 3”. On 202, Chat 3’s field became empty and its transcript showed “First chat send”. Request log confirms a single POST addressed to chat 2. See web-mobile-results.json.

Smallest improvement. Settle pending sends and optimistic rows against the originating chat and submitted draft revision. Preserve text typed after submission and issue resync for the correct chat.

Related work. Searched pendingUserTexts, sendDraft, draftKey, mobile send/draft timing, TASK-35030 and the mobile architecture follow-up. No matching active task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Acknowledging a pending send after switching conversations leaves the new chat input, draft storage and transcript intact.
- [x] #2 Typing replacement text in the original chat during a pending send preserves that newer text.
- [x] #3 The message is reconciled exactly once in the originating conversation under normal or delayed acknowledgement.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. This repairs the existing mobile REST/WebSocket contract.
Hold the send acknowledgement across navigation and replacement input. Tie optimism and draft settlement to the original send and verify persisted hydration.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A send owns a per-chat in-flight record and its optimistic row. Draft edits during the request are retained, and persisted history reconciles a single user message. Chromium covered a delayed POST in the same chat and after switching. The three targeted mobile test modules passed all 83 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
