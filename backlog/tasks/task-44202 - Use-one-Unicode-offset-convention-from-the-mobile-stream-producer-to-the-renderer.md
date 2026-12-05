---
id: TASK-44202
title: Use one Unicode offset convention from the mobile stream producer to the renderer
status: Done
created_date: 2026-12-02 17:07
priority: medium
references:
- tldw_chatbook/Web_Server/static/mobile/app.js
- tldw_chatbook/Web_Server/mobile_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

An assistant sends several chunks containing a supplementary Unicode character before a later delta, such as an emoji. The live transcript loses or splits characters while streaming. Code and multilingual text after the affected character can subsequently be truncated.

Reached through Mobile run pump → /api/v1/mobile/stream → /m transcript. Affected code is MobileChatService._scan_stream and handleEvent(delta).

Evidence (measured). Actual MobileChatService._scan_stream generated the three offsets 0,2,3 for A😀, B, C. On the real DOM the expected A😀BC was rendered A�BC. Python counts Unicode code points; JavaScript String.slice indexes UTF-16 code units. See web-mobile-results.json.

Smallest improvement. Specify and implement the same coordinate system for the sender and browser, preserving retry/reconnect semantics as well as fast appends.

Related work. Searched mobile tasks and completed stream/delta work for Unicode, UTF-16, emoji, offset and reconnection. TASK-35030 did not address cross-language offset units.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chunked messages containing supplementary Unicode characters render byte-for-byte equivalent to their settled text.
- [x] #2 Overlap/replayed deltas preserve the intended text at every boundary, including mixed ASCII and emoji.
- [x] #3 The wire offset convention is covered by an end-to-end browser case using the production producer.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. Reproduce mixed Unicode and replayed frames from the production emitter in Chromium. Preserve the existing code-point offsets through fast appends and reconnects, then compare the settled message.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The browser consumes the producer’s Unicode code-point offsets, with fast appends and overlap preservation. Production frames containing emoji and a supplementary letter remained intact through replay and settlement in Chromium. The three targeted mobile test modules passed all 83 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
