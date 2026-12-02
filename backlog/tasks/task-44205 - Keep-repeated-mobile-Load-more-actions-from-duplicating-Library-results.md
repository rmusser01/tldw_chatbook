---
id: TASK-44205
title: Keep repeated mobile Load more actions from duplicating Library results
status: Done
created_date: 2026-12-02 17:08
priority: medium
references:
- tldw_chatbook/Web_Server/static/mobile/app.js
assignee:
- '@codex'
updated_date: 2026-12-02 19:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Tap Load more twice while the next page is still loading, as can happen on a slower phone connection. Both requests use the same page number and append the same entries. The user can see repeated rows and a count that differs from the actual content.

Reached through /m → Library → Notes or Media → Load more. Affected code is loadNotes, loadMedia and showLibrarySection.

Evidence (measured). Chromium used 56 notes and a 50-row first page. Double-clicking Load more before the page-two response sent two identical requests. Both completed and displayed 62 rows with 56 unique note IDs. The equivalent media path uses the same unguarded pattern. See web-mobile-results.json.

Smallest improvement. Track the in-flight page per section, prevent duplicate requests and accept a page only once for the current listing generation.

Related work. Searched loadNotes/loadMedia and mobile Load more duplicates, page requests and concurrency. TASK-35032 introduced the button with steady-state tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Double-tapping Load more produces one copy of each note or media item and requests each needed page once.
- [x] #2 A stale page response cannot append to a newly reset list or reveal controls belonging to the inactive section.
- [x] #3 A real error restores an actionable retry without losing already loaded items.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. Hold and fail Library page replies in Chromium. Serialize page requests, reject old sections and permit retry after errors.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Library paging serializes repeat taps, deduplicates overlapping server rows, restores the retry action after errors and excludes superseded section responses. Six real Chromium regressions and the related mobile API/page contracts passed (62 cases).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
