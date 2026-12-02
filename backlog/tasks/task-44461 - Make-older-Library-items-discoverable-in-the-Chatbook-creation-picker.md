---
id: TASK-44461
title: Make older Library items discoverable in the Chatbook creation picker
status: Done
created_date: 2026-12-02 18:06
priority: medium
references:
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py
- tldw_chatbook/UI/Widgets/SmartContentTree.py
updated_date: 2026-12-02 19:50
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-03 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Create a pack after saving more than 100 notes and search for a note outside the most-recent 100. The user cannot select that note in the wizard. The same first-page limit applies to other supported content sources, including a separate 200-item cap for kept briefings.

Reached through Library → Artifacts → Pack Manager (library_artifacts_controller.py:717) → ChatbooksScreen → ChatbooksWindowImproved → ChatbookCreationWizard → ContentSelectionStep. Affected code is ContentSelectionStep._load_content; SmartContentTree._apply_search_query.

Evidence (measured). Mounted the real ContentSelectionStep with 105 notes in a file-backed CharactersRAGDB. The database returned the 105th note at offset 104. The populated tree held 100 notes, searching the missing title produced a zero count and searching a returned title produced a one count. Page-one code also reads 100 conversations, cards and media and the prompts API's default first 100. test_chatbook_continuation.py::test_wizard checks the active screen route.

Smallest improvement. Provide paged or source-backed search across the entire eligible collection and retain selected IDs across pages. Avoid loading all notes or media into memory to populate the first view.

Related work. Checked pack creation/content selection, paging, wizard title selection, _load_content and SmartContentTree. Done TASK-197 covers the separate Library prompt-scope bulk export.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A note beyond row 100 and a kept briefing beyond row 200 can be found and included by ID.
- [x] #2 Navigating or filtering between pages preserves prior selections and bounds initial data reads for large collections.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/011-chatbook-workbench-ui-system.md. Provide bounded category pages in the existing Chatbook selector, preserve checked IDs between pages, and verify access to later notes and briefings.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Creation loads 100 rows per content source per worker page. The mounted selector preserved earlier selections while including a note after 100 and a kept briefing after 200. The three focused suites passed 38 cases.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
