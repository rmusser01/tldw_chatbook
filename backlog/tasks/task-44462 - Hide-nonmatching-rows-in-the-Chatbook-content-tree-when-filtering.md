---
id: TASK-44462
title: Hide nonmatching rows in the Chatbook content tree when filtering
status: Done
created_date: 2026-12-02 18:07
priority: medium
references:
- tldw_chatbook/UI/Widgets/SmartContentTree.py
- tldw_chatbook/UI/Wizards/ChatbookCreationWizard.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-04 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Expand the note category and enter a search matching one or zero loaded notes. The count changes, but all expanded notes stay visible and navigable. A user can act on an item visually presented as part of their filtered results.

Reached through Library → Artifacts → Pack Manager (library_artifacts_controller.py:717) → ChatbooksScreen → ChatbooksWindowImproved → ChatbookCreationWizard → ContentSelectionStep → SmartContentTree. Affected code is SmartContentTree._apply_filters; Textual Tree visible lines.

Evidence (measured). In an 86×32 mounted wizard with 100 loaded notes, the filter counter changed from 101 total entries (including the seeded character) to 1 for a unique loaded title and 0 for no match. The Textual Tree used for rendering still had 100 note rows after both filters. SmartContentTree writes a display attribute on TreeNode; Textual builds its visible lines from expanded children. test_chatbook_continuation.py::test_wizard enumerates that rendered tree.

Smallest improvement. Rebuild the visible tree or use a supported filtered node model. Keep selection indexed by type and item ID across filtering.

Related work. Searched SmartContentTree, _apply_filters, tree node visibility and pack search. TASK-34781 concerns markup-like titles. The B18 optimization tests verify the stored display flag and count.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A unique search leaves exactly its matching note visible and available to keyboard navigation, and an unmatched search shows no note rows.
- [x] #2 Clearing or changing category filters restores the expected rows and previously selected IDs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/011-chatbook-workbench-ui-system.md. Make the rendered tree correspond to the filter criteria and keep stable selected IDs across searches and page changes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The settled search now rebuilds the Textual tree from visible items. Verified actual keyboard rows, category changes and selection identity across filters with the mounted selector.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
