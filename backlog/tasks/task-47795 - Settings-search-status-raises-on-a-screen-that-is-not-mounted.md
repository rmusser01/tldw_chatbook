---
id: TASK-47795
title: Settings search status raises on a screen that is not mounted
status: Done
created_date: 2026-12-19 00:18
assignee:
- '@claude'
labels:
- bug
- settings
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-47560 (#4251, merged 2026-12-18 23:56 UTC) narrowed a broad exception handler, reading the Settings rail's height on a screen with no running app raises NoActiveAppError instead of falling back. The category search status line then fails, and two Settings hub tests fail on dev. The PR gate does not run them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The search status line falls back to the full text when the screen has no running app, as before TASK-47560.
- [x] #2 test_search_ambiguous_theme_disambiguates_with_scope and test_field_search_surfaces_category_and_names_the_field pass, and fail without the fix.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-47560 (065999bfa9, merged in #4251) narrowed `_suppress_search_next_segment`'s `except Exception` to `(AttributeError, TypeError, ValueError)`. On a screen with no running app, `self.size` raises Textual's `NoActiveAppError` (a `RuntimeError`), which now escaped `_category_search_status_text`.

- The fix adds `NoActiveAppError` (already imported in the module) to the tuple, so the height falls back to 0 and the full status line is kept, as before. Line count is unchanged.
- Verified 2026-12-19 (UTC) on dev d0ba78b6bb: both tests failed with `NoActiveAppError` without the fix, including when run alone, and pass with it. The PR gate census does not list them, so only the full suite saw the red.
- Changed: `tldw_chatbook/UI/Screens/settings_screen.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
