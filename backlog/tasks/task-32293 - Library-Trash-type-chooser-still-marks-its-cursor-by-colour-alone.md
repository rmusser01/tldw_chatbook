---
id: TASK-32293
title: >-
  Library Trash: the type chooser still marks its cursor by colour alone
status: Done
assignee: []
created_date: '2026-09-10 12:40'
updated_date: '2026-12-26 14:55'
labels:
  - library
  - media
  - accessibility
  - critique-9
  - rider
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
task-32210 gave the Media list's type and sort choosers the house `█` cursor, because a 1.09:1 background swap is colour-only and invisible in a plain-text capture. The Trash canvas's own type chooser (`library_media_trash_canvas.py`, `#library-media-trash-type-choices`) was deliberately out of that task's scope and still uses a plain `OptionList`, so two choosers a user reaches from the same toolbar now mark their cursor differently. Evidence: task-1 review of the critique-9 media-list wave, finding 8.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] The Trash type chooser marks its cursor with the same `█` bar as the Media list choosers, with `✓` still marking the active value
- [x] A painted-cell test pins the bar on the focused row and its absence on the others
- [x] The focused chooser paints the option it shows, not the app-wide focus outline
- [x] A focused chooser looks different from an unfocused one
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in the running app at 235x52
2. Failing painted-row test in Tests/UI/test_library_media_trash.py
3. Use LibraryChoiceOptionList for the chooser and opt it out of the focus outline
4. Rebuild the generated stylesheets and re-check in the running app
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The one-row chooser showed only a border line while focused: the app-wide `*:focus` outline (`css/core/_reset.tcss`) paints over a widget's outer rows, and this widget has one row. Reproduced in the running app at 235x52 on dev fadf070af2, 2026-12-26.

- `library_media_trash_canvas.py` builds the chooser with `LibraryChoiceOptionList`, so it carries the same `█` cursor as the Media choosers.
- `_library_panels.tcss` opts it out of the outline, as it does for those choosers. The bar is painted with or without focus, so the row also takes the `$ds-focus-bg`/`$ds-focus-fg` pair while focused. A type name wider than the chooser is cut with an ellipsis: wrapped, it left only the bar, or the end of the name, on the one row.
- `build_css.py`: the Library split claims `option-list--option-highlighted`, as the Roleplay split does, so that rule stays out of the boot stylesheet. `test_css_generated_comments.py` guards the claim.
- Tests in `test_library_media_trash.py`: a new painted-row test at 235x52 and 100x30 covers the option text, the bar and the focus background, and a second one covers long names at 32 columns. The 60-type test's prompt check now pins the exact prompt `█ ✓ type-59`. All three are on the UI PR gate census.
- Checked again in the running app after the fix, on branch claude/trash-type-chooser-focus, 2026-12-26: the option is readable on open and after Down, the row colour changes when focus leaves, and Enter applies the type.
<!-- SECTION:NOTES:END -->
