---
id: TASK-55219
title: >-
  Give the audiobook text box and chapter editor rows and show chapter titles as
  written
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-28 22:00'
updated_date: '2026-12-28 22:00'
labels:
  - tts
  - speech
  - ux
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Lab ▸ Speech ▸ AudioBook/Podcast, two parts of the view cannot be used and some texts are shown wrongly. They were seen during TASK-54837 (PR 4566) and left out there.

- The Content Preview shows only its borders, and the Chapter Editor is an empty frame. Imported text and detected chapters cannot be read or edited.
- The last five rows of the generation log lie below the view. The newest lines, such as the reason a book failed, land there.
- A chapter title such as `[/b]` raises an error in the chapter table, and `[draft]` disappears from it. The toasts after an export drop `[draft]` from a file name or an error.
- Typing a title moves the highlight to the first chapter, while Delete, Split and Merge still act on the chapter being edited. Nobody could see this before the editor had rows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 In a full-screen terminal (200 by 60), the Content Preview, the chapter table, the chapter details and the chapter text can be scrolled into view whole, each with rows to read
- [ ] #2 The generation log can be seen whole, with its last line, and pressing Generate brings it into view
- [ ] #3 The chapter table shows a detected or typed title with its brackets as written
- [ ] #4 The two toasts after an export show the file name and the error with their brackets as written
- [ ] #5 The chapter being edited stays highlighted while its title is typed
- [ ] #6 Each fault has a test that fails without its fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure each widget's region on the real Speech screen with the app's own CSS.
2. Write tests that fail on the unfixed code: painted rows on the real screen at 200 by 60, the chapter table with bracketed titles, and the export toasts.
3. Give the text box and the chapter editor rows of their own, and let the parts of the editor share them.
4. Put the title in the table as plain text and turn markup off in the two toasts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The audiobook view now shows its text box, its chapter editor and the end of its log, and titles and export toasts show their text as written.

- **Cause of the missing rows:** the editor had `height: 100%` inside a group that is as tall as its content, which gave 0 rows. The text box had `1fr` of a column that was already full, which gave 2 rows, both border.
- **Heights:** the text box has 12 rows and the editor 44, so the whole editor fits in the view at 200 by 60. Inside it, the table and the chapter text share what is left over, and the details take the rows they need. The scrolling column takes what the title and the action bar leave (`1fr`, was `100%`), so the log no longer ends below the view.
- **Generate scrolls to the log.** With rows for the text and the chapters, the log starts below the fold.
- **Titles:** the chapter table gets the title through Rich's own `escape`. The repo's `escape_markup` still raises for `\[/b]`, and a `Text` cell would break older tests that read the cell as a string. A code such as `:key:` still becomes an emoji, and a backslash at the end shows twice. The title field and the chapter text show plain text already.
- **Highlight:** the table is filled again on each letter typed in the title, so the cursor now goes back to the chapter being edited, as it does after Add, Split, Merge and Delete.
- **Tests:** the layout tests run on the real Speech screen and count painted rows. The app opens Speech itself there: a screen pushed during start-up shares its rows with the app's first screen for a moment.
- **Export toasts:** both have `markup=False`. Their row left the markup census.
- **Seen in the app** at 200 by 60 (scratch profile, no sound, a stub for the speech service): pasted text, twelve detected chapters, a title typed as `Chapter 5 [/b] [draft]`, and a failed book whose reason is the last but one line of the log.

Seen and not changed:

- The Voice Assignment group has the same fault. Opened, it gets 8 rows: the character table shows one row, and the voice list is cut off.
- The Detect button beside "Chapter Pattern" lies outside its column. It only shows a toast; the detection behind it was never written.
- Nothing stores what is chosen in "Voice Override" or typed in "Narrator Notes".
- `test_initialize_audiobook_defaults_lands_the_default_without_logging_a_swallow` fails on `dev` as well.
<!-- SECTION:NOTES:END -->
