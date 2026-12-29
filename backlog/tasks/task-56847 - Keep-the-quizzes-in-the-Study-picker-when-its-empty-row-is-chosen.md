---
id: TASK-56847
title: Keep the quizzes in the Study picker when its empty row is chosen
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 00:05'
updated_date: '2026-12-29 00:05'
labels:
  - study
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Choosing the empty row of the quiz picker in Study > Quizzes removes every quiz from the picker. It then offers only "No quizzes available", and Study says there are none, until Quizzes reloads, for example when the user leaves it and comes back. A question being typed is lost as well.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After the empty row is chosen, the picker still offers every quiz and one can be chosen again
- [x] #2 With no quiz chosen, the panel asks for one and shows no questions and no attempt history
- [x] #3 A question being typed survives the choice, as it does when another quiz is chosen
- [x] #4 The picker is still emptied when Study has no quizzes, no quiz service or an unavailable scope, and when the scope changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Show the fault with a test that chooses the empty row by keyboard.
2. Use a reset that leaves the picker alone when quizzes exist but none is chosen.
3. Check the other callers of the panel reset, and the flashcards deck picker.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
With quizzes loaded but none chosen, `refresh_questions` called `reset_quiz_panel`, the reset for a panel without any quizzes: it replaces the picker's options, sets `has_quizzes` to false and clears the question form. That branch now calls the existing `reset_attempt_panel`, which clears the attempt and the question state only. Its one unguarded lookup is now guarded like its neighbours, so leaving Quizzes at that moment stays quiet. The question list is already cleared by then, and `refresh_attempt_history` clears the history right after.

The other callers of `reset_quiz_panel` do want an empty picker and are unchanged. The flashcards deck picker does not have this fault: its reset never touches the picker.

Changed: `tldw_chatbook/UI/Study_Modules/quizzes_handler.py`. Added: `Tests/UI/test_study_quiz_picker_empty_row.py`, which fails without the fix.
<!-- SECTION:NOTES:END -->
