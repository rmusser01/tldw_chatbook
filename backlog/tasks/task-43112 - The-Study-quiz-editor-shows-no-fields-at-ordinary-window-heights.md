---
id: TASK-43112
title: The Study quiz editor shows no fields at ordinary window heights
status: To Do
assignee: []
created_date: '2026-11-29 22:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - study
  - ux
  - bug
dependencies: []
priority: medium
references:
  - tldw_chatbook/UI/Study_Window.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Study ▸ Quizzes the quiz editor's form has zero height at 235x60, so a quiz cannot be filled in. Its fields show only at about 140 rows. TASK-43108's live check saw it in the running app; that dev does the same was read from `UI/Study_Window.py` (`.quiz-editor`), not run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 At 160x45, 200x50 and 235x60 every quiz-editor field and button is painted and reachable by keyboard and mouse, shown red first
- [ ] #2 The other Study editors (decks, flashcards) are checked the same way, and the notes say what was found
<!-- AC:END -->
