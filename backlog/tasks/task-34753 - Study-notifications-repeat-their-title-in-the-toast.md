---
id: TASK-34753
title: Study notifications repeat their title in the toast
status: To Do
assignee: []
created_date: '2026-10-10 19:17'
labels:
  - study
  - notifications
  - ux
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Creating a local Study deck shows the toast 'Local study deck created: Local study deck created: <name>'. LocalStudyService passes a title and a message that both carry the same prefix, and NotificationDispatchService joins them as '<title>: <message>', so the user reads the phrase twice. Seen live during TASK-34751 (deck 'bd9st Bio [/b] deck'); unchanged on dev 4de437a5c5 (2026-10-19: local_study_service.py passes title 'Local study deck created' and message 'Local study deck created: <name>'); other local services that dispatch title + message (quizzes, watchlists, media, research, evaluations) may compose the same way.

2026-11-29, from TASK-43108 (the same defect): `NotificationDispatchService` now toasts a message alone when it opens with its title. Criterion 1 is met, and criterion 3 by `Tests/Notifications/test_notification_toast_markup.py::test_a_created_deck_or_quiz_toasts_its_title_once`. Criterion 2 is met only where the message opens with the title: deck and quiz created, quiz question created, the five in `local_evaluations_service.py`, the four in `automation_handler.py` (skipped, timed out, failed, bookkeeping error) and the daily report demo's "Audio skipped" (three messages). Seven Study toasts still say the action twice in other words: flashcards imported from TSV, flashcards imported from JSON, flashcards exported, flashcard template created, flashcard template deleted, flashcard asset stored, and quiz attempt completed. So do three media ingestion toasts ("Media ingestion job completed: Completed", "failed: Failed", "cancelled: Cancelled"). Eight more restate the title and add a detail: six in `daily_report_demo.py` and two in `briefing_handler.py` (TASK-43108's notes name them).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The deck-created toast reads the action once, followed by the deck name
- [ ] #2 Every local service notification shown as a toast states its action once (title and message are not both the same phrase)
- [ ] #3 A test pins the toast text for deck creation
<!-- AC:END -->
