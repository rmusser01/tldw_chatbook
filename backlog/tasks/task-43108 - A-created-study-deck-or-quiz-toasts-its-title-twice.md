---
id: TASK-43108
title: A created study deck or quiz toasts its title twice
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 19:05'
updated_date: '2026-11-29 19:20'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - study
  - ux
dependencies: []
priority: low
references:
  - tldw_chatbook/Study_Interop/local_study_service.py
  - tldw_chatbook/Study_Interop/local_quiz_service.py
  - tldw_chatbook/Notifications/notification_dispatch_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Creating a local study deck toasts "Local study deck created: Local study deck created: Biology", and creating a quiz does the same. The notification's message repeats its title, and the toast puts the title in front of the message. Found by the review of TASK-41051; the copy is older than that task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Creating a deck and creating a quiz each toast their title once, shown red first
- [x] #2 The stored notification still reads well on its own in the notifications list
- [x] #3 The notes say whether any other notification repeats its title in its message
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read where a stored notification is shown: the Watchlists Notifications table shows the title, and its detail shows the message alone. The message therefore has to say by itself what happened, and "Local study deck created: Biology" does; a bare "Biology" would not (AC#2). So the toast changes, not the two messages.
2. One rule in `NotificationDispatchService`, where every dispatched toast is built: a message that already opens with its title is the whole toast.
3. Red first in `Tests/Notifications/test_notification_toast_markup.py` (a laned file): the real `LocalStudyService.create_deck` and `LocalQuizService.create_quiz` over a real in-memory DB, reading the mounted toast and the stored row. Pin that a message which does not open with its title keeps it in front.
4. Read every `dispatch(` call for AC#3.
5. Covering tests, live check with a deck.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Decision: the toast drops the title, the messages stay.** The Watchlists Notifications table lists the title, and its detail shows the stored message alone. "Local study deck created: Biology" says there by itself what happened; "Biology" would not. So `NotificationDispatchService` builds the toast from the message alone when the message already opens with the title, and puts the title in front otherwise. One rule, where every dispatched toast is built; the two services and the stored rows are unchanged. Nothing is lost: the title's words are the first words shown.

**Red first** (3 failed, 15 passed, `Tests/Notifications/test_notification_toast_markup.py -n 4`): the deck and the quiz each showed "Local ... created: Local ... created: Biology" in the mounted toast, and the rule's opens-with-title case showed "Call home: Call home before six". Green with the fix: 18 passed. The deck and quiz tests also pin the stored title and message (AC#2).

**Live check**, 235x60, scratch profile: a new deck toasts "Local study deck created: Biology" and a new quiz "Local quiz created: Cells". Watchlists ▸ Notifications lists both titles, and the deck's detail reads "Local study deck created: Biology".

**AC#3.** Read every `dispatch` call (Study, Quiz, Evaluations, Research, Media ingestion, briefings, reminders, automations, watchlist alerts, the daily report demo, Guardian trends, Dreams tracking). Six more messages open with their title, and the same rule now toasts each once:
- five in `local_evaluations_service.py`: evaluation created, dataset created, dataset updated, run created, run cancelled;
- "Local quiz question created for quiz N." in `local_quiz_service.py`.

Seven say the title again in other words, which this rule leaves alone ("Local flashcard template created: Created local flashcard template: X"): flashcards imported (TSV and JSON) and exported, template created and deleted, asset stored, quiz attempt completed. The rest carry run text, a user's own text or a different sentence. A reminder whose body opens with its own title is now toasted once too.

**Duplicate.** TASK-34753 (2026-10-10, To Do) describes the same toast. Its first and third criteria are met here; its second ("states its action once") is met for the literal repeats, not for the seven reworded ones. A dated note there names them; it stays open.

**Tests.** The other covering files (Notifications, Study, Evaluations, the Scheduling, Subscriptions and Guardian dispatch users) gave 410 passed and 14 failed; the same 14 nodes fail at the base with the same command.

**Files.** `tldw_chatbook/Notifications/notification_dispatch_service.py`, `Tests/Notifications/test_notification_toast_markup.py` (laned).
<!-- SECTION:NOTES:END -->
