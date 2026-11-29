---
id: TASK-43108
title: A created study deck or quiz toasts its title twice
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 19:05'
updated_date: '2026-11-29 21:40'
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
**Decision: the toast drops the title, the messages stay.** The Watchlists Notifications table lists the title, and its detail shows the stored message alone. "Local study deck created: Biology" says there by itself what happened; "Biology" would not. So `NotificationDispatchService` builds the toast from the message alone when the message already opens with the title, and puts the title in front otherwise. One rule, where every dispatched toast is built; the two services and the stored rows are unchanged. A message counts as opening with the title only when the title ends there or is followed by a character that is not a letter, combining mark or number (review M2, and its re-review for the mark): an automation named "Check" with the summary "Checked 4 sources" keeps its name in the toast. So nothing is lost: the title's own words are the first words shown.

**Red first** (3 failed, 15 passed, `Tests/Notifications/test_notification_toast_markup.py -n 4`): the deck and the quiz each showed "Local ... created: Local ... created: Biology" in the mounted toast, and the rule's opens-with-title case showed "Call home: Call home before six". Green with the fix: 18 passed. Review M2, red first: `[longer-word]` showed "Checked 4 sources" alone (1 failed, 20 passed), and 21 passed after. `[combining-mark]` (Hindi "check" and "checked"), red first too. The deck and quiz tests also pin the stored title and message (AC#2).

**Live check**, 235x60, scratch profile: a new deck toasts "Local study deck created: Biology" and a new quiz "Local quiz created: Cells". Watchlists ▸ Notifications lists both titles, and the deck's detail reads "Local study deck created: Biology".

**AC#3.** Every title/message pair that reaches the dispatcher, from an AST search of all of `tldw_chatbook` for calls and dicts that carry them, read in each module the dispatcher is handed to; 27 representative pairs were then run through the real dispatcher (review I2: the first list missed several).

*The message opens with its title; the new rule toasts it once:*
- Study deck created and Quiz created (AC#1), and "Local quiz question created for quiz N." (`local_quiz_service.py:153`);
- five in `local_evaluations_service.py`: evaluation created, dataset created, dataset updated, run created, run cancelled;
- four in `automation_handler.py`, whose title is the automation's name: "NAME skipped: a run was already in progress.", "NAME timed out after Ns.", "NAME failed: TYPE.", "NAME failed: bookkeeping error (TYPE).";
- "Audio skipped" in `daily_report_demo.py`: four calls, three messages, each "Audio skipped: ..." or "Audio skipped — ...";
- a reminder, an automation's run summary or a Dreams note, when the user's or run's own text happens to open with the title.

*The title again in other words; the rule does not cover these:*
- seven Study messages: flashcards imported from TSV, flashcards imported from JSON, flashcards exported, flashcard template created, flashcard template deleted, flashcard asset stored, quiz attempt completed;
- three in `local_media_reading_service.py`: "Media ingestion job completed: Completed", "... failed: Failed", "... cancelled: Cancelled" (`progress_message`, always set on a finished job).

*Restated, with a detail added; not covered:* six in the daily report demo ("Writing your brief: Your LLM provider is drafting today's brief…", "Recording audio", "Fetching today's stories", "Daily brief could not fetch sources", "Daily brief failed to generate", "Daily brief ready") and two in `briefing_handler.py` ("Daily brief ready: NAME finished its scheduled brief.", "Daily brief failed: NAME's scheduled brief failed outside ...").

*No repeat:* "Daily brief needs attention", the demo's "A demo is already running", "A briefing is already being written" and "Audio could not be synthesized", an automation's "Completed." and "Run degraded", both Research titles (the message is the run's query, a NOT NULL column), watchlist alerts (title "Alert: RULE", message a condition sentence), Guardian trends (the topic is named in both, the sentence is different) and Dreams tracked updates (the note).

**Duplicate.** TASK-34753 (2026-10-10, To Do) describes the same toast. Its first and third criteria are met here; its second ("states its action once") is met for the literal repeats only. A dated note there names them; it stays open.

**Tests.** The other covering files (Notifications, Study, Evaluations, the Scheduling, Subscriptions and Guardian dispatch users) gave 410 passed and 14 failed; the same 14 nodes fail at the base with the same command.

**Files.** `tldw_chatbook/Notifications/notification_dispatch_service.py`, `Tests/Notifications/test_notification_toast_markup.py` (laned).
<!-- SECTION:NOTES:END -->
