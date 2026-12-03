---
id: TASK-44666
title: Drain event observer child tasks when its Textual worker is cancelled
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
labels:
  - code-audit
  - notifications
dependencies: []
references:
  - 'tldw_chatbook/Notifications/event_observer.py:83-105'
  - 'tldw_chatbook/Notifications/event_observer.py:177-185'
  - 'tldw_chatbook/Notifications/event_observer.py:220-224'
  - 'tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py:875-886'
  - 'tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py:917-923'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-12 (P2) on dev f6f6e6c5a4.

The cancellation helper owns tasks for the stream read and cancellation event. Parent cancellation at asyncio.wait skips their cleanup, and iterator close races a live anext. A blocked async generator probe produced RuntimeError on aclose and left the reader running until the probe cancelled it.

Source evidence

- tldw_chatbook/Notifications/event_observer.py:83-105,177-185,220-224
- tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py:875-886,917-923

Existing work checked

Searched EventObserver task cancellation, async generator close and stream teardown across prior audits and Backlog tasks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Cancelling an observer while a read, handler or backoff is blocked cancels and awaits its child tasks before closing the iterator.
- [ ] #2 Screen unmount, cooperative cancellation and normal completion leave no pending reader or watcher.
- [ ] #3 A regression test forces parent cancellation during a blocked read and asserts closure and no orphan tasks.
- [ ] #4 A cancellation event that is already set leaves no unawaited stream-read coroutine.
<!-- AC:END -->
