---
id: TASK-44666
title: Drain event observer child tasks when its Textual worker is cancelled
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-03 06:17'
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Notifications/event_observer.py and add or run the focused regression before modifying production code.
2. Cancelling an observer while a read, handler or backoff is blocked cancels and awaits its child tasks before closing the iterator.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A cancellation event that is already set leaves no unawaited stream-read coroutine.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Ten observer lifecycle regressions failed on dev and passed after the fix. All 134 Notifications and mounted Schedules checks passed, including cooperative and parent cancellation, real screen unmount, eager task creation and cancellation during stream finalization. [Implementation PR #3963](https://github.com/rmusser01/tldw_chatbook/pull/3963).

Hosted Scheduling smoke exposed a mount/debounce race in two assertions. The corrected tests passed all 37 Scheduling and observer cases on Python 3.12, both delayed-mount controls passed, and removing timer cancellation or dropping a live event still failed the owning assertion. [CI fix](https://github.com/rmusser01/tldw_chatbook/commit/24581561fd).
<!-- SECTION:NOTES:END -->
