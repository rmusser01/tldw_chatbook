---
id: TASK-78214
title: Show Console replies without waiting for control refresh
status: In Progress
assignee:
  - '@codex'
created_date: 2027-01-01 04:04
updated_date: '2027-01-01T12:15:00Z'
labels:
  - console
  - performance
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A reply can remain absent from the visible transcript for seconds after it reaches the chat store. Fresh-workspace sends reproduced the delay with a successful local provider on dev 8a51e84cb6.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The active chat can show new answer text while a full controls refresh is awaiting or retrying display configuration. Bursts coalesce and the normal final refresh still runs.
- [x] #2 Background replies, detached views, maintenance and stale sessions cannot publish to the wrong transcript. Keep existing review and scroll ownership.
- [x] #3 A normal text reply avoids loading the Canvas browser stack. Real Canvas revisions retain their settlement behavior.
- [x] #4 Bounded, content-free send diagnostics distinguish first stored content from transcript publication.
- [x] #5 Targeted regressions, a disposable Console run and architecture notes cover the behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce delayed display with a mounted Console and observe the actual emitted cells. Cover empty and real Canvas settlements.
2. Coalesce active reply changes and run the existing transcript projection independently of the controls refresh. Keep final reconciliation, maintenance drain and viewport ownership intact.
3. Record the first stored chunk and matching transcript publication through existing send diagnostics. Avoid initializing the Canvas browser stack for empty settlements.
4. Verify targeted tests, inspect output from the normal Windows driver, and update the Console architecture guide.

ADR required: no
ADR path: N/A
Reason: This fixes refresh scheduling within [ADR-365](../decisions/365-console-transcript-viewport-ownership.md) and [ADR-230](../decisions/230-console-send-preparation-and-io-ownership.md). No new storage, permissions, execution ownership or external interface is needed.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Active replies now use a single pending marker and a 100 ms tick. The normal poll still owns controls and final reconciliation. Both paths share the Change Review projection and viewport lock. The reply tick verifies the active visit before projecting, participates in maintenance drain and stops on suspend. Empty Canvas settlements skip browser initialization. Send diagnostics record the first stored content and the corresponding transcript publication without message text.

Tests/UI/test_console_reply_publication.py now has 13 cases. CI runs them on changes to the six owning modules in Chat, UI and Widgets, and nightly. Other UI and Widgets changes keep their original smoke tests and runner budget. Direct and agent sends must emit the reply in the mounted transcript while control preparation is deferred. Other cases cover burst updates, ownership changes, queued projection and Canvas settlement. The existing scroll, jump-to-latest and reuse tests now use the collection-time private profile to respect settings ownership. The reuse checks cover both timers and exercise the app's current quit guard with an unsent draft.

Verified 99 distinct targeted tests across the focused runs and reruns, including the six new cases. The original mounted-send cases failed on the unchanged dev implementation with the reply already in the store. In the Windows terminal with a successful loopback provider, four streaming and two non-streaming sends emitted the reply in the first frame after storage (125–234 ms). The non-streaming run included 190 seconds idle before sending. The first streaming request still took 16.2 s to reach the provider. That separate delay precedes storage.

Follow-up review covered four races. A pending chunk keeps both timers alive through final reconciliation. The surface and fallback recheck admission after awaited work, while the input visit outlives reply acknowledgement. A store lock serializes activation, marker replacement and acknowledgement. Added regression tests for these cases, including an incoming worker chunk during activation.

A separate review found a race between reply telemetry and worker phase changes. Display milestones now leave the send phase untouched. The combined publication and send diagnostics run passed all 25 cases. A repeat Windows run displayed all 76 and 120 lines in order, with 313 and 188 ms from storage to display. It also covered scrollback, Jump to latest and suspend/resume. The local responder did not exercise the reporter's model.

CI caught an early diagnostics import and two transcript fixtures with unset mock reply markers. The store now imports the recorder on a nonempty chunk, preserving idle startup order. Turn attention and activity fixtures model an idle store, and a failed refresh must leave the pending reply unacknowledged. The affected startup, publication, diagnostics, attention and activity checks passed locally (70 plus 53 tests).

Rebased on dev 75e8827813. Preserved the new fork rollback cleanup and the mobile and scratch CI checks. Under [ADR-385 Rule 3](../decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md), a hidden host retains the pending reply for resume without forcing a repaint or keeping idle timers running. Both regressions failed before the visibility check.

Updated Docs/Architecture/console.md. Scheduling stays within [ADR-365](../decisions/365-console-transcript-viewport-ownership.md) and [ADR-230](../decisions/230-console-send-preparation-and-io-ownership.md). No new ADR was needed. Local verification covered the affected suites only. I did not run the full test suite. Repository-wide CI checks were pending when I wrote these notes.
<!-- SECTION:NOTES:END -->
