---
id: TASK-76482
title: Distinguish Console send preparation from hook review in diagnostics
status: In Progress
assignee:
- '@codex'
created_date: '2026-12-31T23:13:30Z'
updated_date: 2026-12-31 23:30
labels:
- console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ordinary sends can report awaiting_review before any hook check. A cancelled review can leave that status as the last recorded event. Make it possible to distinguish these cases and identify slow preparation from a redacted log.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A normal received send reports preparation, with awaiting_review only for a real hook review.
- [x] #2 Cancellation, refusal and queueing before controller submission leave distinct final outcomes on the original attempt.
- [x] #3 Slow preparation produces bounded elapsed-time evidence that stops during review and after handoff or settlement.
- [x] #4 Regression tests cover normal delivery, review, early exits, timer cleanup and privacy. Update the Console architecture notes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Exercise the native received-send path, decision host and existing diagnostic output before changing the implementation.
2. Distinguish the initial UI receipt from the hook decision and record outcomes before controller submission.
3. Add a bounded delayed event for slow preparation and verify it cannot outlive the attempt or log user content.
4. Document the stages and run targeted checks plus a disposable Console smoke test.

ADR required: no
ADR path: N/A
Reason: This corrects existing content-free diagnostic events within [ADR-230](../decisions/230-console-send-preparation-and-io-ownership.md) and [ADR-197](../decisions/197-console-hook-configuration-review.md). Send ownership, consent, storage and the event schema are unchanged.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Native Enter and Send now report preparing at receipt. Only a real consent request reports awaiting_review. The preparation task records cancellation, refusal, queueing and unexpected failures until controller submission takes over. A one-shot timer reports pending after 10 seconds of continuous preparation, pauses during review and restarts on approval. All records use the original attempt ID and the existing bounded diagnostic sink.

Updated console_send_diagnostics.py, console_received_dispatch.py, composer_run_controls.py and chat_screen.py. The Console architecture guide explains how to read the stages. Tests cover both visible actions, the decision host, early cancellation, queueing, elapsed time, handoff and content redaction.

No new ADR was needed. The change follows [ADR-230](../decisions/230-console-send-preparation-and-io-ownership.md) and [ADR-197](../decisions/197-console-hook-configuration-review.md).
Targeted pytest runs passed 25 and 52 cases, with seven overlapping. In the disposable Textual app, Enter and Send each produced one HTTP request and a visible reply. Choosing Not now logged cancelled and retained the draft without contacting the provider. Approving the retry logged resumed and sent once. No pending notice appeared during either 12-second review. Ruff found no additional violations compared with dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
