---
id: TASK-45781
title: Repair the temporary chat promotion test
status: Done
created_date: 2026-12-10 17:09
assignee:
- '@codex'
labels:
- console
- tests
updated_date: 2026-12-10 18:47
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The successful temporary-chat promotion test raises AttributeError after it captures the deferred Console refresh. The test harness still expects a coroutine object after d043e22438 moved coroutine creation into Textual worker admission.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The promotion test verifies the deferred refresh, saved state, chip update, and success notice without raising an exception.
- [x] #2 The mounted promotion checks confirm that saving a temporary chat produces durable rows and a repeated save does not duplicate them.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Test fixture and assertion only.
Mirror the deferred Console sync callback in the promotion fixture. Check the scheduled callback alongside the existing promotion assertions. Run the composer menu tests and the mounted promotion and worker-admission checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced the AttributeError in the promotion test. The fixture now supplies a bound async refresh method and asserts Textual receives that method after the save. The assertions cover persistence, chip refresh, cache invalidation, and the success notification. The repaired test, nine mounted promotion and worker checks, and the side-question flow passed. The broader run reported 41 passes and the existing Impersonate fixture failure tracked in TASK-37841. Ruff passed on the edited lines, and repository preflight passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
