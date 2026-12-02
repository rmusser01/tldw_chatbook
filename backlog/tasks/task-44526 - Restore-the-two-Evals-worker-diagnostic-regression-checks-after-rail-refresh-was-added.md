---
id: TASK-44526
title: Restore the two Evals worker-diagnostic regression checks after rail refresh
  was added
status: Done
created_date: 2026-12-02 18:21
priority: low
references:
- tldw_chatbook/UI/Screens/evals_screen.py
- Tests/Evals/test_evals_screen_worker_diagnostics.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:16
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-07 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Run Tests/Evals/test_evals_screen_worker_diagnostics.py on the audited branch. Both tests fail before verifying their logging and user-notification contracts. Changes to those diagnostics can escape this regression check.

Reached through The Evals sample-bench and existing-bench workers finish by refreshing the library rail. The two named tests intentionally force backend failure and verify the resulting log severity, content and notification.. Affected code is EvalsScreen._refresh_rail_for_settled_run and the _bare_screen diagnostic test fixture.

Evidence (measured). A clean targeted pytest run returned 2 failures in 0.54s. _bare_screen creates an uninitialized EvalsScreen; the real _refresh_rail_for_settled_run subsequently calls self.query_one(LibraryRail), where Textual accesses the missing _nodes. An independent per-test rerun reproduced the sample-bench failure.

Smallest improvement. Use an initialized minimal screen in this diagnostic fixture, or isolate the rail refresh in the fixture while retaining worker execution and all privacy/notification assertions.

Related work. Searched the two test names, _bare_screen, _refresh_rail_for_settled_run and Evals diagnostic-privacy tasks. Done logging work and previous QA-09’s profile-admission failures have different causes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both tests reach and check the expected messages under the normal targeted pytest command.
- [x] #2 Deliberately adding private dataset text to the diagnostic logger causes the regression assertion to fail for that reason.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Attach the rail-refresh dependency to the scoped diagnostic fixture, keeping both production failure and privacy assertions active.

ADR required: no
ADR path: N/A
Reason: Preserve existing evaluation, storage and UI contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Supplied the rail-refresh dependency in the bare diagnostic receiver. Both production-worker diagnostic tests passed; an isolated mutation adding the private dataset marker to both warning strings failed both assertions as intended. The six targeted test files passed (79 cases). The repository Ruff ratchet passed. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
