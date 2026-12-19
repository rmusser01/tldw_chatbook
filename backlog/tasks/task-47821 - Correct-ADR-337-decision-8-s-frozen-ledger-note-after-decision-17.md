---
id: TASK-47821
title: Correct ADR-337 decision 8's frozen-ledger note after decision 17
status: Done
created_date: 2026-12-19 04:17
updated_date: 2026-12-19 04:25
labels:
- docs
- adr
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-337's 2026-11-26 amendment, point 8, says test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery keeps a legacy wrong-owner ledger frozen, and its decision-15 parenthetical says that test still passes. Since decision 17 (amendment of 2026-12-06) a rewritten tail may skip an unanswered reply over the last history row, so the test's end-of-history case is now captured; it failed on dev until #4197 (TASK-46527) re-pinned it. #4197 left the ADR wording to the owner, who chose a dated correction note on 2026-12-19.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-337 point 8 carries a dated note saying which of the test's cases decision 17 captures and which stay refused
- [x] #2 The note states only what the re-pinned test and the decision 17 amendment establish
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read point 8 of the 2026-11-26 amendment, the 2026-12-06 amendment (decisions 17 and 18) and #4197's re-pin of the test
2. Add a dated note under point 8's decision-15 parenthetical
3. Check each sentence against the test and the amendment
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A dated note (2026-12-19, owner decision) follows point 8's decision-15 parenthetical in backlog/decisions/337-console-reference-backed-semantic-trace-ledger.md. The earlier text is kept as recorded. The note says:
- since decision 17, the test's legacy ledger is not frozen when the stopped run's failed, empty reply hangs off the last history row: the next message skips it and is captured, its call records the saved revision in place of the legacy row, and the legacy calls stay as they were;
- #4197 (TASK-46527) re-pinned the test to that case, with an unskippable negative control that is refused;
- a skip inside the history is still refused, with Send without capture or Cancel as the recovery, and a Retry of the unchanged ledger refuses again but keeps the same turn.

Each claim was checked against the test's parametrized shapes (skip_at_end/capture, unskippable, skip_inside) in Tests/Chat/test_console_trace_surface_identity.py at c78dd88242, and against the 2026-12-06 amendment's point 1. The owner chose a dated note over leaving the ADR on 2026-12-19. Docs only; preflight passes. Changed: the ADR above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
ADR-337 point 8 now carries a dated correction: since decision 17, the legacy-ledger test's end-of-history skip is captured, and a skip inside the history is still refused with its explicit recovery.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
