---
id: TASK-78349
title: Classify silent exception handlers by user impact
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6a
- quality
priority: medium
references:
- Docs/QA/architecture-review-2026-10-25/scripts/README.md
- Tests/Architecture/test_persistent_diagnostic_inventory.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/029-local-private-data-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review counted 517 Exception handlers containing just pass. Identify which losses of information can cause wrong outcomes before changing fallback behavior. This is a bounded inventory, independent of any CI gate.

Roadmap section 6A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A reproducible AST census at a named revision identifies each Exception handler containing only pass by module, enclosing function and location. Account for drift from 517 and separate third-party code.
- [ ] #2 Group the sites by consequence and responsible subsystem, distinguishing cancelled work, permission checks, writes and false success from disposable UI effects. Show representative examples and define which operation can continue safely.
- [ ] #3 Each highest-risk case has a named existing issue or a narrow recommendation, a proposed fault-injection test and an owner. Cross-link TASK-42254, TASK-43109 and TASK-23152 rather than filing those failures again.
- [ ] #4 Record the inventory in versioned QA documentation with the exact command, exclusions and totals. No blanket handler edits, new telemetry, privacy changes or CI mandate are introduced.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
