---
id: TASK-78351
title: Report function complexity and dependency changes across moves
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6c
- architecture
priority: medium
references:
- Docs/QA/architecture-review-2026-10-25/scripts/graph.py
- Docs/QA/architecture-review-2026-10-25/scripts/classes.py
- Tests/Architecture/test_layer_direction.py
- Tests/Architecture/test_module_size_ratchet.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Size ceilings alone miss a large method or callback list transferred to another file. Reviewers need a repeatable base and head comparison that accounts for the whole changed owner.

Roadmap section 6C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A documented reporting command compares two clean revisions without importing the app. Output records both SHAs, source scope, definitions skipped and any parse failure. A partial scan is visibly incomplete.
- [ ] #2 Each changed function includes qualified name, source span, branch and nested-function counts, direct collaborators and associated test evidence. Former and new owners can be compared together for moves.
- [ ] #3 Report top-level and executable graph pairs separately, exclude typing-only edges from executable counts and distinguish reclassification from actual removal. Document blind spots for dynamic imports, re-exports and callbacks.
- [ ] #4 Demonstrate a known move and an unchanged comparison with stable repeatable output. Reuse the existing scripts and dependencies. No failing CI gate, service, new package or blanket size limit is introduced.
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
