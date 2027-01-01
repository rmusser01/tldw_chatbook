---
id: TASK-78362
title: Remove blocking filesystem calls in one ASYNC240 module family
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6b
- quality
priority: medium
references:
- Tests/lint/ruff_baseline.txt
- Tests/lint/ruff_gate.py
- pyproject.toml
- .github/workflows/lint.yml
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/355-ruff-lint-gate.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Filesystem checks in asynchronous flows can stall input and cancellation on slow filesystems. Scope this ticket to one owning module family with live ASYNC240 findings under the existing lint gate.

Roadmap section 6B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Use the CI-pinned Ruff version to identify the highest-count affected owner without a competing fix. Record its before counts and exact paths, check open PRs and classify each finding in that family before changing code.
- [ ] #2 Identify the execution context of each flagged path call in the selected owner. A slow filesystem test observes another scheduled callback progress before the held operation completes.
- [ ] #3 Completion, failure and cancellation continue to respect path validation, owner lifetime, stale-result checks and cleanup. Do not add an unowned background job.
- [ ] #4 The owner has fewer real ASYNC240 findings. Lower the measured baseline where warranted and record any remaining cases. The F check and Ruff gate pass with no blanket ignore, suppression increase or unrelated formatting. Gate hardening stays with PR #4208.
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
