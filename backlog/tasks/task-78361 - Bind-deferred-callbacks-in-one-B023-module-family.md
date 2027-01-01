---
id: TASK-78361
title: Bind deferred callbacks in one B023 module family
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
Closures created inside a loop can act on the last item instead of the selected one. Scope this ticket to one owning module family with live B023 findings under the existing lint gate.

Roadmap section 6B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Use the CI-pinned Ruff version to identify the highest-count affected owner without a competing fix. Record its before counts and exact paths, check open PRs and classify each finding in that family before changing code.
- [ ] #2 A fixture registers at least three distinct callbacks and invokes them in reverse order after iteration ends. Each reaches the intended identity. Intentional reads of live state remain live.
- [ ] #3 A stale, removed or cancelled item cannot be operated on through a newer item. Include the real scheduling or widget path when the affected owner uses one.
- [ ] #4 The owner has fewer real B023 findings. Lower the measured baseline where warranted and record any remaining cases. The F check and Ruff gate pass with no blanket ignore, suppression increase or unrelated formatting. Gate hardening stays with PR #4208.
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
