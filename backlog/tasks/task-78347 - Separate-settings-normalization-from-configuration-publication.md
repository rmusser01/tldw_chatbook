---
id: TASK-78347
title: Separate settings normalization from configuration publication
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-5b
- configuration
priority: medium
references:
- tldw_chatbook/config.py
- Tests/test_config_load_settings_table_guard.py
- Tests/test_config_last_known_good.py
- Tests/test_config_hot_reload.py
- Tests/test_config_console_defaults.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The uncached settings loader mixes precedence decisions and section normalization with locking and reload. Give the merge behavior a testable boundary while keeping one source and publication owner. Keep the existing precedence of environment, TOML and defaults and account for PR #4502.

Roadmap section 5B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An isolated fixture compares defaults, canonical TOML, legacy overlays and environment values with the base, including an explicitly empty value, malformed section and mixed-case section names.
- [ ] #2 Extract normalization for one coherent section family first. Normalization can run without file access, app imports, environment mutation or secret logging. Remaining families have a recorded owner and migration order.
- [ ] #3 Reload failure preserves the last-known-good snapshot. An overlapping edit, changed source and hot reload respect the existing lock and publish only the correct snapshot.
- [ ] #4 No eager feature import or extra read is introduced. Preserve TASK-22223 and coordinate startup measurements with TASK-33276. Update the import and settings tests for the actual call site.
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
