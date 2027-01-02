---
id: TASK-78329
title: Separate kernel policy inputs from application services
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-38734
labels:
- refactor-2026-12-31
- phase-3
- architecture
priority: medium
references:
- tldw_chatbook/runtime_policy/enforcement.py
- tldw_chatbook/runtime_policy/source_state.py
- tldw_chatbook/config.py
- Tests/Architecture/test_layer_direction.py
- Tests/Architecture/layer_direction_allowlist.tsv
- Tests/RuntimePolicy/test_active_server_capabilities.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 46 kernel rows include profile setup, server state, configuration and compatibility imports. Keep the compatibility promises visible while reducing actual service dependencies.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-38734. Reconcile the config-to-registry entry after the provider rank correction.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each kernel exception identify the requested capability, affected platform, live callers and current board owner. Explicitly protect supported splash aliases and work covered by TASK-38723.
- [ ] #2 Isolate the runtime policy enforcement dependency on tldw_api.exceptions first. Policy decisions remain equivalent for expected service errors, unknown failures, disconnected and local operation.
- [ ] #3 A fresh-process policy import and policy decision do not acquire the client solely to classify an error. No new import into a higher layer or broad exception fallback replaces the old edge.
- [ ] #4 Tests distinguish refusal from a transient failure. Report the removed edge separately from other retained dependencies and give each retained family a specific retirement trigger.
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
