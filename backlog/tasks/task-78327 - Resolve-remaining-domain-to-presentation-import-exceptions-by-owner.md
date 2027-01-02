---
id: TASK-78327
title: Resolve remaining domain to presentation import exceptions by owner
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- architecture
priority: medium
references:
- Tests/Architecture/layer_direction_allowlist.tsv
- Tests/Architecture/test_layer_direction.py
- Docs/Architecture/layer-map.md
- tldw_chatbook/LLM_Management/snapshot_models.py
- Tests/LLM_Management/test_snapshot_admission.py
- Tests/LLM_Management/test_snapshot_service.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The reviewed board allows 36 domain-to-presentation rows, including retrieval evidence and unsaved-editor work with separate owners. Remaining changes need an explicit decision per importer rather than another blanket allowlist.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.

The first correction concerns the three imports of Event_Handlers.LLM_Management_Events.server_lifecycle from the LLM snapshot modules only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reconcile each domain row in the dated inventory against the live import site and current PRs. Record the symbol, owner, actual runtime path and a keep, remove or delegate disposition.
- [ ] #2 Link the retrieval builder, Console service migration, existing backup probes and host-service work to their actual owners. Each remaining row has one accountable module and a concrete retirement condition.
- [ ] #3 Use the LLM snapshot lifecycle family as the first bounded correction. Snapshot admission, models and service can use the same lifecycle data without importing presentation event handlers. Preserve the meaning of existing server states.
- [ ] #4 Exercise live and unavailable lifecycle inputs, remove the three obsolete rows only when proved and report direct removals separate from ranking changes. Leave unrelated domain moves for their named owners.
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
