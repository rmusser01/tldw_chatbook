---
id: TASK-78328
title: Separate database coordination inputs from feature services
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-38734
labels:
- refactor-2026-12-31
- phase-3
- database
priority: medium
references:
- tldw_chatbook/DB/AgentRuns_DB.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/Architecture/layer_direction_allowlist.tsv
- Tests/Architecture/test_layer_direction.py
- Docs/Architecture/database-layer.md
- Tests/DB/test_agent_runs_db.py
- Tests/DB/test_agent_run_history_pages.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The DB allowlist includes legitimate model data mixed with callbacks and feature policy. Distinguish necessary contracts from executable service lookups after the provider classification change.

Roadmap section 3 at dev 8a51e84cb6. Requires TASK-38734. Distinguish actual dependency removal from the prior provider rank correction. Respect the existing store-kernel work in TASK-33132.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Account for all 66 starting DB rows including the provider reclassification handled by TASK-38734. Map each surviving target to a value, coordination port, backup participant or specifically justified compatibility consumer.
- [ ] #2 The DEFAULT_MAX_RECORD_BYTES limit used by AgentRuns_DB agrees with the existing run-log writer without importing Agents.run_log. Boundary-sized and one-over-limit records preserve the previous behavior and ordering.
- [ ] #3 Store-level and agent-path tests cover successful append, conflict and rollback. No second connection, transaction, schema change or duplicate participant registration is introduced.
- [ ] #4 The affected service dependency is absent in both import graphs and the stale allowlist entry is removed. Retained cross-layer interactions have an owner and test, including those already covered by TASK-36948 and TASK-33132.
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
