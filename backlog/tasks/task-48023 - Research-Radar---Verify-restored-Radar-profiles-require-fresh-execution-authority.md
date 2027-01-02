---
id: TASK-48023
title: Research Radar - Verify restored Radar profiles require fresh execution authority
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/DB/recovery_operations.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/app_service_wiring.py
dependencies:
- TASK-47562
- TASK-47565
- TASK-47572
assignee:
- '@codex'
updated_date: 2026-12-20 23:08
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-433 says restoration alone grants no permission to send a query. Recovery fixtures preserve enabled settings. The audit found no end-to-end proof that a restored live profile cannot resume requests solely from restored flags. No post-restore egress was observed or attempted.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48023) · Verification gap

- `tldw_chatbook/DB/recovery_operations.py` · lines 1075–1095,1886–1925
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 83–114
- `tldw_chatbook/Subscriptions/radar_analysis.py` · lines 177–207
- `tldw_chatbook/app_service_wiring.py` · lines 3564–3576
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Restore a disposable profile with active discovery, enabled analysis and pending work. Run startup, scheduler and queue ticks with recording providers and demonstrate zero unauthorized requests.
- [x] #2 Show which local authority or confirmation permits resumption and test revoked or changed routes. If the existing boundary is insufficient, fail closed while retaining history.
- [x] #3 Distinguish restore from ordinary authorized cold restart. Document how the operator reviews and reactivates restored watches.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Extends local evidence and execution safeguards under ADR-433.

Exercise restored and restarted databases with recording providers. Reuse the activation ledger at uncovered execution boundaries and document resumption.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Recording providers reproduced requests on restore. radar_execution.py now checks both settings and subscription activation for collection, analysis and Radar briefings. RecoveryService and the Restored profiles screen offer generation-bound subscriptions review under [ADR-126](../decisions/126-complete-local-backup-and-recovery.md). Tests/Backup_Recovery/test_activation_radar.py verifies ordinary restart, restored startup, scheduler dispatch, pending work, changed route and pause. The Watchlists guide documents approval.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-release.md) for offline evidence, server coordination and test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
