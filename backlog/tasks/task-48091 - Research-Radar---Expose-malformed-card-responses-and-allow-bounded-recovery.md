---
id: TASK-48091
title: Research Radar - Expose malformed card responses and allow bounded recovery
status: Done
created_date: 2026-12-20 23:28
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/Subscriptions/radar_cards.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A nonempty invalid model response was counted as completed analysis and became an empty ready card. Manual retry excludes done jobs, leaving no normal retry path for the unchanged input.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48091)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Malformed output is visible as unusable, separate from a valid abstention or a partially supported card. It contributes neither a ready evidence card nor a successful extraction count.
- [x] #2 Retry of unchanged input respects current authorization, route, lease, attempts and cost limits. An already sent request remains accounted for and cannot trigger unbounded resends.
- [x] #3 Tests cover malformed JSON, unsupported fields, a valid missing-data response, a mixed card and an explicit successful retry. Discovery and briefing remain available without cards.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise malformed, abstaining and mixed responses. Validate at completion and reuse the existing retry, authorization and charge controls. Test reporting and recovery.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Subscriptions/radar_analysis.py and radar_cards.py distinguish unusable output from valid abstentions and partial cards. Legacy malformed successes are excluded on read. Explicit retries recheck current inputs and keep the three-attempt limit and charges. Tested route changes, policy, leases, budgets, restart and briefing without cards.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
