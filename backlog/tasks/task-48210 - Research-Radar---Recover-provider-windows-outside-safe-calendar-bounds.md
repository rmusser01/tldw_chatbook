---
id: TASK-48210
title: Research Radar - Recover provider windows outside safe calendar bounds
status: To Do
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_trends.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An internally ordered arXiv receipt ending on 9999-12-31 passed validation. The next two checks failed when extending the window and the healthy provider could not commit its new dates.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48210)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Impossible future, overflow and underflow bounds show incomplete coverage without exposing continuations. Valid windows and temporary clock skew preserve their proven progress.
- [ ] #2 A broken provider cannot roll back another provider’s new dates. Recovery uses a confirmed bounded window and never claims dates before evidence arrives.
- [ ] #3 Real SQLite tests cover both calendar extremes, a two-provider restart and denied execution, with one idempotent recovery.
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
