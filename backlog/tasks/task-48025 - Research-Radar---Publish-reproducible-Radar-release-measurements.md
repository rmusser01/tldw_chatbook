---
id: TASK-48025
title: Research Radar - Publish reproducible Radar release measurements
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_cards.py
dependencies:
- TASK-47564
- TASK-47568
- TASK-47572
- TASK-47574
- TASK-47579
assignee:
- '@codex'
updated_date: 2026-12-20 23:07
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The design includes a frozen ranking evaluation and individual replay and cost checks. The remaining release measures lack a repeatable end-to-end report with denominators and elapsed time.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48025) · Verification gap

- `tldw_chatbook/Subscriptions/radar_analysis.py` · lines 211–268
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 251–313
- `tldw_chatbook/Subscriptions/radar_cards.py` · lines 43–95
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record the original two-provider acceptance scenario from cold start through a page-two failure, restart, late paper, two independent lists and a subsequent briefing with models disabled and enabled in separate runs.
- [x] #2 Report time to first useful item with its definition, duplicate alerts, unsupported claims, citation resolution, unauthorized sends and per-run token and cost estimates with sample sizes.
- [x] #3 Provide a reproducible offline command and fixtures. Distinguish observed timings and estimated charges from live-provider measurements. Fail the verification on unauthorized sends, duplicate replay events or unresolved verified claims.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Verifies existing boundaries without changing their contracts.

Measure two offline cold runs with recorded providers and a scripted restart. Assert release invariants and publish timings, denominators and cost assumptions.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tests/Subscriptions/test_radar_release.py records two cold databases, provider overlap, a page-two failure, restart, the older late paper, independent list selections and replay. Both offline cases passed with zero duplicate alerts or unauthorized sends. Four of four enabled quotations resolved. The disabled route preserved reading and withheld publication. Published commands, timing definitions, sample sizes and estimated charges in the release measurements.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) extends [ADR-418](../decisions/418-research-radar-source-ownership.md). See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-release.md) for offline evidence, server coordination and test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
