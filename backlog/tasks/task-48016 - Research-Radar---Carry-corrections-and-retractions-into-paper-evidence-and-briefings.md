---
id: TASK-48016
title: Research Radar - Carry corrections and retractions into paper evidence and
  briefings
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
- tldw_chatbook/Subscriptions/radar_history.py
- tldw_chatbook/Subscriptions/radar_review.py
dependencies:
- TASK-47568
- TASK-47571
- TASK-47573
- TASK-47578
assignee:
- '@codex'
updated_date: 2026-12-20 22:38
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a correction was recorded, briefing annotation still included the original finding and finalization produced no correction warning. The pair and synthesis paths check notices, but the ordinary card-to-briefing path does not.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48016) · Reproduced

- `tldw_chatbook/Subscriptions/radar_briefing.py` · lines 54–108
- `tldw_chatbook/Subscriptions/briefing_service.py` · lines 830–853
- `tldw_chatbook/Subscriptions/radar_history.py` · lines 111–133
- `tldw_chatbook/Subscriptions/radar_review.py` · lines 55–93
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A known correction, retraction or superseding version is visible against affected evidence even when the notice itself falls outside the briefing selection.
- [x] #2 Affected findings cannot appear as current, unqualified support in prompts or published reports. Recheck notices arriving during generation and preserve original history.
- [x] #3 Tests cover a correction before generation, a retraction in flight, a distinct unaffected work and the warning shown when reopening an older conclusion.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Extends [ADR-433](../decisions/433-research-radar-source-ownership.md) for private revision history and the conditions for using current claims.

Share explicit editorial state across review and briefing paths. Test original and in-flight notices, unaffected papers and historical report reopening.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_history.py now resolves direct editorial notices and higher provider versions for cards, paper review and briefing generation. briefing_service.py checks again inside the publication transaction and withholds an unsafe narrative. The Reports and Watchlists previews add current warnings without rewriting the old report. Tested a correction outside selection, a retraction during generation, an unaffected paper and reopening the report.

[ADR-419](../decisions/419-radar-evidence-revisions.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See Tests/Subscriptions/test_radar_revisions.py and the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48016-through-task-48020) for the targeted tests, serial rerun and existing static findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
