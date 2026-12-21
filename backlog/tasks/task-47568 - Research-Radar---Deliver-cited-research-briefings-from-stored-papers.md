---
id: TASK-47568
title: Research Radar - Deliver cited research briefings from stored papers
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
dependencies:
- TASK-47565
updated_date: 2026-12-20 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Summarize new publications without another collection or schedule.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A mixed list collapses repeated academic works within a briefing and retains all contributing item links and normal feed entries.
- [x] #2 Output shows why each paper matched, evidence scope and incomplete coverage. Invalid references cannot appear as verified citations.
- [x] #3 Tests cover curated selection, independent list watermarks, no model on empty input, failed generation retry and reopening the existing Report.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Enrich selected papers before prompt assembly. Retain full provenance while grouping duplicate evidence. Verify citations, failed retries and reopening reports.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Implement the provider and storage boundaries in ADR-418 with existing scheduling and briefing clocks under ADR-407.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-418 evidence grouping in radar_briefing and briefing_service. Mixed lists keep feeds and all source item links. Reports include paper titles, search matches, evidence limits and gaps. Unknown item citations are marked unverified. The SQLite briefing test covers retry, empty input, curated picks, independent watermarks and reopening through Reports.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
