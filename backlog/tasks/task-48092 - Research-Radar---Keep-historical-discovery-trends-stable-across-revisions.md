---
id: TASK-48092
title: Research Radar - Keep historical discovery trends stable across revisions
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
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_trends.py
- tldw_chatbook/Subscriptions/radar_history.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A new abstract received the day after a report ended changed the earlier period’s topic count. The report groups by first discovery while matching on mutable reader content.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48092)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A fixed historical comparison uses discovery-time evidence for counts and examples. A later abstract or title revision cannot introduce or erase an earlier topic hit.
- [x] #2 Distinct-work totals, co-occurrence, search scope and coverage warnings remain correct. Unavailable historical evidence is disclosed without inventing a baseline.
- [x] #3 A clock-controlled regression compares the same closed periods before and after a revision and reopen, including title-only discovery and alias consolidation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Compare closed periods across revisions and reopen. Select original discovery receipts per resolved work, disclose unavailable evidence and test scoped counts and examples.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Subscriptions/radar_trends.py selects the discovery run’s first receipt after resolving aliases. Missing evidence retains totals, labels partial counts and withholds comparisons. Clock-controlled tests cover title-only discovery, abstract revisions, late DOI consolidation and reopen. Updated the older trend fixtures to include discovery receipts.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
