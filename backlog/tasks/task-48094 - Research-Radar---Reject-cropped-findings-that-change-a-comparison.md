---
id: TASK-48094
title: Research Radar - Reject cropped findings that change a comparison
status: Done
created_date: 2026-12-20 23:30
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_cards.py
- tldw_chatbook/Subscriptions/radar_pairs.py
- tldw_chatbook/Subscriptions/radar_synthesis.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The exact substring “recall increased.” inside “We found no evidence that recall increased.” triggered a replication suggestion. Keeping the whole sentence produced uncertainty. The server verifier already checks sentence boundaries.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48094)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A finding that omits a negation, qualification or limiting clause cannot support a replication or contradiction suggestion. Reviewers can inspect the original context and source version.
- [x] #2 Unambiguous complete findings with comparable questions, populations and methods still work. Stale judgments from an unsafe comparison cannot appear as current in reports or note drafts.
- [x] #3 Regression examples cover the cropped and complete sentences, numbers, multiple occurrences, differences in punctuation and a legitimate positive comparison. Compare server boundary cases without importing its runtime.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Compare tldw_server sentence-boundary examples with local card context. Require intact findings before directional suggestions and invalidate outdated pair decisions. Test review, Reports and drafts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_pairs.py and radar_review.py require an intact, uniquely located abstract sentence before suggesting a direction. Pair review includes the version and uncertain source context. The classifier revision invalidates earlier decisions. radar_briefing.py rechecks stored comparison labels. Local regressions and seven offline server verifier cases cover cropped context, numbers, punctuation and repeats. The server retains explicit offsets while local text-only duplicates require abstention.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-first-five-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
