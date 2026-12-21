---
id: TASK-48125
title: Research Radar - Keep negation and qualifiers in reported findings
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/radar_cards.py
- tldw_chatbook/Subscriptions/radar_synthesis.py
- tldw_chatbook/Subscriptions/radar_briefing.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A quote that removes a negation can be labeled a reported finding in a note draft and displayed without context in Reports even though the comparison flow rejects it.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48125)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A cropped, ambiguous or truncated finding cannot be promoted to an affirmative finding in Read, briefing inputs, Reports, exports or note drafts. A reviewer can inspect its source context or see why support is unavailable.
- [x] #2 Intact passages retain exact source coordinates. Valid sibling fields remain usable and reopening an old result applies the same evidence rule without rewriting accepted notes.
- [x] #3 Run the shared sentence examples across these outputs, including a negation, qualifier, repeated sentence, title match, truncation and intact control. Extend the existing offline comparison where applicable.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Use the shared server sentence cases for card extraction, Read, prompt, report and synthesis checks. Apply one local context check at passage resolution, preserving exact spans and safe sibling fields.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Centralized exact sentence and occurrence checks in radar_cards.py. radar_analysis.py and radar_review.py carry the abstract cutoff through stored-result reads without changing the billed prompt. Tests cover Read, briefing inputs, reopened reports, exports and note drafts, including a legacy binding and an intact qualified control. Extended the shared server examples.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
