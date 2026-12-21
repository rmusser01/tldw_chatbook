---
id: TASK-48129
title: Research Radar - Distinguish absent abstracts from substantive revisions
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_history.py
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary missing abstract erases the current text and generates a revision. Restoring the identical text generates another revision. Users receive two alerts for a metadata gap.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48129)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An omitted or empty abstract is recorded as unavailable without presenting it as a substantive change. Restoring the same text produces no extra event or analysis charge.
- [x] #2 History discloses missing evidence and preserves the last observed text with its original attribution. Explicit withdrawals and editorial warnings remain effective and stale findings cannot be presented as current.
- [x] #3 Test text to absent to same text, text to absent to changed text, a first title-only record, restart and a second supplier. Distinct substantive changes still appear once.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise missing and restored text, then preserve the attributed input, expose availability in history and suppress unsupported current claims and analysis.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Updated radar_history.py and radar_analysis.py to preserve the supplying text during metadata gaps, suppress unavailable inputs and compare restoration against the last substantive receipt. Filtered gaps redact excluded text. Added restart, supplier, withdrawal, first title-only, pending and already billed job checks in test_radar_reaudit_completion.py.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
