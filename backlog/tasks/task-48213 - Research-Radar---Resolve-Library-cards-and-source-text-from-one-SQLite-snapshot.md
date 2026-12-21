---
id: TASK-48213
title: Research Radar - Resolve Library cards and source text from one SQLite snapshot
status: To Do
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_review.py
- tldw_chatbook/DB/Subscriptions_DB.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A second connection replaced an abstract between card verification and the paper lookup. Library returned a quote from the old abstract beside the replacement text.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48213)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every returned paper binds card, notices, provider, version and displayed passage to one consistent read or is withheld.
- [ ] #2 A fresh read after replacement, correction or deletion cannot reuse the old claim. Existing checks before display, pair decisions and note acceptance still run.
- [ ] #3 A second SQLite connection commits a change during single and multi-paper reads. Tests verify coherent results and no read lock held across retrieval or user interaction.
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
