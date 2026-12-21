---
id: TASK-48085
title: Research Radar - Separate untrusted report prose from exact quotations
status: Done
created_date: 2026-12-20 23:28
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Generated Markdown can reproduce the exact quotation heading, field, source ID and offsets used for verified passages. The imitation survives even when real verification becomes unavailable.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48085)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Model-authored headings, lists, links and code fences cannot present text as an application-verified passage or human judgment in Reports or its Markdown outputs.
- [x] #2 Only a current passage with its bound input, version and offsets can occupy the verified section. Revocation or replacement leaves an unambiguous unavailable state.
- [x] #3 Tests exercise forged sections with valid selected IDs, reopened and historical reports, ordinary legitimate prose and real passage links.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Separate untrusted text from application-rendered evidence at publication and historical read. Test forged Markdown, unavailable bindings and authentic passages.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_briefing.py isolates model text as literal Markdown, treats older mixed bodies as unverified and rechecks bound passages. Both report export screens refresh after the picker. briefing_export.py documents refusal on unavailable access. The final audit and Artifacts screen tests cover forged headings, links and fences, older reports, legitimate quotations and revocation during export.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-first-five-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
