---
id: TASK-48018
title: Research Radar - Make analysis discovery respect changed evidence and prompt
  revisions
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
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/UI/Watchlists_Modules/radar_details.py
dependencies:
- TASK-47572
- TASK-47573
assignee:
- '@codex'
updated_date: 2026-12-20 22:39
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a completed job, changing the bounded abstract removed the ready card. Discovery still saw a done job for the same item, route and model. The item had no current card or replacement job. This was a controlled input-change probe, not a live update.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48018) · Reproduced

- `tldw_chatbook/Subscriptions/radar_analysis.py` · lines 49–77,151–171,216–237
- `tldw_chatbook/UI/Watchlists_Modules/radar_details.py` · lines 16–32,119–134
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A changed authorized input or prompt revision has an explicit stale state and a user-visible path to analyze the new evidence. Completed historic results retain their original identity.
- [x] #2 An unchanged key is never billed again. No additional charge occurs without applicable consent, disclosed limits and the usual reservations.
- [x] #3 Tests cover a corrected abstract, changed prompt, restart, disable, same-model retry and shared lists with exactly one job for the approved revision.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Extends [ADR-433](../decisions/433-research-radar-source-ownership.md) for private revision history and the conditions for using current claims.

Compare full analysis keys during discovery. Keep old results and require approval for new revisions. Verify budget, restart and disable behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_analysis.py checks exact input and prompt keys, preserves completed results and verifies the current lease and input before dispatch. The Approve revisions control in radar_details.py uses the displayed route and existing daily reservations. Tests cover explicit approval, unchanged keys, retries, changed abstracts and prompts, restart, disable and a shared watch.

[ADR-419](../decisions/419-radar-evidence-revisions.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See Tests/Subscriptions/test_radar_revisions.py and the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48016-through-task-48020) for the targeted tests, serial rerun and existing static findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
