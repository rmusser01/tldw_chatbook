---
id: TASK-48011
title: Research Radar - Recover expired continuations and honor provider retry timing
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Research_Interop/academic_providers.py
dependencies:
- TASK-47565
- TASK-47567
assignee:
- '@codex'
updated_date: 2026-12-20 22:11
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An errored window at page 1001 remained at page 1001 ten days later. A fixed 15-minute rate-limit delay and ordinary cadence are the only visible retry choices. There is no distinct expired-continuation path.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48011) · Code gap

- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 28–47,117–127,265–284,315–352
- `tldw_chatbook/Research_Interop/academic_providers.py` · lines 123–162
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A classified expired or invalid continuation replays the same frozen window from a safe point without advancing past unprocessed results.
- [x] #2 Rate limits respect valid retry hints. Transient failures have bounded backoff and permanent page limits produce an actionable incomplete state instead of endless identical retries.
- [x] #3 Fake-clock restart tests verify displayed retry timing, healthy-provider progress, bounded work and zero duplicate alerts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Reuse the local retry limits and server gateway conventions. Test provider hints, transient backoff, expired offsets and hard limits across restart with a controlled clock and alert counters.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Collection now replays an expired continuation once on the same dates and stops at a hard page limit with guidance in Runs. academic_providers.py, radar.py and radar_collection.py use the local Watchlists delay bound and the two retry formats accepted by the sibling tldw_server discovery gateway. Restart tests cover retry timing, independent progress and a single alert.

[ADR-433](../decisions/433-research-radar-source-ownership.md) applies. See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48011-through-task-48015) and Tests/Subscriptions/test_radar_windows.py. Targeted tests passed, formatting passed and no new lint or security findings appeared.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
