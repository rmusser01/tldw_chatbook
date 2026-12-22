---
id: TASK-47906
title: Re-measure live thinking-block click latency on an idle machine
status: To Do
created_date: 2026-12-22 01:17
labels:
- console
- performance
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47854's live A/B (a rail click while a long live thinking block streams) ran at load average 100-130, and the idle baseline was already 322-492 ms, so the live numbers say the fix helps but not how much a user feels on a quiet machine. The headless bench (Tests/UI/test_console_thinking_live_tail_bench.py) is reproducible; the live click latency needs the same before/after pair on an idle machine.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Before (cea07dab0e) and after (the TASK-47854 fix) click latency is measured on the same idle machine (load average below 4) with the same streamed thinking block, and both medians and maxima are recorded in this task
- [ ] #2 The measurement method (launch, stream, click, timing) is written down so it can be rerun
- [ ] #3 If the after median exceeds 100 ms, a follow-up names the next cost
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
