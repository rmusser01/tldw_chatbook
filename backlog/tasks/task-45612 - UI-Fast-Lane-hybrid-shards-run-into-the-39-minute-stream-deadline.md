---
id: TASK-45612
title: UI Fast Lane hybrid shards run into the 39-minute stream deadline
status: To Do
created_date: 2026-12-10 01:09
labels:
- ci
- ui-lane
- nightly
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the 12-09 nightly (run 48270950218) UI Fast Lane (hybrid) runners 0 and 5 failed with no failing test: in each, one stream was still running when the runner stopped it at STREAM_DEADLINE_MINUTES = 39 (both at 10:10:27Z, about 37.5 min after the job started). Runner 0's stream 1 was inside Tests/UI/test_personas_expression_generate.py at 95% of its list; runner 5's stream 2 had printed its durations and was stopped while exiting. The other streams finished between 33 and 37 minutes. The six runner jobs took 31 to 38 minutes in this run and 27 to 39 in the 12-07 nightly, against the 28.8-minute job the 2026-11-30 sizing note in derived-artifacts.yml planned at contention 1.3. That note says a first measured contention above about 1.56 means a 7th runner leg. Adding a leg changes the runner budget, so it needs an owner decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The current contention and per-stream times are measured from recent hybrid runs and recorded here
- [ ] #2 With the owner's decision applied (a 7th runner leg, a rebalance, or another change), no hybrid stream in a nightly runs within 3 minutes of its deadline
<!-- AC:END -->
