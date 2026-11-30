---
id: TASK-43518
title: Automate the UI lane durations re-record
status: To Do
assignee: []
created_date: '2026-11-30 04:10'
labels:
  - ci
  - follow-up
dependencies:
  - TASK-43400
references:
  - scripts/ui_lane_durations.py
  - scripts/ui_lane_durations.json
  - scripts/check_ui_pr_gate_census.py
  - backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner decision of 2026-11-30: the weekly re-record of `scripts/ui_lane_durations.json` stays manual for now, and automating it is a follow-up.

The UI lane deals the census by recorded duration (TASK-43400). Entries added between recordings are charged 6 s and never count against the caps, and Tests/CI keeps 15% of each job's test budget free for them (`GROWTH_MARGIN`). That margin is about six days of the heaviest growth seen, so it holds only if someone re-records from green nightlies about weekly, and sooner after a large census append. Nothing reminds anyone today.

The recorder already takes only green UI shards of `push` or `workflow_dispatch` runs on dev or main, keeps every stored place, and calibrates each hybrid run's contention.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A scheduled job (or the nightly's tail) records from recent green nightlies and opens a PR with the refreshed durations file, never pushing to dev or main directly
- [ ] #2 The PR keeps every stored place (no `--redeal`), so only new entries move, and it runs the UI lane as any durations change does
- [ ] #3 A refusal (a calibration that fails, a run that may not supply durations) fails the job loudly instead of opening a PR
- [ ] #4 When the refreshed seconds leave less than the growth margin, the PR says so and names the procedure (re-deal, then add a shard or runner leg) instead of failing silently
- [ ] #5 The cadence and its owner are recorded in ADR-103's TASK-43400 amendment
<!-- AC:END -->
