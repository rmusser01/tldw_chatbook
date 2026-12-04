---
id: TASK-38716
title: "PR Fast Lane and the Console P0 gate run at their time caps"
status: To Do
assignee: []
created_date: 2026-11-04 00:59
labels:
- follow-up
- ci
- needs-owner-decision
priority: high
references:
- .github/workflows/derived-artifacts.yml
- backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 6 of the 2026-10-23 follow-up burn-down. Checked on dev c2cdb6b82e, 2026-11-03. The figures below are job wall times (`started_at` to `completed_at`), read with `gh api` from the 200 most recent `derived-artifacts.yml` pull-request runs (jobs started 2026-11-01 09:13Z to 2026-11-04 00:43Z).

**PR Fast Lane** (`pr-fast-lane`, `timeout-minutes: 35`, derived-artifacts.yml:255):
- Jobs started on 2026-11-03: 44 successful runs, median 31.5 min, p95 34.5, max 34.7. Including the 25 failed runs: median 31.8, p95 34.3. Two runs were cancelled at 35.0 and 35.5 min, which is the cap.
- The whole window: 52 successful runs, median 31.4, p95 34.5, max 34.7.

**Console P0 regression gate** (`console-p0-gate`, `timeout-minutes: 20`, :940):
- Jobs started on 2026-11-03: 56 successful runs, median 18.2 min, p95 19.6, max 20.0. Nine more were cancelled at 20.2-20.9 min, consistent with the cap cancelling them.

**Stale timing comments.**
- The `pr-fast-lane` comment (:246-254) still records TASK-34916's replay: "median 16.1 / max 20.8 min, 14 min under the cap". The inline note on its timeout cites a 27m46s worst case.
- The `console-p0-gate` comment (:924-936) estimates about 9 min and records TASK-34986's "median 11.6 / max 13.9".

Both jobs are back where TASK-34916 and TASK-34986 started. Those tasks fixed it by moving steps into a new job, and the comment's own rule is "add a job (a shard), not minutes". Every new job costs one more concurrent runner per PR (ADR-103). Runner capacity is the owner's call, so the remedy needs the owner's decision first: a shard, a split, or a cap change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's decision on the remedy (shard, split or cap change) is recorded in the task notes
- [ ] #2 Over at least 20 pull-request runs after the change, the PR Fast Lane's p95 job time is at least 5 minutes under its cap and the Console P0 gate's is at least 4 minutes under its cap; the window and the figures are recorded in the task notes
- [ ] #3 No test leaves the required check to achieve it
- [ ] #4 Both jobs' timing comments in the workflow state the measured median and maximum and the window they came from, and the contract tests that pin the lanes reflect the new layout
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-11-05 CI evidence, added during round-8 filing. No remedy is decided here; AC#1 still needs the owner's decision.

**PR Fast Lane, as read by the reviewer.** On 2026-11-05 the reviewer read 54 `PR Fast Lane` jobs that started between 2026-11-04 04:49Z and 2026-11-05 20:34Z.
- Successful runs had a median of 32.0 min and a maximum of 34.8 min, against the 35-minute cap.
- 8 jobs were cancelled at the cap.

**Filer's cross-check, first attempts only.** The filer read the first attempt of each `derived-artifacts.yml` pull-request run with `gh api`, giving 41 `PR Fast Lane` jobs in the same window:
- 13 successful: median 32.0 min, maximum 34.8 min.
- 10 failed.
- 17 cancelled: 7 at 35.3 min (the cap), 8 before reaching it, and 2 at 54.2 and 60.2 min.
- 1 skipped.

**Console P0 regression gate.** It was cancelled at its 20-minute cap on #3412: job 127602265822 in run 42127370254, branch fu/r8-endpoint, started 23:32:24Z, cancelled 23:52:42Z (20.3 min).

- 2026-12-03 (Roleplay frame B3, TASK-33910.5): one more data point, filed here instead of a new task. On PR #3981 (label ci:full, run 47183209854, a heavily loaded day with 50+ queued runs repo-wide), `PR Fast Lane` (job 144547741637, started 21:03:10Z) was cancelled at 21:38:25Z (35.2 min) at 84% of its tests. Its slowest file was `Tests/UI/test_mcp_workbench.py`, at about 630 s under runner contention. B3 adds only seconds to this lane, and the lane was also red on dev's four module-ratchet rows. The cap overrun exists on dev today; B3 does not fix it.
<!-- SECTION:NOTES:END -->
