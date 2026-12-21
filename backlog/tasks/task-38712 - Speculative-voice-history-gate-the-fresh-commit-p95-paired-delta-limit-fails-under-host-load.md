---
id: TASK-38712
title: "Speculative-voice history gate: the fresh-commit p95 paired-delta limit fails under host load"
status: Done
assignee: ['@codex']
created_date: 2026-11-04 00:59
labels:
- follow-up
- performance
- perf-guard
priority: medium
references:
- Packaging/speculative_voice_history_gate.py
- Tests/Performance/test_speculative_voice_latency.py
- .github/workflows/perf-guard.yml
dependencies:
- TASK-36510
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 6 of the 2026-10-23 follow-up burn-down, while TASK-36510 was being implemented (PR #3395, into #3345's branch; not on dev at c2cdb6b82e). Code references checked on dev c2cdb6b82e, 2026-11-03.

`Tests/Performance/test_speculative_voice_latency.py::test_completed_pair_history_gate_meets_large_history_thresholds` is a strict xfail on dev (:71-78) until TASK-36510 indexes the eight message-locator columns. perf-guard's "Run Console tab-publication and voice gates" step (perf-guard.yml:171) runs it, so it runs for real once TASK-36510 lands and its marker is removed.

The gate (`Packaging/speculative_voice_history_gate.py`) builds a 1,000-row baseline and a 100,000-row history and times 40 ABBA-ordered trials per operation. `_operation_report` (:455-481) passes an operation only if the large p95 is at most 100 ms, the median paired delta is at most 2 ms, and the p95 paired delta is at most 10 ms (`P95_DELTA_THRESHOLD_MS`, :32). Both the fresh-commit and the uncertain-retry reports use it (:563-564).

On TASK-36510's branch, the fresh-commit p95 paired delta exceeded 10 ms in 7 of 11 direct gate runs at host load 27-42, with deltas of 11.8-24 ms. The noise is symmetric and is not a slope: baseline maxima reached 918 ms, deltas went as low as -785 ms, and the median deltas were 0.06-0.7 ms. `_percentile` takes the 38th of 40 sorted paired deltas, so three scheduler stalls on the large side of a pair decide it. perf-guard's runners are shared, so the node will flake there in the same way.

The gate's purpose is to catch a locator column that is scanned instead of indexed, which grows with history size. The pass rule should catch that and not catch host load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With TASK-36510's indexes in place, the history gate passes in 10 of 10 direct runs at a host load of 25 or more, with the load and the per-run deltas recorded in the task notes
- [x] #2 With one of the eight locator indexes removed (a real regression), the gate fails in 10 of 10 runs under the same pass rule, recorded the same way
- [x] #3 The pass rule and its thresholds are documented next to the constants, with the measurements that chose them
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: backlog/decisions/338-low-latency-speculative-duplex-voice-pipeline.md
Reason: Test-only shared-runner measurements. Preserve the release qualification wall-clock contract.

1. Time the same transaction with wall and thread CPU clocks. Keep qualification on the original wall limits.
2. Require the original numeric limits on CPU time and indexed searches in the shared-runner test. Retain complete wall measurements for diagnosis.
3. Compare ten direct runs with all indexes and ten with the assessments message index dropped on both benchmark databases, recording load and deltas.

## Implementation Notes

The shared-runner gate in `Packaging/speculative_voice_history_gate.py` checks thread CPU time on the same transactions as the wall clock. Both operations retain the 100 ms large p95, 2 ms median paired delta and 10 ms p95 paired delta limits. Thread CPU excludes scheduling and I/O waits. The shared-runner report includes the original wall samples, limits and outcome, and `Tests/Performance/test_speculative_voice_latency.py` prints both summaries. Release qualification continues to require elapsed lock time under ADR-338. Tests cover a release wall overrun and a scan with fast timings.

Alternated ten pairs of direct `run_shared_runner_history_gate` calls in fresh temporary directories on macOS. For each missing-index run, dropped `idx_response_rule_assessments_message` from both populated databases just before reading their plans. Each run used 10 warmups and 40 ABBA trials. All ten indexed runs passed without scans. All ten missing-index runs failed with two scans. The CPU timings alone would have missed this regression.

Load is the one-minute average at run start. Each timing cell lists paired median, paired p95 and large p95 in milliseconds, rounded to three decimals. Fresh means fresh commit and retry means uncertain retry.

| Run | Index | Load | Scans | Result | CPU fresh | CPU retry | Wall fresh | Wall retry |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| 1 | Present | 84.87 | 0 | Pass | -0.130 / 1.325 / 9.861 | 0.063 / 0.433 / 1.823 | -2.325 / 196.131 / 226.433 | 0.050 / 19.904 / 49.532 |
| 1 | Dropped | 91.65 | 2 | Fail | 0.499 / 1.519 / 8.169 | 0.366 / 0.710 / 2.051 | 0.240 / 200.277 / 211.217 | 0.377 / 1.448 / 3.169 |
| 2 | Present | 90.06 | 0 | Pass | 0.127 / 1.434 / 7.773 | 0.037 / 0.292 / 1.595 | -0.412 / 163.156 / 171.480 | 0.035 / 1.763 / 2.991 |
| 2 | Dropped | 90.46 | 2 | Fail | -0.016 / 1.389 / 10.151 | 0.378 / 0.763 / 1.951 | 0.359 / 210.645 / 222.064 | 0.421 / 3.602 / 5.316 |
| 3 | Present | 102.93 | 0 | Pass | 0.174 / 1.049 / 8.641 | 0.003 / 0.221 / 1.695 | 1.001 / 90.624 / 177.435 | -0.041 / 13.879 / 15.344 |
| 3 | Dropped | 104.36 | 2 | Fail | 0.202 / 1.381 / 9.241 | 0.342 / 0.672 / 2.094 | 0.086 / 310.756 / 361.163 | 0.360 / 5.629 / 7.360 |
| 4 | Present | 119.67 | 0 | Pass | -0.101 / 1.319 / 8.099 | 0.039 / 0.411 / 1.652 | -0.309 / 174.959 / 186.062 | 0.087 / 1.403 / 2.529 |
| 4 | Dropped | 134.70 | 2 | Fail | 0.332 / 1.920 / 8.724 | 0.397 / 0.604 / 2.205 | 2.702 / 171.551 / 185.294 | 0.531 / 6.682 / 27.048 |
| 5 | Present | 148.40 | 0 | Pass | -0.026 / 0.973 / 8.103 | 0.024 / 0.440 / 1.654 | 0.980 / 182.874 / 236.014 | 0.036 / 7.532 / 9.555 |
| 5 | Dropped | 151.14 | 2 | Fail | 0.199 / 1.279 / 8.156 | 0.362 / 0.982 / 2.166 | -2.893 / 33.160 / 58.174 | 0.361 / 26.482 / 28.420 |
| 6 | Present | 141.87 | 0 | Pass | -0.227 / 1.488 / 8.049 | -0.008 / 0.335 / 1.772 | -1.827 / 35.603 / 76.038 | 0.168 / 16.710 / 24.102 |
| 6 | Dropped | 139.19 | 2 | Fail | 0.232 / 2.543 / 8.763 | 0.400 / 0.635 / 2.084 | 0.043 / 302.088 / 308.823 | 0.617 / 5.656 / 7.957 |
| 7 | Present | 137.17 | 0 | Pass | -0.136 / 0.809 / 9.639 | 0.109 / 0.304 / 1.809 | -0.432 / 178.244 / 191.274 | 0.090 / 1.996 / 5.178 |
| 7 | Dropped | 134.93 | 2 | Fail | 0.288 / 1.198 / 9.133 | 0.293 / 0.631 / 1.990 | 0.693 / 192.967 / 204.788 | 0.357 / 1.561 / 3.974 |
| 8 | Present | 121.01 | 0 | Pass | -0.086 / 1.455 / 8.146 | 0.003 / 0.310 / 1.737 | -0.327 / 131.520 / 166.754 | 0.011 / 1.517 / 4.023 |
| 8 | Dropped | 124.69 | 2 | Fail | 0.262 / 1.685 / 8.261 | 0.337 / 0.677 / 2.078 | -0.155 / 147.226 / 161.875 | 0.371 / 2.482 / 4.415 |
| 9 | Present | 116.63 | 0 | Pass | 0.213 / 0.800 / 7.815 | 0.058 / 0.411 / 1.741 | 0.706 / 25.514 / 57.219 | 0.080 / 1.615 / 5.772 |
| 9 | Dropped | 108.50 | 2 | Fail | 0.435 / 1.378 / 8.874 | 0.364 / 0.720 / 2.238 | 4.576 / 112.659 / 176.401 | 0.311 / 15.017 / 18.512 |
| 10 | Present | 117.28 | 0 | Pass | -0.092 / 0.642 / 7.733 | 0.016 / 0.351 / 1.696 | -1.359 / 89.289 / 106.134 | -0.056 / 1.769 / 3.688 |
| 10 | Dropped | 126.73 | 2 | Fail | 0.345 / 1.726 / 8.960 | 0.339 / 0.667 / 1.978 | 0.891 / 95.707 / 109.213 | 0.323 / 2.368 / 3.695 |
