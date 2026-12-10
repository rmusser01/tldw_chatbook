---
id: TASK-38729
title: "The UI app-string-lookup census pin is stale on dev"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-12-10 21:29'
labels:
- follow-up
- architecture
- tests
priority: medium
references:
- Tests/Architecture/test_app_string_lookup_census.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/Architecture/test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` fails with 'UI: 1276 lookups, pinned 1278. Lower the pin to 1276'. It was already red on dev c2cdb6b82e before the architecture-review Phase 2 merge, and stayed red at every branch of that program's merge chain.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The UI row in the app-lookup census is lowered to the measured count, and the test passes on dev
- [x] #2 The task notes say which dev change dropped the count without lowering the pin
<!-- AC:END -->

## Implementation Plan

1. Trace the latest count change to its first-parent merge on `dev`.
2. Lower the UI pin to the measured count and run the census tests.

ADR required: no
ADR path: N/A
Reason: This updates an existing test fixture to match the measured count.

## Implementation Notes

PR #3487 (`8eddd77221`) removed the literal `_vllm_connection_owner` lookup from the Settings default-model handoff, leaving the UI pin one above the measured count. Lowered the UI row in `Tests/Architecture/app_lookup_census.tsv` from 1,262 to 1,261. The census still requires exact equality.

**2026-11-12 (round-13 closeout).** Round 13's follow-up "UI app-string-lookup pin 1261 vs 1262 red on base ae9f9e8d21" is this task. ff3d2f0f5d (2026-11-11, on dev) lowered the pin to 1261, and the round-13 stack (8b633d0101) only moves app lookups within `tldw_chatbook/UI` (net zero, read from the diff). The PR Fast Lane (architecture-review tests) job is green in PR runs after ff3d2f0f5d (for example run 43248233114, 2026-11-12). AC#1 looks met; ticking it is left to this task's owner.

**2026-12-10 (closeout on dev 9fc2b5ae5b).** Green on dev, so AC#1 is met. ff3d2f0f5d lowered the UI row to 1261 and reached dev with #3492 (c6f6bfc534, 2026-11-11). Later dev commits moved the row in step with their own changes; it is 1310 today (last edits 9fa628fca2, 285ae2c6d5, 9874b59da3, 51e2f2b439 and bfb640e41f), and the test still demands exact equality. Evidence: `run.sh ... pytest Tests/Architecture/test_app_string_lookup_census.py -p no:xdist` gave 68 passed on 9fc2b5ae5b. The file runs in the PR Fast Lane's "Run the architecture-review tests" step (`.github/workflows/derived-artifacts.yml`). No code change.
