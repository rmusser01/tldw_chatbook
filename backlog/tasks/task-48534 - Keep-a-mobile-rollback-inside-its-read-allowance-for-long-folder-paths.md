---
id: TASK-48534
title: Keep a mobile rollback inside its read allowance for long folder paths
status: In Progress
assignee: []
created_date: 2026-12-24 19:00
updated_date: 2026-12-24 19:00
labels:
- backup
- mobile
priority: medium
references:
- tldw_chatbook/Backup_Recovery/capture_service.py
- tldw_chatbook/Backup_Recovery/mobile_builtin_preservation.py
- Tests/Backup_Recovery/test_mobile_safety_geometry.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A mobile rollback has a fixed read allowance of 16 MiB for its private checks (ADR-244), and most charges grow with the length of the folder paths. When it runs out, the rollback stops with `mobile_trace_input_limit`.

TASK-48504 removed two charges that were too high. The margin is still thin. `test_genuine_covering_unprefixed_multiroot_source` was measured from a pytest folder of about 100 characters, after the first of those fixes:

- `_mobile_stage_names`: 16,818,087 bytes, 0.2% over the 16,777,216 available. `_capture_names` prices every registered folder again for each captured path (5.1 million).
- Three calls of `_mobile_safety_members` on one allowance: 17,277,175 bytes, 3% over. Reading the journal records takes about a third.

From a folder about 20 characters shorter the allowance is enough. The default pytest folder on macOS is about as long as the failing one, so the test can fail there. A profile with long paths or more registered folders can meet the same limit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The geometry test passes from the default pytest folder on macOS
- [ ] #2 The price of a captured path no longer grows with the number of registered folders, or the reason to keep it is written down
- [ ] #3 A user whose rollback still meets the limit gets a message that names the cause
- [ ] #4 A profile at a folder path of about 220 characters can be rolled back, and the mobile start-up check accepts it afterwards
- [ ] #5 An oversized path or path list is still refused
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on current dev with a long pytest folder; record which line spends each allowance.
2. Compare the charges with the memory Python really uses for the same path work.
3. Price a parent walk by what the parents hold, and charge repeated, already dropped work once.
4. Prove it with a failing test first, then the full mobile tests at long paths.
<!-- SECTION:PLAN:END -->
