---
id: TASK-45318
title: Lane five test files that round 33 made green
status: Done
assignee:
  - '@claude'
created_date: '2026-12-06 19:00'
updated_date: '2026-12-06 19:30'
labels:
  - follow-up
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 33's review: these files had reds fixed this round but run in no named lane, so they can rot unseen: the Console dispatch-recovery fix rounds 2-4, `Tests/Backup_Recovery/test_first_note_backup.py` and `Tests/ProductionApp/test_backup_restore_composition.py`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each file runs in a named lane (or its absence is justified in the lane census)
- [x] #2 The chosen lanes keep their margins, with measured serial seconds recorded
- [x] #3 Each newly laned file is shown collected by its lane's exact argv
<!-- AC:END -->

## Implementation Plan

1. Measure the files serially; read the two candidate lanes' nightly times.
2. Append the fix-round files to plugins-recovery-ui's dispatch-recovery step (and its junit "Require" step), the two backup files to backup-recovery-binding-dev's first step; update the pins.

## Implementation Notes

- Fix rounds 2-4 (32 tests, 33.9 s serially on macOS at load 8) join `plugins-recovery-ui` (macOS, runs on every `ci:full` PR and the nightly), after round 1 in the same invocation; the junit check now requires all six files. That job took 10.0-14.7 of 25 min on the 12-05 and 12-06 nightlies, so about 15.5 at worst.
- `test_first_note_backup.py` (4 tests, 62.3 s serially) and `test_backup_restore_composition.py` (3 tests, 45.5 s), both child-process backup tests, join `backup-recovery-binding-dev`'s first step (-n 4). That job runs on the nightly only (not on a PR, not on `ci:full`); it took 14.0 of 40 min on 12-06, so about 16 with them.
- `--collect-only` with each step's exact argv selects all five files. Pins: `DISPATCH_RECOVERY_TARGETS`, `BACKUP_BINDING_SUITE_TARGETS` and the report test in `Tests/CI/test_ci_queue_pressure_contract.py`.
