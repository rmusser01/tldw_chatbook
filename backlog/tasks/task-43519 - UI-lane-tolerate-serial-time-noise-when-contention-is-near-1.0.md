---
id: TASK-43519
title: 'UI lane: tolerate serial-time noise when contention is near 1.0'
status: To Do
assignee: []
created_date: '2026-11-30 06:42'
labels:
  - ci
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up from the fourth review of TASK-43400. test_the_pins_hold_after_a_healthy_hybrid_recording (Tests/CI/test_ui_lane_hybrid.py:175-205) re-measures contention from the committed stream times against the serial times. MIN_CONTENTION is 1.0 (scripts/ci/check_ui_pr_gate_census.py:125). After a hybrid recording at c=1.03, the ADR's serial refresh with serial times 5% slower gives 'measured contention 0.981 ... outside [1.0, 2.5]', so that refresh PR goes red; the real recorder would also refuse the next hybrid run. Also: state the 38:10 stream stop next to the 38.0-min sizing in ADR-103 (about line 845) and the derived-artifacts.yml comment (about line 1189); the real slack above the pin is about 12%.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A serial refresh with serial times up to 10% slower than the hybrid recording's reference keeps Tests/CI green when the true contention is near 1.0 (lower MIN_CONTENTION to about 0.9, or skip the pin check when the committed state cannot be calibrated)
- [ ] #2 ADR-103 and the workflow comment state the 38:10 stream stop beside the 38.0-min sizing
<!-- AC:END -->
