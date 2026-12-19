---
id: TASK-47792
title: Restore the briefing wiring test's ChaChaNotes stand-in before quit
status: Done
created_date: 2026-12-18 22:31
labels:
- tests
- scheduling
- dev-red
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/Scheduling/test_briefing_handler.py::test_the_real_app_wiring_getter_reads_chachanotes_db_live_not_frozen_at_boot fails on dev 9408f19d0d: the test assigns a bare object() to app.chachanotes_db and leaves it there, and quit's _close_main_databases (app_lifecycle.py, since TASK-38955's a4e402e784 on 2026-11-05) reads is_memory_db on it, so the pilot's teardown raises AttributeError. No CI lane runs Tests/Scheduling, so the red went unnoticed. Found by the TASK-47540 implementer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test restores app.chachanotes_db before the pilot exits, so quit sees None
- [x] #2 The test and its file pass; the assertion about the live getter is unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on dev
2. Restore app.chachanotes_db to None after the getter assertion
3. Run the node alone and the file
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test drift, not a product defect: the getter assertion still passes; only teardown failed. Dev 9408f19d0d: node alone failed (AttributeError: 'object' object has no attribute 'is_memory_db', app_lifecycle.py:417); file -n 4: 1 failed, 24 passed. Fix: app.chachanotes_db = None after the assertion, with a comment naming TASK-38955. After: node alone 2/2 passed; file -n 4 25 passed (macOS, 2026-12-18). The file is on no PR lane (nothing under .github/workflows or scripts names Tests/Scheduling); laning it is out of scope here.

Superseded on dev: 065999bfa9 (TASK-47560, merged in #4251 at 2026-12-18 23:56 UTC) added the same line, `app.chachanotes_db = None  # shutdown expects a real DB or None`, after the same assertion. Rebasing onto dev e7a957f21f therefore dropped this branch's edit in favour of dev's, and the PR keeps only the task records. On dev e7a957f21f the node passes alone. Changed: no test file on the final branch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The briefing wiring test clears its ChaChaNotes stand-in before the pilot exits, so quit's database close no longer trips on it. Dev's TASK-47560 work landed the same one-line fix first, so this task records the cause only. Test-only.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
