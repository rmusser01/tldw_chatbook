---
id: TASK-48441
title: Fix the two stale save tests of the Personas character-changed file and lane it
status: Done
assignee:
  - '@claude'
created_date: '2026-12-23 21:45'
labels:
  - tests
  - personas
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two tests in `Tests/UI/test_personas_character_changed.py` have been red on dev since the character save started passing the submitted form (`submitted_snapshot`) to its worker: the test's stand-in worker does not take that argument. They cover saving a character that was also changed from the Console. No CI lane runs the file, so nothing reported it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The whole file passes on current dev
- [x] #2 The save tests fail if the submitted form is not passed on to the save worker
- [x] #3 The file runs in the UI gate, so a new red is reported
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Give the stand-in worker the product's keyword and record it; send a snapshot with the save and assert it arrives.
2. Check that dropping the argument in the product makes the tests fail.
3. Add the file to the UI gate census and raise its floor.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The two tests failed with `TypeError: ... unexpected keyword argument 'submitted_snapshot'`; the product was right. The stand-in worker now requires that keyword and records it, the save sends one, and both tests assert it arrives. The whole file passes (14 tests). With the argument dropped from the save handler, exactly those two tests fail.

The file is listed whole in `scripts/ui_pr_gate_census.txt`.
<!-- SECTION:NOTES:END -->
