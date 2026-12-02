---
id: TASK-44459
title: Keep previous skill-evaluation comparisons available beyond the first 200 run
  rows
status: Done
created_date: 2026-12-02 18:06
priority: medium
references:
- tldw_chatbook/UI/Evals/skill_eval_detail.py
- tldw_chatbook/DB/Evals_DB.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-01 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Open the second-oldest completed report on a bench with at least 201 run rows. The comparison button disappears even though a strictly older report still exists.

Reached through EvalsScreen renders SkillEvalDetail for the selected skill-evaluation run group (UI/Screens/evals_screen.py:3618). Affected code is SkillEvalDetail._previous_group_report; EvalsDB.list_runs.

Evidence (measured). The mounted detail used a disk-backed EvalsDB with real saved reports ordered by explicit creation time. At 2 and 200 rows it returned a baseline composite of 10.0 and one Compare button. At 201 and 202 it returned None and zero buttons for the same report. test_eval_continuation.py::test_detail_pages sets up both boundary controls.

Smallest improvement. Resolve the selected group's chronological key independently of the first page and find the nearest older report-bearing group with a bounded, correctly ordered query or keyset iteration.

Related work. Regression of completed TASK-32890, whose acceptance criteria promise Compare with previous on a completed group. Checked skill-evaluation comparisons, baseline history, 200-row limits and _previous_group_report across Backlog.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The same middle report identifies the same previous baseline with 200, 201 and 202 rows, and never selects a newer report.
- [x] #2 Groups without a report, equal timestamps and the oldest group retain deterministic behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Test comparisons beyond 200 rows and choose the previous valid report through bounded, deterministic database paging.

ADR required: no
ADR path: N/A
Reason: Preserve existing evaluation, storage and UI contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Selected the nearest older report-bearing group in SQLite, with group ID breaking timestamp ties. The same previous report is returned with 200, 201 and 202 rows and skips groups without reports. The six targeted test files passed (79 cases). The repository Ruff ratchet passed. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
