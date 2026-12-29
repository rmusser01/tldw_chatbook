---
id: TASK-32585
title: 'Library Notes: reaching the Manage sync folders buttons takes about 23 Tabs'
status: Done
assignee:
  - '@claude'
created_date: '2026-09-14 22:47'
updated_date: '2026-12-28 19:15'
labels:
  - library
  - notes
  - rider
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Measured by wave-4 group 3 (task-32534) and declared out of its ACs. Tab order on the Library screen is screen-wide, so from where a reader lands, the root controls in Manage sync folders are roughly 23 Tab presses away. The wave made those controls honest — each names its action in the footer now — but honest controls a keyboard user cannot reach in fewer than two dozen presses are still unreachable in practice. The Notes editor and Import once both solved this by keeping Tab inside the task and using F6 to leave (task-32246, task-32540); the roots list has no such containment.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tab from the roots list stays within the roots task, as it does in the note editor and Import once
- [x] #2 F6 and Escape remain the ways out
- [x] #3 The Tab count from arrival to the first root control is measured before and after and both numbers recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check whether Tab already stays inside the page.
2. Count the Tabs from arrival to the first button of a folder, with and without that rule.
3. Pin it with a test that presses the real keys.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The code was done already: commit `a2f73addfe` (task-32608, one day after this task was filed) keeps Tab inside the Work pane for every page that fills it, Manage sync folders included. This task only needed the count and a test.

Tab presses from **‹ Notes**, which has focus when the page opens, to **Review** of the first folder:

| Terminal | Rule switched off | Now |
|---|---|---|
| 235x52 | 34 | 2 |
| 80x24 | 6 | 2 |

45 Tabs in a row never leave the page. Escape goes back to the Notes list. F6 leads out, and since TASK-56843 back in as well.

`test_tab_stays_in_manage_sync_folders` in `Tests/UI/test_library_notes_pages_beside_the_list.py` presses Tab through one full round on the page.
<!-- SECTION:NOTES:END -->
