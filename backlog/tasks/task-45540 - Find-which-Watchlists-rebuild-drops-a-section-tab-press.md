---
id: TASK-45540
title: Find which Watchlists rebuild drops a section tab press
status: To Do
created_date: 2026-12-07 20:38
labels:
- watchlists
- bug
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45539 retried a lost Notifications tab press in a test fixture. In the 12-07 nightly and 4 of 7 local runs, a press made right after the Watchlists screen opened never switched the section. The one captured failure showed the section still 'items', a different #wl-tab-notifications instance from the one pressed, and no inbox load. Every workbench rebuild replaces the tab strip (_build_centre_status_header), and Button.press posts Pressed to the old button. A user's click landing in that window would be lost the same way. Which rebuild runs after mount was not captured, and the race then stopped reproducing (0 of 138 later fixtures).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The rebuild that replaces the tab strip after a press is identified from captured evidence, or the task records that it cannot be reproduced after a bounded attempt
- [ ] #2 If identified, a section tab press made during that rebuild switches the section, shown by a test that fails without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
