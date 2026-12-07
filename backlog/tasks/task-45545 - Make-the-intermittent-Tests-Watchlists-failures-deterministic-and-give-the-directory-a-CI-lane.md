---
id: TASK-45545
title: Make the intermittent Tests/Watchlists failures deterministic and give the directory
  a CI lane
status: To Do
created_date: 2026-12-07 21:47
labels:
- tests
- follow-up
- watchlists
- flaky
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Once Tests/Watchlists stopped raising RecoveryRequired (TASK-45544), two whole-directory runs at -n 6 still had 19 and 21 failures. Eleven failed in both runs and are owned elsewhere. The rest varied between runs and mostly pass alone: pagination (scope and query replacement), collections_screen (star, read toggle, mark-all-read undo, search, hostile input), artifacts_pane (export button, failed-audio error text, on-screen layout) and briefing_presets_ui. Symptoms seen: NoMatches on #artifacts-script-detail, #artifacts-scripts-table and #artifacts-table mid-recompose; a briefing list with region.width == 0; script_audio None; WorkerCancelled. No CI lane runs most of these files, so the tier policy picks them only as affected, and they rot unseen in between.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each intermittent failure is attributed from captured state as a test race or a product race, and fixed at its cause
- [ ] #2 Tests/Watchlists passes in repeated whole-directory runs under load, apart from tests another task owns
- [ ] #3 A CI lane runs Tests/Watchlists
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
