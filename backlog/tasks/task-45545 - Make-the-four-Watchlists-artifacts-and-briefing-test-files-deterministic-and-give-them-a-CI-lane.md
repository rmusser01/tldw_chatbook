---
id: TASK-45545
title: Make the four Watchlists artifacts and briefing test files deterministic and
  give them a CI lane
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
Once they stopped raising RecoveryRequired (TASK-45544), the four Tests/Watchlists files (artifacts pane, artifacts selection in place, artifacts script selection in place, briefing presets UI) still failed 3 to 8 tests per run at -n 4. The failing tests varied between runs, and several passed alone. Symptoms seen: NoMatches on #artifacts-script-detail, #artifacts-scripts-table and #artifacts-table mid-recompose; a briefing list with region.width == 0; script_audio None; WorkerCancelled. No CI lane runs these files, so the tier policy picks them only as affected, and they rot unseen in between.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each intermittent failure is attributed from captured state as a test race or a product race, and fixed at its cause
- [ ] #2 The four files pass in repeated runs under load
- [ ] #3 A CI lane runs the four files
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
