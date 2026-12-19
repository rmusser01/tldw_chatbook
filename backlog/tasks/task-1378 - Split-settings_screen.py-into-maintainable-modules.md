---
id: TASK-1378
title: Split settings_screen.py into maintainable modules
status: To Do
assignee: []
created_date: '2026-08-06 00:09'
labels: []
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Re-critique structural finding: settings_screen.py is ~10.8k lines in one file — a maintainability risk where the three-pane contract and commit models (ADR-303) are enforced only by convention. Split the screen into cohesive modules (e.g. category renderers, commit-model/draft machinery, providers & models section, advanced config) without behavior change. This is a refactor: preserve all existing tests green and keep the public screen contract intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 settings_screen.py reduced to a coordinator with category/section logic in sibling modules,No behavior change: full settings test suites pass unmodified,ADR-303 commit-model labeling preserved (copy constants stay importable by widgets),Ruff/lint clean on new module layout
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Progress, PR #3569 (2026-12-19, rebased onto dev 6a6c0e2c0a):
- Speech & TTS now does all of the following through its registered `SpeechTTSCategoryPanel` in `UI/Settings_Modules/category_panels.py`: renders, reports dirty and help state, captures pending edits at action boundaries, navigates from search, and decides category leaves.
- `settings_screen.py` lost `_render_speech_tts_detail` and its Speech arms. Its exact-size pin moved from 35,046 to 34,850.
- The PR's commits call this TASK-1378.3, and call the Settings diagnostics fixture repair TASK-1378.4. Neither task file exists.
- The rest of the split stays open.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
