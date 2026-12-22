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
Progress, PR #3569 (2026-12-19, rebased onto dev 829acecff0):
- Speech & TTS now does all of the following through its registered `SpeechTTSCategoryPanel` in `UI/Settings_Modules/category_panels.py`: renders, reports dirty and help state, captures pending edits at action boundaries, opens from a category search, and decides category leaves.
- A category search goes through the panel's `search(screen, query)` hook, not `navigate()`. Speech stages the named provider, selects the category and applies the target without clearing Providers' navigation context, as dev's search path did. Only the external `navigate()` path clears it (review r1 M1, pinned by `test_speech_provider_search_keeps_provider_navigation_context`).
- Each owner arm of `SpeechTTSCategoryPanel.publish` has its own test (`test_speech_publish_rejects_each_obsolete_owner[replaced|closed]`, review r1 M4).
- `settings_screen.py` lost `_render_speech_tts_detail` and its Speech arms. On dev 347ab20d08 that moved its exact-size pin from 35,046 to 34,847.
- Round 6 (rebased onto dev b62ea6090f, 2026-12-21): the pin is 34,938, dev's 35,137 less the move.
- Round 7 (review r5): `DraftModified` no longer re-publishes a snapshot its announce already published (+1 line here, +3 in `speech_tts_settings_panel.py`). The pins are now `settings_screen.py` 34,939 and `speech_tts_settings_panel.py` 6,083.
- The PR's commits call this TASK-1378.3; no task file exists. An earlier commit narrowed `test_settings_overview_renders_server_sync_workspace_contracts_in_diagnostics` (calling it TASK-1378.4). Review r1 found that it was not needed, and it was reverted (M5): the test passes without it, and the PR no longer changes that file.
- The rest of the split stays open.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
