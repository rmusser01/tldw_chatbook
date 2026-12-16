---
id: TASK-47561
title: Make two Watchlists Inspector and Rules tests wait by time instead of a fixed pause
status: To Do
assignee: []
created_date: '2026-12-16 23:20'
labels:
  - watchlists
  - flaky-test
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Watchlists UI tests wait a fixed pause (`pilot.pause(0.3)`, or one bare `pilot.pause()`) and then query a widget that may not be built yet. Each failed once in a parallel run of all Watchlists UI files at six workers (TASK-46630, macOS, scratch-profile runner, 2026-12-16), and passed 4 of 4 when run alone on both dev `fd49272928` and the TASK-46630 branch:
- `Tests/UI/test_watchlists_item_actions.py::test_selected_item_reports_type_item_and_offers_item_actions` selects an item, waits `pilot.pause(0.3)`, then reads the Inspector's title: `NoMatches: '#inspector-entity-title'`. `InspectorPane.selected_entity` is `recompose=True`, so the rebuild can still be pending (see the TASK-46630 entry in `backlog/docs/lessons-textual.md`).
- `Tests/UI/test_watchlists_rule_drafts.py::test_validation_keeps_draft_and_save_retires_it[New]` opens the Rules create form, waits one bare `pilot.pause()` and queries it in `_open` (line 44): `NoMatches: '#rules-create-name' on RulesPane()`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each test waits for the widget it reads with a time-bounded wait (`Tests/Watchlists/waits.py`) instead of a fixed pause
- [ ] #2 Both pass in 10 parallel runs of all Watchlists UI files at six workers under load
<!-- AC:END -->
