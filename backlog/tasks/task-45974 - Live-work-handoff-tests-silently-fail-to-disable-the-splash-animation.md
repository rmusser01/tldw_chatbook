---
id: TASK-45974
title: Live-work handoff tests silently fail to disable the splash animation
status: To Do
assignee: []
created_date: '2026-12-12 01:45'
labels:
  - testing
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: low
references:
  - Tests/UI/test_console_live_work_handoffs.py
---

## Description

Found by TASK-45970 (2026-12-11, dev 647f3e6484) with a probe that logged every `raw_source_selection_changed` raise, including caught ones. In `Tests/UI/test_console_live_work_handoffs.py`, all 80 private-profile parents raise it once, inside the autouse fixture `_disable_unrelated_splash_animation`. Its `save_setting_to_cli_config` call is refused by the config admission and the refusal is swallowed. No node fails, but the setting the fixture exists to save is never saved, so these tests do not run with the splash animation off as written.

## Acceptance Criteria
- [ ] The fixture's setting is saved, or applied another way, for every node that uses it, and a refused save fails loudly instead of being swallowed
- [ ] A probe or assertion shows no `raw_source_selection_changed` raise in the file
