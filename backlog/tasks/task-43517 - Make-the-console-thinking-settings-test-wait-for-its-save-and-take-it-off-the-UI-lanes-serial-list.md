---
id: TASK-43517
title: Make the console thinking settings test wait for its save and take it off the UI lane's serial list
status: To Do
assignee: []
created_date: '2026-11-30 04:10'
labels:
  - ci
  - tests
  - follow-up
dependencies:
  - TASK-43400
references:
  - Tests/UI/test_settings_console_thinking.py
  - scripts/ui_lane_serial_only.txt
  - scripts/ui_lane_durations.json
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner decision of 2026-11-30: `Tests/UI/test_settings_console_thinking.py` stays on the hybrid UI lane's serial-only list until its test is fixed, and the fix is its own change.

In a local trial of hybrid runner 5's four streams (TASK-43400, trial C), `test_reasoning_history_defaults_auto_and_remembers_current_model_override[local_ollama]` failed in stream 2 with `KeyError: 'reasoning_history_overrides'` at line 88. The file passed alone, serially.

The test asserts `app.app_config["console"]["reasoning_history_overrides"]` after a single `await pilot.pause()`. Under CPU contention the save has not reached `app_config` by then. The test relies on timing rather than waiting for the state it checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the save by polling `app.app_config` (with a bounded wait and a clear failure message) before asserting, instead of relying on one `pilot.pause()`; the other parametrized cases get the same wait
- [ ] #2 The file passes repeatedly beside three other streams (a local 4-stream run of its hybrid stream, or a hybrid nightly) and alone
- [ ] #3 Its line is removed from `scripts/ui_lane_serial_only.txt`, and `scripts/ui_lane_durations.py --layout-only` places only its row back in a stream (no other entry moves)
- [ ] #4 The PR runs the UI lane (a serial-list change triggers it) and stays green
<!-- AC:END -->
