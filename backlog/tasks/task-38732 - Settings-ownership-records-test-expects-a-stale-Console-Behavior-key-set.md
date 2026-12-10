---
id: TASK-38732
title: "Settings ownership-records test expects a stale Console Behavior key set"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-12-10 21:29'
labels:
- follow-up
- tests
- settings
priority: low
references:
- Tests/UI/test_settings_configuration_hub.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/UI/test_settings_configuration_hub.py::test_settings_ownership_records_cover_categories_and_runtime_boundaries` fails. The expected CONSOLE_BEHAVIOR tuple in the test predates the `console.os_notifications.*` keys that the screen gained in a746d1af7a.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test's expected key set matches the screen's ownership records, and the test passes on dev
- [x] #2 No other test in the file regresses
<!-- AC:END -->

## Implementation Plan

1. Run the named test on current dev (9fc2b5ae5b).
2. If green, find the commit that fixed it, then run the whole file to check AC#2.

## Implementation Notes

Already fixed on dev; no code change in this task.

- **Fix:** 02e4d66578 ("test: align hosted qualification with current ownership contracts", 2026-11-18) added `"console.os_notifications.*"` to the test's expected CONSOLE_BEHAVIOR tuple, matching the keys a746d1af7a gave the screen. It reached dev with #3533 (8be7babc14, 2026-11-19).
- **AC#1 evidence (9fc2b5ae5b):** `run.sh ... pytest "Tests/UI/test_settings_configuration_hub.py::test_settings_ownership_records_cover_categories_and_runtime_boundaries" -n 0` gave 1 passed.
- **AC#2 evidence:** the fix adds one entry to that one test's expected tuple and changes nothing any other test reads. The whole file under `run.sh ... -n 4` gave 455 passed and 3 failed. None of the three reads the tuple:
  - `test_settings_focus_surfaces_tooltip_in_focus_help_line` passed when re-run alone.
  - `test_settings_storage_check_reports_invalid_config_path` and `test_settings_config_path_validates_env_override` failed again when re-run alone. Both set `TLDW_CONFIG_PATH` to an unsafe value and expect a refusal. They are reported to the coordinator as a possible follow-up, not handled here.
