---
id: TASK-47951
title: Model_Artifacts service and llm_screen grew past their size ratchet on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-20 05:30'
updated_date: '2026-12-20 05:30'
labels:
  - ci
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - Tests/Architecture/test_module_size_ratchet.py
  - tldw_chatbook/Model_Artifacts/service.py
  - tldw_chatbook/UI/Screens/llm_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 25b29cdea8, `Tests/Architecture/test_module_size_ratchet.py::test_module_does_not_grow_past_its_budget` fails for two files:
- `tldw_chatbook/Model_Artifacts/service.py` has 5,292 lines; its row allows 4,898.
- `tldw_chatbook/UI/Screens/llm_screen.py` has 5,146 lines; its row allows 5,143.

PR #4151 (llama.cpp Lab profiles, merge 25b29cdea8) grew both. `service.py` gained leased llama.cpp artifacts, local-server pins (delete and replace are refused while a server holds the model), projector import and managed-path refusals (+394 net). `llm_screen.py` imports the Lab window lazily and takes its message classes from `lab_messages` (+3). #4151 ran on the light tier, which runs this file only for a PR that edits it, so its own CI never ran the ratchet.

The PR Fast Lane runs the ratchet on every full-tier PR, so every such PR fails on this red until the rows move.

This has been on dev since #4151. This change fixes it. The gap that let it through (the light tier runs the ratchet only for a PR that edits the ratchet file) is the one TASK-47840 recorded, and this change does not fix it either.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The size ratchet passes on dev for `Model_Artifacts/service.py` and `llm_screen.py`, with each row raised to the file's measured length and a dated comment naming the merge that grew it.
- [x] #2 Every other Tests/Architecture or Tests/CI red on dev is fixed here or recorded with the PR that fixes it.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the red on dev alone, and look for an open fix. #4301 (the follow-up to #4151) changes neither file nor the ratchet.
2. Sweep Tests/Architecture and Tests/CI on dev for other reds.
3. Raise both rows to the measured lengths, per the owner rule (expand the limit; never move code to fit), as TASK-47840 did for `schedules_workbench.py`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Rows: `Model_Artifacts/service.py` 4,898 -> 5,292 and `llm_screen.py` 5,143 -> 5,146, the lengths measured on dev 25b29cdea8 (row = lines, no slack).
- The sweep: Tests/CI passes on dev 25b29cdea8 plus #4261 and plus #4283 (2,510 passed, 3 skipped, each; neither PR touches Tests/CI). Tests/Architecture on dev 25b29cdea8 itself has 10 failures (1,630 passed, 5 skipped). Two are these rows. The other eight also came with #4151, and open PR #4301 fixes them: `test_app_string_lookup_census.py` (3), `test_layer_direction.py::test_no_new_upward_import`, `test_task2062_3_legacy_downloader_retirement.py::test_configured_legacy_download_root_still_reaches_installed_view` and `test_timer_path_static_update_inventory.py` (3). They are recorded here as that PR's, not fixed.
- The pre-import budget (`Tests/Performance/test_screen_preimport_payload_budget.py`), which #4151 also edited, has room on dev: the pass measures 422,894 LOC and 547 modules against its 428,555 and 559 pins.
- No code changes.
<!-- SECTION:NOTES:END -->
