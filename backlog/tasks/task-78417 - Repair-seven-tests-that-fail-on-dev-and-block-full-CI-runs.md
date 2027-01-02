---
id: TASK-78417
title: Repair seven tests that fail on dev and block full CI runs
status: Done
assignee:
  - '@claude'
created_date: '2027-01-01 18:30'
labels:
  - tests
  - ci
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seven tests fail on plain `dev`. They run in lanes that the required check needs on a full CI run, so no pull request that gets a full run can merge. They failed in dev's own full runs of 2026-12-31 and 2027-01-01 (run 53122669509). Other lanes failed in those runs as well; they are outside this task, so a full run can still be red after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The seven tests pass, and the rest of their two files still passes
- [x] #2 Each repaired test fails again when its fault is put back
- [x] #3 The Agents settings panel reads no top-level setting that the loaded settings never hold
- [x] #4 The sub-agent test shows that a child on another local model gets an agent config with the saved settings and not its parent's override
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Name the commit behind each failure and decide whether the app or the test is wrong
2. Repair each one at its cause
3. Put each fault back and watch the test fail
4. Run the two files, the Agents panel tests, preflight and the Ruff gate
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Seven tests, three causes. One was an app fault, two were tests that had not followed a reviewed change.

- **Two table guard tests** (`test_every_table_the_app_reads_survives_load_settings`, `test_guard_reports_a_dropped_table`): `Widgets/settings_agents_panel.py` read a top-level `default_api_endpoint`, which `load_settings()` never returns and nothing in the app writes or documents. Removed; the values before it in the chain are unchanged. Only a hand-written top-level key, with no default provider, could ever show there, and only until the next start.
- **The template hash** (`test_default_config_template_bytes_are_unchanged`): TASK-64963 and PR #4457 changed the shipped template without moving the pin. Both changes were read before the hash was re-pinned.
- **Four sub-agent tests** (`test_resumed_child_retains_its_final_call_thinking_only[child-model-...]`): since PR #4457 the agent config of a child on another local model holds the saved reasoning settings. The test still expected none. It now expects the saved settings and proves that they are not the parent's override.

Checks: 12 and 26 tests pass in the two files. Putting each fault back makes exactly these seven fail; giving the child its parent's policy makes the four sub-agent tests fail too. The Agents settings page was opened in the running app. Of 57 Agents panel tests one failed once under heavy load (`test_invalid_child_time_cap_keeps_selected_definition_unchanged[-1]`, the Save button was not on screen yet) and then passed three times.

The test covers the child's agent config only; what its request sends is separate work.

Changed files: `tldw_chatbook/Widgets/settings_agents_panel.py`, `Tests/test_config_load_settings_table_guard.py`, `Tests/Chat/test_console_agent_call_thinking.py`.
<!-- SECTION:NOTES:END -->
