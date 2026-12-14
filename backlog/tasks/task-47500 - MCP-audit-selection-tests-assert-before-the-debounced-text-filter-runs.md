---
id: TASK-47500
title: MCP audit selection tests assert before the debounced text filter runs
status: To Do
assignee: []
created_date: '2026-12-14 21:30'
labels:
  - tests
  - mcp
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-47110's review round 3. `Tests/UI/test_mcp_audit_selection.py` has 4 red nodes out of 15. They are the same with `RUN_NO_CONFIG_PATH=1` on arch/bl-five-views-removal at feffd22b29 and with c44b958915's product code. All are private-profile children:
- `test_filtering_out_selected_execution_clears_detail`: `assert 2 == 1` at line 28, the table's `row_count` after typing `fetch` into `#mcp-audit-filter-text`.
- `test_filters_retain_matching_detail_and_clear_zero_matches[text]`: `assert 2 == 1` at line 256, after the text filter ` SEARCH `.
- `test_filters_retain_matching_detail_and_clear_zero_matches[decision]` and `[initiator]`: `assert 1 == 0` at line 262, after the text filter `missing`.

Suspected cause: TASK-34394 (859c76f104, "burn down remaining review clusters") debounced the free-text filter. `MCPAuditMode.on_input_changed` now re-filters through `set_timer(0.2, self._run_debounced_filter)`. These tests set the Input's value and assert the row count after a single `pilot.pause()`, before the debounced filter has run. The Select filters (decision, initiator) apply at once, which is why those two cases first fail only at the later text step. The file is in no PR lane (not in `scripts/ui_pr_gate_census.txt` or `.github/workflows/`), and no task or open PR mentions it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each node waits for the debounced filter by observing the table it asserts on, with no fixed sleep, and the file passes whole with RUN_NO_CONFIG_PATH=1
- [ ] #2 The debounce stays covered: a check that a burst of keystrokes re-filters once still passes or is added
- [ ] #3 The file joins the UI PR census, whole if it runs within the 30 s per-entry budget, otherwise by node
<!-- AC:END -->
