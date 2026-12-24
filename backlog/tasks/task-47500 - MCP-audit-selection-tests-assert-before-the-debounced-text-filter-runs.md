---
id: TASK-47500
title: MCP audit selection tests assert before the debounced text filter runs
status: Done
assignee:
  - '@claude'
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
- [x] #1 Each node waits for the debounced filter by observing the table it asserts on, with no fixed sleep, and the file passes whole with RUN_NO_CONFIG_PATH=1
- [x] #2 The debounce stays covered: a check that a burst of keystrokes re-filters once still passes or is added
- [x] #3 The file joins the UI PR census, whole if it runs within the 30 s per-entry budget, otherwise by node
<!-- AC:END -->

## Implementation Plan

1. Confirm the cause per node: only `#mcp-audit-filter-text` is debounced (0.2 s timer); the two Select filters re-filter at once, so `[decision]`/`[initiator]` pass their Select step and fail at the later text step.
2. Add one bounded poll helper to the test file that waits for the table's row count and the audit detail's display (the observable end of a filter pass), polling with a short `pilot.pause(delay)` because a bare `pilot.pause()` returns in milliseconds (lessons-testing-evidence, Watchlists polls).
3. Use it at every text-filter step in the file, including the duplicate-row node, which asserts before the filter runs and so passes vacuously; give that node a non-matching row so its filter pass is observable.
4. Add a burst test: six keystrokes typed with no await between re-filter once (count the debounced callback).
5. Evidence: red before (4 failed), green after, mutation controls, 10 sequential `-n 4` runs with RUN_NO_CONFIG_PATH=1, serial time; lane the file in the census (+1 floor), run Tests/CI, preflight, ruff.

## Implementation Notes

Test-only fix; no product change. Cause confirmed per node: only `#mcp-audit-filter-text` is debounced (`set_timer(0.2, ...)`); the decision/initiator Selects call `_apply_filter()` at once, so those two passed their Select step (line 256) and failed only at the later `missing` text step (line 262). Not a product bug.

- `Tests/UI/test_mcp_audit_selection.py`: `_wait_for_filtered_table(app, pilot, rows, detail=)` polls the table's `row_count` and `#mcp-inspector-audit`'s display (bounded, 200 polls of `pilot.pause(0.05)`; a bare `pilot.pause()` returns in ms). `show_audit_entry(None)` awaits `remove_children()` before hiding the panel, so the hidden panel also covers the drill buttons. It replaces the single pause at every text-filter step; every original assertion is kept. The duplicate-row node passed without its filter ever running (both rows match `search`, nothing observable changes): with the key restore in `_apply_filter` removed, the old node still passed. It now has a leading non-matching row (3 -> 2 rows, the duplicate moves from index 2 to 1).
- AC2: no burst check existed. `test_text_filter_keystroke_burst_refilters_once` types `search` with `insert_text_at_cursor` (what a printable key calls) and no await between keys, so load cannot split the burst, then counts the debounced pass (`_run_debounced_filter`): exactly one, with the final text.
- AC3: whole file runs 71.6 s serial (RUN_NO_CONFIG_PATH=1, load ~14; each node 4-5 s, a private-profile child), over the 30 s budget, so all 16 nodes join `scripts/ui_pr_gate_census.txt` by node; floor 3229 + 16 = 3245.

Evidence (all RUN_NO_CONFIG_PATH=1 through run.sh):
- Before: 4 failed, 11 passed (lines 28, 256, 262, 262; `assert 2 == 1` / `assert 1 == 0`).
- After: 16 passed; 10 sequential whole-file runs at -n 4: 10/10 green (16 passed each, 22.1-24.3 s, load 12-17, no EPERM).
- Mutation controls (product file restored after each, `git status` clean): M1 key restore removed -> duplicate node fails (RowKey mismatch); M2 debounce removed -> burst pin fails `[] == ['search']`; M3 previous timer not stopped -> burst pin fails `['search', ..., 'search'] == ['search']`; M4 debounced pass a no-op -> all five text-filter nodes fail "audit filter never reached ..." (waits fail, never pass vacuously).
- Tests/CI 2459 passed, 2 skipped; census checker OK 3245/3245; ruff F clean; ruff gate OK; preflight OK; light-job selection (19 targets) 70 passed.

