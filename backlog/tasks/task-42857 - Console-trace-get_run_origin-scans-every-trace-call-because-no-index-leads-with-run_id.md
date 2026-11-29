---
id: TASK-42857
title: >-
  Console trace: get_run_origin scans every trace call because no index leads
  with run_id
status: To Do
assignee: []
created_date: '2026-11-28 18:00'
labels:
  - console
  - trace
  - performance
  - db
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the review of PR #3717's parallel rebase (957fc4c769, TASK-33621.6, 2026-11-28). The problem is on dev; that version of the PR added calls to the same lookup, the merged one adds none. Paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** `ConsoleTraceRepository.get_run_origin` (`Chat/console_trace_repository.py`) reads a chain's first call with `SELECT ... FROM console_trace_calls WHERE run_id = ? AND call_sequence = 0 LIMIT 2`. Every index on `console_trace_calls` leads with another column, so SQLite scans the whole table:
- `uq_console_trace_calls_idempotency(idempotency_key)`
- `uq_console_trace_calls_owner_sequence(owner_id, segment_id, turn_id, run_id, call_sequence)`
- `idx_console_trace_calls_owner_order(owner_id, turn_id, run_id, call_sequence)`
- `idx_console_trace_calls_segment_order(segment_id, turn_id, run_id, call_sequence)`
- `idx_console_trace_calls_surface_policy(surface_node_id, policy_id)`

The table holds every captured provider call of every conversation, and it only grows. `run_chains` (`Chat/console_trace_continuation.py`) calls `get_run_origin` once per chain it walks, inside the reservation transaction. It runs during every captured send's validation:
- twice in `validate_completed_tool_turn`;
- in the trace runtime's witness build (`Chat/console_trace_runtime.py`, two sites);
- in `Chat/console_trace_action_calls.py`, `extend_over_rewrites` and `validate_fallback_rewrite` (`Chat/console_trace_fallback_rewrite.py`).

**Evidence.** On a fresh database built by dev 267318a175's `CharactersRAGDB`, with `sqlite_stat1` absent (no database module runs `ANALYZE`), the lookup's plan is `SCAN console_trace_calls`. The probe was temporary and was deleted. The absolute cost on a large database was not measured.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a database without `sqlite_stat1`, the plan of `get_run_origin`'s lookup uses an index. A test asserts the plan, not that the index exists, and has a negative control
- [ ] #2 A measured run on a database with a realistic number of trace calls shows the cost of a captured send's validation before and after the change
- [ ] #3 Any new index ships with its migration and schema-version bump, its `EXPECTED_CHACHANOTES_INDEXES` entry and its `scripts/index_plan_pin_census.tsv` row, and the existing trace suites pass
<!-- AC:END -->
