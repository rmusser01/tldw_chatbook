---
id: TASK-42857
title: >-
  Console trace: get_run_origin scans every trace call because no index leads
  with run_id
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 18:00'
updated_date: '2026-11-30 22:42'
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
- [x] #1 On a database without `sqlite_stat1`, the plan of `get_run_origin`'s lookup uses an index. A test asserts the plan, not that the index exists, and has a negative control
- [x] #2 A measured run on a database with a realistic number of trace calls shows the cost of a captured send's validation before and after the change
- [x] #3 Any new index ships with its migration and schema-version bump, its `EXPECTED_CHACHANOTES_INDEXES` entry and its `scripts/index_plan_pin_census.tsv` row, and the existing trace suites pass
<!-- AC:END -->

## Implementation Plan

1. Plan test first, with `sqlite_stat1` absent: `get_run_origin`'s lookup uses an index (assert the plan, with a negative control that drops the index). Red on dev.
2. Schema v90 (dev is at v89; open PRs #3829 and #3345 also take v90, the later merge renumbers): `CREATE INDEX idx_console_trace_calls_run_sequence ON console_trace_calls(run_id, call_sequence)`, its migration step, the full-schema path, `EXPECTED_CHACHANOTES_INDEXES`, the index plan census row, and the backup/restore schema pins.
3. Measure a captured send's validation (`run_chains` over a realistic trace) before and after.
4. Run the trace suites and the DB/recovery census tests.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-11-30 UTC, branch fu/r30-console (dev a1e85a8fc9).

**Schema version: v90.** Dev is at v89. Two open PRs also take v90: #3829 (TASK-42130, `chachanotes_v89_to_v90_replacement_lineage_by_sequence.sql`, ready) and #3345 (draft, `chachanotes_v89_to_v90_mobile_consolidation.sql`). Checked on 2026-11-30 21:50 UTC through the GitHub file lists of all 62 open PRs; no other open PR adds a ChaChaNotes migration. Whichever merges later renumbers its step (and its recovery lineage) to v91.

**Change.**
- `chachanotes_v89_to_v90_trace_call_run_index.sql`: `CREATE INDEX idx_console_trace_calls_run_sequence ON console_trace_calls(run_id, call_sequence)`, run by `_migrate_from_v89_to_v90` through the shared `run_sql_version_step` (ChaChaNotes_DB.py +7, ratchet row raised).
- The index also serves `read_next_call_sequence` (`SELECT MAX(call_sequence) ... WHERE run_id = ?`), which ran once per reservation as a whole walk of `idx_console_trace_calls_segment_order`.
- `EXPECTED_CHACHANOTES_INDEXES` and `scripts/index_plan_pin_census.tsv` (`plan-pinned`) rows. No table or trigger changed (no `VALID_TABLES`, column or trigger census edit).
- Recovery carries v90 as it carries v88's index step: `CHACHANOTES_V90_SCHEMAS` (each v89 lineage member plus the declaration), the policy lineage and `(89, 90)` step, the Subscriptions stamps, and the restore sandbox, which admits exactly that `CREATE INDEX` on `console_trace_calls` during v89->v90 (the v88 step's name -> table gate, reused).
- `Docs/Architecture/database-layer.md` section.

**Tests.**
- `Tests/DB/test_chachanotes_v56_console_trace_query_plans.py::test_chain_lookups_by_run_id_use_their_index_without_statistics` (dreams-tracking lane): the statement each method executes (recorded through a cursor wrapper), planned without `sqlite_stat1` on a fresh file and on one upgraded from v89, must be `SEARCH console_trace_calls USING INDEX idx_console_trace_calls_run_sequence (run_id=? AND call_sequence=?)` (`(run_id=?)` for the MAX). Negative control: with the index dropped, neither statement is keyed on `run_id`. Red on dev: `SCAN console_trace_calls` for `get_run_origin`, and a keyless walk of `idx_console_trace_calls_segment_order` for `read_next_call_sequence`.
- `Tests/Backup_Recovery/test_locator_indexes_sandbox.py`: the v89->v90 gate admits the index on its table and refuses another table, another name, the temp database, a v88 index and a drop.
- Version pins moved to v90 in `test_core_owners.py`, `test_chachanotes_native76_compatibility.py` and `test_chachanotes_v77_agent_chat_starts_migration.py`; `test_prompt_mixin_restore.py` migrates a real v89 candidate through the sandbox.

**Measured cost** (AC#2; temporary probe, deleted: the real controller, gateway, store and trace factory of `test_console_trace_action_calls._console`, hosted handler faked, Capture On, four sends into a file pre-filled with N synthetic `complete` calls of other chains; with the index, and with it dropped as on dev; serial, load 14-17). A send made 1.5 `get_run_origin` and 1 `read_next_call_sequence` calls on average (6 and 4 over the four sends).

| Calls in the table | Index | `get_run_origin`, 6 calls | `read_next_call_sequence`, 4 calls | Trace factory per send, sends 2-4 |
|---|---|---|---|---|
| 0 | with / without | 0.3 / 0.2 ms | 0.5 / 0.2 ms | 59-63 / 62-79 ms |
| 100,000 | with | 0.22 ms | 0.18 ms | 78-113 ms (noise) |
| 100,000 | without (dev) | 90.1 ms | 32.3 ms | 101-102 ms |
| 400,000 | with | 0.27 ms | 0.18 ms | 63-69 ms |
| 400,000 | without (dev) | 367.4 ms | 122.7 ms | 212-218 ms |

So on dev each lookup costs about 15 ms (`get_run_origin`) and 8 ms (`read_next_call_sequence`) per 100,000 stored calls, inside the reservation transaction (the write lock), and it grows with the table; with the index both stay under 0.1 ms each.

**Runs** (`-n 2`, load 14-19): recovery, census and plan files (`test_core_owners`, `test_prompt_mixin_restore`, `test_chachanotes_native76_compatibility`, `test_locator_indexes_sandbox`, the v77 migration, the v56 plans, the index census and `test_check_index_plan_pins.py`) 289 passed. The 56 `Tests/Chat/test_console_trace_*.py` files with `Tests/ChaChaNotesDB`: 2388 passed, 12 failed; the same 12 fail on a detached dev a1e85a8fc9 worktree with the same command.
<!-- SECTION:NOTES:END -->
