---
id: TASK-38576
title: 'Scheduling schema v8: automation run-state table and ladder columns'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-10-18 17:40'
labels:
  - scheduling
  - parity
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Storage foundation for automation run intelligence (ADR-368; hermes-parity gaps
F2-F5 in `qa/hermes-parity-2026-10-18/report.md`). Adds the `automation_run_state`
KV table (watermarks, monitor digests, scratch notepad — local execution state that
never syncs) and the retry-ladder columns (`attempt_count`, `next_retry_at`,
`retry_exhausted`) on `automation_runs`, registered at all three write/validation
sites (migration DDL, `_AUTOMATION_RUN_COLUMNS`, `Scheduling/recovery.py`'s captured
layout), plus the `RunStateService` and the order-stable retrieval digest function
that the continuity/monitor/ladder tasks consume.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fresh and v7-upgraded DBs reach schema version 8 with the `automation_run_state` table and the three ladder columns; the fresh-DB version floor pin moves to 8
- [x] #2 Writes to the new run columns pass `_validate_kwargs`, and `Scheduling/recovery.py` validates a captured v8 layout (backup/recovery does not drift)
- [x] #3 RunStateService enforces reserved keys and the 8 KiB value bound, round-trips JSON values, and fails soft (a state write failure logs and never fails a run)
- [x] #4 `digest_retrieval_results` is stable under retrieval-result reordering (sorted by source/chunk id, not row order) and includes per-item modification timestamps when the result rows expose them
- [x] #5 Migration is idempotent and structurally self-detecting per the chain's conventions, with direct v7→v8 and rollback round-trip tests
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: new stored state and a data-ownership ruling (run state is local, never syncs).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 1). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

Approach: TDD per the plan brief — failing migration tests first (RED:
16 failed including the moved floor pin), then the migration +
registration sites (GREEN: 25 passed); failing service/digest tests
(module missing), then `automation_run_state.py` + DB CRUD (9 passed).

- `Scheduling/db/migrations/v7_to_v8.py` (new): `CREATE TABLE IF NOT
  EXISTS automation_run_state` + per-column `PRAGMA table_info` probes
  before each ladder ALTER; version stamp only when `< 8`. Rollback uses
  `ALTER TABLE ... DROP COLUMN` — the `v3_to_v4.rollback` house style —
  instead of the plan's table-rebuild sketch: the rebuild would copy
  every row and silently lose the two v4 `idx_automation_runs_*` indexes
  (a captured-DDL rebuild never re-creates them), drifting the result
  from the pinned v7 recovery layout. Rollback runs DDL + stamp inside
  `transaction()` + `BEGIN IMMEDIATE` (the v4_to_v5 atomicity fix,
  now also covered for v7_to_v8 by the parametrized stamp-failure test).
- `scheduled_tasks_db.py`: `_CURRENT_SCHEMA_VERSION = 8`;
  `_AUTOMATION_RUN_COLUMNS` + `attempt_count`/`next_retry_at`/
  `retry_exhausted` (so ladder UPDATEs pass `_validate_kwargs`); four
  run-state CRUD methods (`get`/`set`/`delete`/`list`) — JSON in/out,
  auto-stamped `updated_at`, `ON CONFLICT ... DO UPDATE` upsert on the
  `(definition_id, key)` PK, corrupt values read fail-soft; and
  `list_due_automation_retries(now)` (`next_retry_at <= now`,
  `status='queued'`, `retry_exhausted=0`, `ORDER BY next_retry_at`) for
  Task 4's tick scan. All SQL parameterized. Nothing touches
  `_serialize_definition_fields` or `_TRANSFER_STATE_TABLES` (ADR-368:
  run state never syncs).
- `Scheduling/recovery.py`: captured `(8, ddls)` layout appended —
  generated verbatim from a real migrated v8 DB's `sqlite_master`
  (catalog order: indexes then tables, name-sorted), so backup
  validation cannot drift; `versions=(7, 8)` keeps v7 restores valid.
- `Scheduling/automation_run_state.py` (new): `RunStateService` (sync;
  async callers use `asyncio.to_thread`) with `get`/`set`/
  `set_reserved`/`watermark_success`/`scratch`; `RESERVED_KEYS`
  frozenset; `digest_retrieval_results` sorting
  `(source_id, chunk_id, modified_at-or-"", sha256(snippet))` tuples
  and hashing their `repr` — order-stable, timestamp-aware. Fail-soft
  policy: unexpected write failures (incl. unserializable values) log
  and return; the 8 KiB bound raises `ValueError` (deliberate guard).
- `Scheduling/models.py`: `AutomationRun` gains `attempt_count`/
  `next_retry_at`/`retry_exhausted` — required, not gold-plating:
  run-row dicts come back via `SELECT *`, so hydrating any row through
  the `extra="forbid"` model raised `extra_forbidden` the moment the
  columns landed (caught by the full `Tests/Scheduling/` sweep).
- Current-version pins bumped 7→8 in the sibling Scheduling test
  modules that carry their own (`test_missed_fire`,
  `test_handler_timeout`, `test_task_run_ledger`,
  `test_scheduled_tasks_db`) — same sweep-verified house rule as
  `test_migrations.py`'s pins.
- Workbench rider: read-only "Run state" `DetailGroup` in
  `definition_detail.py` (Last success / Monitor / Monitor digest /
  Retry ladder) painted from a new optional pre-fetched `run_state`
  param (the pane stays paint-what-I'm-given; `schedules_workbench.
  py` reads the reserved keys in its existing off-thread
  `_fetch_definition_detail_counts` hop). Plain label rows reusing
  `DetailValueRow`/`DetailGroup`; no new keybindings, editors, or CSS
  tokens. Server-executed definitions say "None — runs execute on the
  server" (run state is local-only).
- Tests: `Tests/Scheduling/test_migrations.py` — floor pin `>= 8`,
  existing current-version pins bumped 7→8 (the three v6→v7 dedupe
  tests keep `== 7`: they end at v7 by construction, the
  `round_trips_to_v4`-style module-semantics pin), `_DirectMigrationDB`
  v7→v8 direct test, rollback round-trip (columns/table/indexes/data),
  recovery-layout test that `adapter.validate(real_v8_db) == ()`, and a
  new `v7_to_v8` row in the rollback-stamp-atomicity parametrization.
  `Tests/Scheduling/test_automation_run_state.py` (new): the brief's
  three tests verbatim (plus the real `ScheduledTasksDB` fixture idiom)
  + reserved-key-set pin, `set_reserved` rejection, watermark/scratch,
  DB CRUD round-trip/upsert/isolation, 8 KiB margin, and
  `list_due_automation_retries` filter/order coverage. Rider tests in
  `Tests/UI/test_schedules_automations_tab.py`.

Modified/added files: `tldw_chatbook/Scheduling/db/migrations/v7_to_v8.py`
(new), `tldw_chatbook/Scheduling/db/scheduled_tasks_db.py`,
`tldw_chatbook/Scheduling/recovery.py`,
`tldw_chatbook/Scheduling/automation_run_state.py` (new),
`tldw_chatbook/Scheduling/models.py`,
`tldw_chatbook/UI/Screens/scheduling/definition_detail.py`,
`tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py`,
`Tests/Scheduling/test_migrations.py`,
`Tests/Scheduling/test_automation_run_state.py` (new),
`Tests/Scheduling/test_missed_fire.py`, `Tests/Scheduling/
test_handler_timeout.py`, `Tests/Scheduling/test_task_run_ledger.py`,
`Tests/Scheduling/test_scheduled_tasks_db.py` (pin bumps),
`Tests/UI/test_schedules_automations_tab.py` (rider tests).

Verification: `Tests/Scheduling/test_migrations.py` 25 passed;
`Tests/Scheduling/test_automation_run_state.py` 9 passed;
`Tests/Scheduling/test_models.py` +
`Tests/tldw_api/test_scheduled_tasks_automation_client.py` 46 passed.
Full `Tests/Scheduling/` sweep on this worktree: every failure is
byte-identical to the same run on the untouched main checkout (81
pre-existing local-env failures — scheduler-loop harness tests failing
`assert_awaited_once`, present on main without these changes; a
concurrent release-qualification pytest session shares this machine).
The rider's two UI tests follow the module's existing idiom but could
not execute under the local Tests/UI conftest, whose
config-participant admission (`raw_source_selection_changed`) errors
EVERY test in that module on both checkouts right now; the rider was
verified by driving the real widget standalone (painted values,
affordances, placeholders, server-scoped copy all asserted — see the
task-1 report).
