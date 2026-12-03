---
id: TASK-38579
title: 'Automation dispatch retry ladder and incident seam'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-11-02 10:55'
labels:
  - scheduling
  - parity
dependencies:
  - TASK-38576
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap F5: a transient provider failure burns the whole
occurrence today (TASK-18937 deliberately covers missed-while-closed, not failed
dispatches). Eligible `execution_error` failures re-run at +5/+15/+30 minutes
(`[scheduling] automation_retry_offsets_minutes`); `timed_out` and non-executing
failure classes never ladder. Retries UPDATE the existing run row and spawn
through the executor seam — never through `_dispatch` (the run-slot UNIQUE makes
re-insert a silent no-op) — re-check ownership/armability at fire time, and never
rewrite `next_run_at`. This task also BUILDS the automation incident seam
(`record_task_failure` is never called by the automation handler today): the
incident opens only at ladder exhaustion, failure notifications are suppressed
while a retry is pending, and a successful retry closes any prior incident.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An eligible `execution_error` failure sets `attempt_count`+1 and `next_retry_at` (now + offset), keeps the run non-terminal, suppresses the failure notification, and opens no incident
- [x] #2 The loop's due-retry check (a new per-tick scan inside the maintenance/execution admission wrappers, honoring the emergency stop) dispatches due retries via UPDATE+spawn with no second run row; a claim collision neither consumes an attempt nor writes the overlap-`skipped` row
- [x] #3 Ownership transfer or disarm between failure and retry makes the retry stand down; run-now is always a fresh occurrence; `next_run_at` is never rewritten by the ladder
- [x] #4 Ladder exhaustion terminalizes the run as `failed`, opens the incident via `record_task_failure` with `task_id="automation:<definition_id>"`, and fires the (single) failure notification; a successful retry calls `record_task_success`
- [x] #5 `timed_out`, `advance_error`, and `bookkeeping_error` never ladder; an interrupted retry terminalizes `failed/interrupted` at startup and does not re-arm; the offsets key sanitizes to positive-float minutes (empty list disables)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: implements ADR-368 decision 4 (retry ladder + incident seam) with new loop behavior.

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 4). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

Approach (TDD: `Tests/Scheduling/test_automation_retry_ladder.py` written first,
RED confirmed, then implemented to GREEN):

- **Config** (`config.py`, `Scheduling/constants.py`): new
  `[scheduling] automation_retry_offsets_minutes = [5, 15, 30]` template key —
  the section's first list-valued key — with its own junk rule
  (`_sanitize_automation_retry_offsets`: non-list → default, positive finite
  floats kept, bools/NaN/inf/junk dropped with a warning, emptied list
  DISABLES the ladder). The default `(5.0, 15.0, 30.0)` lives once in
  `Scheduling/constants.py::DEFAULT_RETRY_OFFSETS_MINUTES` (config and handler
  both reference it). `inf` is rejected beyond the brief's sketch because
  `now + timedelta(minutes=inf)` raises `OverflowError`.
- **Handler ladder** (`automation_handler.py`): `_ELIGIBLE_RETRY_CODES =
  {"execution_error"}` only — `retrieval_failed` never reaches it (Task 3
  containment lands those as completed/degraded in-band), and
  `execution_timeout`/`advance_error`/`bookkeeping_error` are excluded by the
  same classifier. `_run`'s executor-exception branch now delegates to
  `_apply_execution_failure`, shared with `run_retry`: rearm while
  `attempt <= len(offsets)` (UPDATE the same row to `queued` +
  `attempt_count` + `next_retry_at`, NO notification, NO incident); otherwise
  terminal `failed` + `retry_exhausted=1` + cleared `next_retry_at`, incident
  via `record_task_failure(task_id="automation:<id>", "automation_definition",
  normalize_error_signature(...), now)` mirroring the briefing handler's exact
  call shape (return tuple captured; the exhaustion notification is gated on
  `should_notify` so grouped recurrences do not re-alert), then one `_notify`.
- **`run_retry(run_row)`**: claim-collision check first (consumes NOTHING, no
  overlap-`skipped` row), then the fire-time armability re-check
  (`_armable_local` mirrors `list_armable_automation_definitions` filters +
  `is_server_scoped_owner`; a stood-down retry terminalizes with
  `retry_abandoned`), then `with self._claim(...)` around the SAME executor
  seam (`_execute`, extracted from `_run` — timeout-wrapped executor call) —
  never `_dispatch`, never `create_automation_run`. Success/skip reuse the
  extracted `_record_completion`/`_record_skip` (a retry's finding lands
  exactly like a fresh one's — the sketch omitted the result insert, which
  would have burned the occurrence the ladder saves) and call
  `record_task_success` (skip counts as success per spec B3; a `degraded`
  completion deliberately does NOT close, briefing ruling). Full containment:
  nothing in `run_retry` may escape the bare spawned task.
- **Loop scan** (`loop.py`): `_dispatch_due_retries(now)` runs inside
  `_dispatch_due` after the due-dispatch loop and after the emergency-stop
  early return — i.e. inside tick's admission/maintenance wrappers, held by a
  stop. Reads via `_offload`; spawns each retry as its own task held in
  `_retry_tasks` (strong refs, handler `_pending` discipline). Guarded by
  `hasattr`/`getattr` so non-automation loops are untouched, and the
  `db`/`handlers` lookups go through `getattr(self, ..., None)` —
  `test_scheduler_heartbeat` hand-wires loop instances via `__new__` with
  neither attribute, and an empty due queue never touched them before this
  scan (caught in audit: the naive `self.db` probe broke
  `test_a_held_dispatch_is_recorded_in_the_next_heartbeat`).
- **Wiring** (`app_feature_glue.py`): the handler singleton gets
  `retry_offsets=_sanitize_automation_retry_offsets(get_cli_setting(...))`.

Deviations from the brief's sketch (each verified against the governing spec):

1. The sketch's exhaustion test ("attempt 1 of 1 → exhausts immediately") is
   inconsistent with the spec's ladder (+5/+15/+30 = 3 retries; rearm while
   `attempt <= len(offsets)`, which the sketch's own code expresses). The test
   drives exhaustion with two failing executions under `offsets=(5.0,)`; all
   its assertions are kept.
2. Tests inject fake executors (the existing suite's fixture convention) and
   call `handler.handle(...)`/`run_retry(...)` rather than monkeypatching the
   module symbol — the executor registry binds at construction, so the sketch's
   monkeypatch could never take effect.
3. `record_task_success` is also called on a skipping retry (spec B3: a skip
   IS a successful occurrence), and the exhaustion notification is gated on the
   incident seam's `should_notify` (briefing call-shape parity).

Two pre-existing handler tests that pin the TERMINAL failure mapping
(`test_executor_exception_records_failed_and_notifies`,
`test_notification_policy_on_failure_false_suppresses_the_notification`) now
pass `retry_offsets=()` explicitly — with the spec-default ladder ON they would
rearm instead of terminalizing; the ladder suite owns that path.

Modified files: `tldw_chatbook/config.py`,
`tldw_chatbook/Scheduling/constants.py`,
`tldw_chatbook/Scheduling/scheduler/handlers/automation_handler.py`,
`tldw_chatbook/Scheduling/scheduler/loop.py`, `tldw_chatbook/app_feature_glue.py`,
`Tests/Scheduling/test_automation_handler.py`; added
`Tests/Scheduling/test_automation_retry_ladder.py` (10 tests, all green).

ADR check: ADR-368 already governs this task (linked above); no new ADR needed.
No lessons-learned entry: the environmental failure modes hit here (emergency-
stop default-path read, config-participant admission) are already ledger-
documented.

Audit note (second implementer, post-inheritance): the uncommitted work was
audited line-by-line against the brief and rulings, then RED-re-verified by
reverting `automation_handler.py`/`loop.py`/`app_feature_glue.py` to HEAD
(9 of 10 tests fail there; only `test_offsets_sanitizer` passes, since
`config.py` was left in place for importability) and restored to GREEN. Every
adjacent-file failure seen locally (`test_handler_timeout` x8,
`test_owner_filter` x1, `test_dispatch_preflight`/`test_scheduler_
observability`/`test_scheduler_lateness_cause` x10, `test_task_run_ledger` x2,
`test_scheduled_tasks_db` x1 config-participant, e2e x2 emergency-stop
default-path, `test_missed_fire` x7, `test_scheduler_heartbeat` x6,
`test_scheduled_watchlist_runs` x14) was re-run at HEAD and is identical —
all pre-existing environmental, none caused by this change.
