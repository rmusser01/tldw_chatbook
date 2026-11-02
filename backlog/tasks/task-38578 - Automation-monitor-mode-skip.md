---
id: TASK-38578
title: 'Automation monitor-mode silent skip'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-11-02 10:05'
labels:
  - scheduling
  - parity
dependencies:
  - TASK-38576
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap F4: chatbook always pays the model call even when nothing
in the automation's scope changed. Monitor-mode (opt-in per definition via run
state) digests the retrieval result set between the executor's retrieval and its
generation call — one retrieval, never two — and records the run as
`skipped`/`no_change` with zero model calls when the digest is unchanged. Fail-open
on any digest error. Requires the new executor→handler skip channel (the handler
today maps every executor outcome to `completed`) and the order-stable digest from
TASK-38576. The snippet-window blind spot is accepted and documented in ADR-238.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With `monitor.enabled` set, an unchanged stored digest makes the run record `status="skipped"`, `outcome="no_change"`, update `watermark.last_success`, and spend zero generation calls (mock-verified)
- [x] #2 A changed digest proceeds to generation with the SAME retrieved results (no second retrieval) and stores the new digest + timestamp after the run
- [x] #3 The skip reaches the handler through an explicit ExecutionOutcome skip signal mapped to `automation_run_skipped`, silent under the existing `on_skip` gate
- [x] #4 Any digest/retrieval error fails open to a normal run (logged); monitor off (the default) changes nothing
- [x] #5 The digest is order-stable and includes per-item modification timestamps when available; the blind spot is noted in the task's implementation notes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/238-automation-run-intelligence-local-execution-state.md
Reason: implements ADR-238 decision 4 (monitor-mode) incl. the accepted digest blind spot.

Executed from the plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
(Task 3). Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

- **Executor gate** (`tldw_chatbook/Scheduling/automation_execution.py`): `_monitor_skip(app, definition_id, results)` is the first statement of the generation branch — between the retrieval and the generation call, BEFORE Task 2's continuity build, so a skip pays neither the block's `asyncio.to_thread` nor the model call, and digests exactly the (post-filter) results the run would answer on. Unchanged digest -> `_monitor_skip_outcome` (`outcome="none"`, `skip_reason="no_change"`); changed digest -> `monitor.digest` + `monitor.digest_at` stored BEFORE generation proceeds (crash self-heals next fire). All gate DB access runs through `asyncio.to_thread`; every failure path (no reachable DB, read/compare/store error) logs and returns "run normally" (fail-open).
- **Retrieval containment**: the brief's fail-open test drives a raising retrieval seam; the retrieval call is now narrowly contained into the seam's own `failed` status vocabulary (degraded run, not a skip, not an escape). Behavior delta vs. before: an outright raising retrieval now lands `completed`/`degraded`/`retrieval_failed` instead of the handler's `failed`/`execution_error` — honest vocabulary per ADR-238's fail-open rule; note for Task 4 that this class no longer reaches the `execution_error` ladder key.
- **Skip channel + handler mapping** (`scheduler/handlers/automation_handler.py`): `ExecutionOutcome.skip_reason: str | None = None` ("no_change" the only value). The handler's skip branch sits BEFORE the completed mapping, reads the field via `getattr` (injected fake executors predate the field), records `status="skipped"` / run `outcome="no_change"` / `run_summary={"skipped": "no_change"}`, stamps `watermark.last_success`, records no result row (skips never enter continuity history), and notifies through the existing `on_skip` gate — silent by default, `automation_run_skipped` when enabled.
- **Watermark placement**: the spec (B3) assigns the skip's watermark stamp to the handler, and the brief's own handler test (fake executor that never ran the gate) requires it there; the brief's executor pseudo-snippet also showed a gate-side stamp — implemented handler-side only, no double write.
- **Accepted snippet-window blind spot (AC#5, ADR-238 decision 5)**: the digest sees only the retrieved snippet windows (`source_id`, `chunk_id`, snippet hash, plus `modified_at` when provenance exposes it) — an edit to a source that falls outside every retrieved window leaves the digest unchanged and the run skips despite a real change. The `modified_at` fold-in narrows but does not close it; monitor-mode is a best-effort cost optimization under the fail-open philosophy, never a correctness guarantee.
- **Tests** (`Tests/Scheduling/test_automation_monitor_skip.py`): unchanged-digest skip with generation-call COUNT asserted (1 across two fires); changed-digest runs + stores + one retrieval per fire; monitor-off default; raising-retrieval fail-open to a degraded (non-skip) outcome; handler mapping (skipped row + watermark + silence) and `on_skip`-enabled `automation_run_skipped` notification. Brief's fakes adjusted to real signatures: `ScheduledTasksDB(str(path), client_id=...)` (no `path=` kwarg), fake app exposes `scheduling_service.db` (the executor's actual accessor), and the generation stub returns a real `LibraryRagAnswer` shape (`_classify` reads `status`/`citation_status`).
- **Modified files**: `tldw_chatbook/Scheduling/automation_execution.py`, `tldw_chatbook/Scheduling/scheduler/handlers/automation_handler.py`, `Tests/Scheduling/test_automation_monitor_skip.py` (new). ADR: existing ADR-238 linked above (no new ADR — direct implementation).
