# Scheduling run intelligence — design

Date: 2026-10-18 (revised same day after code-verification review)
Status: Approved in brainstorm (chat); revised per design review, pending re-review
Parity context: `qa/hermes-parity-2026-10-18/report.md` rows F2–F5 (hermes cron run
memory/continuity, per-job notepad, monitor-mode skip, self-heal re-run ladder);
baseline audit TASK-18936 (all execution-parity rows already closed)
ADR required: yes — **ADR-238** (extends the ADR-018/077 line). Path:
`backlog/decisions/238-automation-run-intelligence-local-execution-state.md`

## Problem

Chatbook automations are stateless per run (`Scheduling/` greps for notepad / run_state
/ last_result / prior_output return nothing). A recurring question re-answers from
scratch every fire, repeats what it reported last time, always pays the model call
even when nothing in its scope changed, and a transient provider failure burns the
occurrence (TASK-18937 deliberately covers *missed-while-closed*, not failed
dispatches). Hermes cron has all four behaviors; this design ports them onto
chatbook's dispatch seam without disturbing the TASK-18936 verdict table or the
ADR-077 ownership model.

## Verified ground (code-anchored, 2026-10-18)

- The executor is a fixed stage pipeline: sanitize question → scope normalization →
  Library retrieval (`automation_execution.py:431-440`, returning
  `LibraryRagSearchOutcome` rows with `result_id/source_id/chunk_id/snippet/score/
  provenance`) → conditional generation (`:446-462`, already skipped today when
  `generation_mode == "disabled"`). **There is no prompt assembly in the executor
  module** — the user prompt is built in the Library answer service
  (`build_library_rag_answer_prompt`, `Library/library_rag_answer_service.py:419-458`)
  whose system prompt is test-pinned (`:116, :631`); the executor's only existing
  free-text channel is `coverage_note` (`automation_execution.py:458`).
- The handler (`scheduler/handlers/automation_handler.py`) creates run rows
  (`_dispatch:344-355`), maps **every** executor outcome to `status="completed"`
  (`:508-517`), inserts results only for `outcome=="finding"` (`:518-539`), writes
  `skipped` today only for claim-overlap (`:306-316`), and emits notifications per
  terminal status via `_notify` (`:606-653`) — the `on_skip`-defaults-False gate
  (`:53-58`) makes silent monitor skips free, notification kinds being a
  parity-locked closed Literal (`tldw_api/notifications_reminders_schemas.py:91-110`).
- **Automation failures open no incident today**: `record_task_failure` /
  `record_task_success` (`db/scheduled_tasks_db.py:1148-1193`) are called only by the
  briefing handler and loop preflight. `Scheduling/task_incidents.py` holds only the
  signature normalizer.
- Run rows are UNIQUE per `(definition_id, definition_version, schedule_slot)`
  (`migrations/v3_to_v4.py:57`): a second insert for the same slot returns `None`
  and `_dispatch` silently skips spawning (`automation_handler.py:356-360`) —
  **retries cannot re-enter through `_dispatch`**. All run-row writes gate through
  `_AUTOMATION_RUN_COLUMNS` + `_validate_kwargs` (`scheduled_tasks_db.py:167-181,
  831-848`). `automation_runs` is local-only, never synced (`:2475-2477`).
- `list_automation_results` returns newest-first per definition across owner scopes
  (`:2598-2694`); `answer` is NULL and `summary` empty for `evidence_only` results
  (`automation_execution.py:277-293, 345-360`).
- Schema migrations are a lazy-import chain keyed on `_CURRENT_SCHEMA_VERSION = 7`
  (`:64, 288-344`); `Scheduling/recovery.py` pins captured `(7, ddl)` layouts
  (`:21-59, 95-105`). The handler is a cached singleton
  (`app_service_wiring.py:2663-2676`); its `_claimed` set guards concurrent
  dispatches. `[scheduling]` config has no list-valued key precedent
  (`config.py:4553-4598`; coercers at `:1406-1477` are bool/int/float only).
- ADR-018's sync stream covers definitions (field-serialized mirrors) and results —
  confirming a JSON blob on definitions would ride sync. ADR-077 contemplates no
  local run-state KV.

## Governing ruling (ADR-238): run intelligence is local execution state

Per-definition run state (watermarks, monitor digests, prior-output context, ladder
progress) lives in `ScheduledTasksDB` and **never syncs**. Server-scoped definitions
get their run intelligence **server-side** when the server seam grows it (same phase
discipline ADR-077 used for execution). This ruling forces the storage shape: a
separate table — a JSON blob on definitions would ride the sync stream and the
server's payload-hash idempotency. Definition sync payloads are unchanged; no server
changes are required for any task in this spec.

Deliberate scope: all four behaviors apply to **local-owner `automation_definition`
dispatches only** (today: the `recurring_question` family —
`list_armable_automation_definitions` hard-filters it). Reminders, watchlists,
briefings, and dreams handlers are untouched; TASK-18937's missed-while-closed stance
is unchanged and separate.

## B1. Run-state storage (schema v8)

One new table, generalizing hermes' notepad into run state:

```
automation_run_state (
    definition_id TEXT NOT NULL,
    key           TEXT NOT NULL,
    value         TEXT NOT NULL,          -- JSON
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (definition_id, key)
)
```

Reserved keys (namespaced, enforced by the service, not the schema):
`watermark.last_success`, `monitor.enabled` (default false),
`monitor.digest`, `monitor.digest_at`, plus open scratch keys (the user-visible
"notepad" subset). Service (`Scheduling/automation_run_state.py`): get/set/delete
per (definition, key) with JSON validation, 8 KiB value bound, asyncio-to-thread DB
access. Run-state writes fail-soft (log and continue; state is an optimization, not
a correctness dependency).

Retry ladder state is **columns on `automation_runs`**, not KV:
`attempt_count INTEGER NOT NULL DEFAULT 0`, `next_retry_at TEXT`,
`retry_exhausted INTEGER NOT NULL DEFAULT 0`. Registration required at three sites:
the v8 DDL, `_AUTOMATION_RUN_COLUMNS`, and a new captured `(8, ddl)` layout in
`Scheduling/recovery.py` (including the duplicated runs DDL) or backup validation
drifts.

Prior outputs need no new storage: `automation_results` already records them
(newest-first API exists). **Continuity reads across owner scopes** — a definition's
prior outputs are its history regardless of which side executed them; this is a
conscious exception to "never syncs" (read-only blending of already-synced result
rows, not new sync traffic).

## B2. Continuity injection (Library answer-service seam)

Continuity goes through the answer service, not a fictional executor prompt seam:

- `generate_library_rag_answer` / `build_library_rag_answer_prompt` gain an optional
  `prior_context: str | None` parameter. It renders as a labeled block **before**
  the evidence fence, outside the question/evidence fences; the pinned
  `LIBRARY_RAG_ANSWER_SYSTEM_PROMPT` is untouched. The executor builds the block and
  passes it (replacing nothing — `coverage_note` keeps its documented role).
- Block content: the last **3** results for the definition (newest first), each
  truncated to 2,000 characters, total cap 6,000. Per-entry fallback: `answer` or
  `summary` when present (`synthesized` rows); otherwise title + compact
  `source_refs` line (`evidence_only` rows carry no text — never inject empty
  strings). Scratch run-state keys render after the outputs.
- Instruction, adapted from hermes: *"Earlier runs already reported the previous
  outputs. Avoid repeating what was already reported; focus on what is new or
  changed since then."*
- The block never alters the stored `scope_snapshot` / `rag_request_snapshot`; a
  definition with no prior results and no scratch state passes `None` — first-run
  behavior byte-identical to today.

## B3. Monitor-mode (opt-in silent skip, single retrieval)

When `monitor.enabled` is true for a local-owner definition, the gate sits **between
the executor's retrieval and its generation call** (`automation_execution.py:441 →
446`) — one retrieval, whose results are then either skipped or answered; never a
second retrieval:

1. Digest the retrieved result set: sorted (by `source_id`/`chunk_id` — ordering
   must not be part of the digest, retrieval order is not stable) hash over per-item
   `(source_id, chunk_id, snippet digest)` **plus any per-item modification
   timestamp the result row's provenance exposes** (plan-time check; include it if
   available — it is the cheapest defense against the snippet-window blind spot).
2. Compare to `monitor.digest`. **Unchanged** → return a skip signal; the handler
   records the run as `status="skipped", outcome="no_change"`, updates
   `watermark.last_success`, and spends zero model calls. **Changed** → proceed to
   generation with the same results, then store the new digest + timestamp.
3. **Skip signaling is a new executor→handler channel**: `ExecutionOutcome` grows an
   explicit skip form (the handler today maps every outcome to `completed`;
   `skipped` exists only for claim-overlap). The handler's new mapping emits
   `automation_run_skipped` per the existing `on_skip` gate (silent by default).

Fail-open rule: any error computing or comparing the digest (retrieval failure,
corrupt stored state) logs and proceeds to a normal run. **Documented blind spot
(ADR-238):** the digest sees retrieved snippet windows, not full source content —
an edit outside every retrieved window leaves the digest unchanged and the run
skips despite a real change. Monitor-mode is a best-effort cost optimization under
the fail-open philosophy; the digest includes modification timestamps when
available precisely to narrow this.

## B4. Dispatch retry ladder (+ building the automation incident seam)

For `recurring_question` dispatches that failed with
`failure_reason.code == "execution_error"` (the provider/transient class) —
**not** `timed_out` (a 300 s policy bound; retrying it 3× would quadruple worst-case
wall time), `advance_error`, or `bookkeeping_error` (never executed).
Required-mode in-band generation failures (`generation_required_unavailable`,
amended 2026-11-02 per final review) are that same provider-transient class
and ladder identically — the answer service never raises for provider outages
(a 503/auth/rate-limit failure returns a FAILED `LibraryRagAnswer`), so a
raising-only eligibility left the ladder and the exhaustion-only incident seam
unreachable for their target class; optional-mode evidence-only completions
never ladder (an honest success).

- Offsets `+5 / +15 / +30` minutes, global default
  `[scheduling] automation_retry_offsets_minutes = [5, 15, 30]`; empty list
  disables. New list-valued key with its own junk rule (no `coerce_list` precedent
  exists — sanitize to positive-float minutes, drop invalid entries, warn).
- **Retry path is UPDATE + spawn, never `_dispatch`**: on eligible failure, update
  the same run row (`attempt_count += 1`, `next_retry_at = now + offset[count-1]`,
  status back to `queued`); the loop gains a due-retry check in the tick — a new
  per-tick `SELECT` on `automation_runs`, run inside the maintenance/execution
  admission wrappers and honoring the emergency-stop hold (no per-tick scan
  precedent exists; the missed-fire work of 18937 is dispatch-time, not a scan).
  At fire time the retry **re-checks armability and ownership** (a definition may
  have transferred to the server since the failure) via the `_still_armable` /
  `is_server_scoped_owner` precedent, then spawns through the executor seam without
  re-inserting a run row. A claim collision (manual run-now in flight) neither
  consumes an attempt nor writes the overlap-`skipped` row.
- **The automation incident seam is built here, wired to the ladder's end**:
  `record_task_failure` with `task_id="automation:<definition_id>"` (mirroring the
  briefing convention) opens the incident **only when the ladder exhausts**
  (`retry_exhausted=1`) — the deferral is inherent because the seam is new. A
  retry that succeeds calls `record_task_success` (closes any prior incident from
  earlier occurrences). While a retry is pending, the handler's `_notify` failure
  emission is suppressed (notifications and incidents are two seams; gate both).
- Occurrence semantics untouched: `next_run_at` is never rewritten by the ladder;
  schedule advance happens at dispatch exactly as today. A retry that is
  interrupted by a restart is terminalized `failed/interrupted` by startup
  reconciliation and **does not re-arm** — the next scheduled occurrence starts
  fresh. Run-now is always a fresh occurrence.

## Components

- `Scheduling/db/migrations/v7_to_v8.py` (new, following `v6_to_v7.py`'s shape;
  idempotent, self-detecting) + `_CURRENT_SCHEMA_VERSION = 8`.
- `Scheduling/db/scheduled_tasks_db.py`: run-state CRUD; `_AUTOMATION_RUN_COLUMNS`
  additions; newest-success helper for continuity.
- `Scheduling/recovery.py`: captured `(8, ddl)` layout.
- `Scheduling/automation_run_state.py` (new): service API, reserved keys, digest
  function, watermark helpers.
- `Scheduling/automation_execution.py`: monitor gate between retrieval and
  generation; skip signal; prior-context block construction.
- `Scheduling/scheduler/handlers/automation_handler.py`: skip-status mapping;
  ladder failure classification + row updates + notification suppression; incident
  wiring; retry spawn path (reusing the singleton so `_claimed` protects it).
- `Scheduling/scheduler/loop.py`: due-retry check in the tick (admission-wrapped).
- `Library/library_rag_answer_service.py`: optional `prior_context` parameter.
- `config.py`: `[scheduling] automation_retry_offsets_minutes` + sanitization.
- Workbench read-only surfacing rides `definition_detail.py` (watermark, monitor
  state, digest time, ladder status); no new screens or keybindings.

## Error handling

Run-state writes fail-soft; monitor fails open (including the documented digest
blind spot); ladder is bounded (max 3), excludes non-transient classes, never
rewrites occurrence timing, defers both notification and incident to exhaustion,
and never re-arms interrupted retries. A crash between storing a new digest and
recording the skip self-heals on the next fire (digest stored ⇒ next fire compares
against it).

## Testing

- Schema: `Tests/Scheduling/test_migrations.py` fresh-DB floor moves 7→8 (floor
  pins kept); v7→v8 direct migration + rollback round-trip; recovery layout v8.
- Service: reserved-key enforcement, JSON round-trip, 8 KiB bound, watermark
  helpers, digest stability under result reordering.
- Continuity: `prior_context` rendered outside fences with the instruction; K=3 and
  char caps; `evidence_only` fallback (title + source_refs, never empty); `None`
  first-run byte-parity; system prompt unchanged (pin test still passes).
- Monitor: seeded unchanged digest → `skipped`/`no_change` with zero generation
  calls (mock); changed digest → run + digest stored; retrieval failure → fail-open
  run; handler maps skip to `automation_run_skipped`.
- Ladder: eligible failure → `next_retry_at` set, no incident, no failure
  notification; due-retry tick spawns via UPDATE path (no second run row);
  claim-collision consumes nothing; exhaustion → terminal `failed` + incident opens
  + notification fires; `timed_out` never ladders; `next_run_at` never rewritten;
  ownership transfer between failure and retry → retry stands down; run-now
  unaffected.
- Live verification per `backlog/docs/lessons-live-verification.md`: a real
  recurring question with monitor on skips on an unchanged library and fires on an
  edit; a forced provider failure retries on schedule without alerting, then alerts
  once on exhaustion.

## Non-goals

Server-side run intelligence; webhook/event triggers (report F9 — server's home);
agent-tool notepad access (lands with the future `agent_task` executor); run-state
sync; editing run state beyond read-only display; extending the ladder to
reminder/watchlist/briefing/dreams handlers; changing TASK-18937 missed-fire
semantics; full-content digesting for monitor (timestamp mitigation only).
