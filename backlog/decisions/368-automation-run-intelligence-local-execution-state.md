# ADR-368: Automation run intelligence is local execution state

Status: Accepted 2026-11-02 (owner-approved design; amended the same day per
final review — decision 4's retry-ladder eligibility now names both
provider-transient failure shapes, and incident closure is any genuine
success)
Date: 2026-10-18
Renumbered: 238 -> 368 (2026-12-03). Numbered 238 when drafted (2026-10-18, pre-merge); dev independently took 238 for offline-authenticated-canvas-build-inputs (Date 2026-10-17, older), so per the 2026-10-25 owner rule that ADR keeps 238 and this one renumbers to the next free number. All references updated in the same change.
Extends: [ADR-018](018-local-server-hybrid-scheduled-tasks.md) (sync stream),
[ADR-077](077-server-offloaded-scheduled-agent-tasks.md) (execution ownership)
Spec: [2026-10-18-scheduling-run-intelligence-design.md](../../Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md)

## Decision

1. **Per-automation run state is local execution state and never syncs.**
   Watermarks, monitor digests, scratch ("notepad") entries, and retry-ladder
   progress live in `ScheduledTasksDB` (schema v8: `automation_run_state` KV table
   + ladder columns on `automation_runs`). ADR-018's sync stream covers
   *definitions* and *results*; run state joins neither. Server-scoped definitions
   get their run intelligence server-side when the server seam grows it — the same
   phase discipline ADR-077 applied to execution.
2. **The storage shape follows from the ruling.** A JSON blob on definitions would
   ride the sync stream and the server's payload-hash idempotency; a separate
   table is forced, not chosen. Definition sync payloads are unchanged by this
   ADR; no server work is required.
3. **Continuity reads results across owner scopes.** A definition's prior outputs
   are its history regardless of which side executed them, so the continuity block
   blends locally-executed and server-mirrored result rows read-only. This is not
   new sync traffic; it consumes rows ADR-018 already syncs.
4. **Four behaviors land on the local dispatch seam** (local-owner
   `recurring_question` dispatches only; reminders/watchlists/briefings/dreams are
   untouched, and TASK-18937's missed-while-closed stance is unchanged):
   - **Continuity**: the last 3 results (bounded, with an `evidence_only`
     fallback) plus scratch state render into the Library answer request as a new
     optional `prior_context` block carrying an avoid-repeating instruction. The
     answer service's pinned system prompt is untouched.
   - **Monitor-mode** (opt-in per definition): the retrieval result set is digested
     between retrieval and generation — one retrieval, never two. Unchanged digest
     ⇒ the run records as `skipped`/`no_change`, spends zero model calls, and is
     silent under the existing `on_skip` gate. Fail-open: any digest error runs
     normally.
   - **Retry ladder**: only `execution_error` (raising executor exceptions) AND
     `generation_required_unavailable` (required-mode in-band generation
     failures — the provider-transient class; the answer service never raises
     for provider outages) ladder at +5/+15/+30 min; `timed_out` never ladders
     (a 300 s policy bound must not be quadrupled). Optional-mode evidence-only
     completions never ladder (an honest success). Retries UPDATE the existing
     run row and spawn through the executor seam — never through `_dispatch`
     (the run-slot UNIQUE makes re-insert a silent no-op). Occurrence timing
     (`next_run_at`) is never rewritten. A retry re-checks ownership and
     armability at fire time.
   - **The automation incident seam is created here**: `record_task_failure` with
     `task_id="automation:<definition_id>"` opens an incident only when the ladder
     exhausts; any genuine success — a successful retry, a fresh successful
     dispatch, or a monitor skip — closes via `record_task_success` (a degraded
     completion keeps its incident for grouping). Failure
     notifications are suppressed while a retry is pending (notifications and
     incidents are two seams; both are gated).
5. **Accepted limitation — the monitor digest blind spot.** The digest sees
   retrieved snippet windows (plus modification timestamps when the result rows
   expose them), not full source content; an edit outside every retrieved window
   skips a run despite a real change. Monitor-mode is a best-effort cost
   optimization under the fail-open philosophy, and its default is **off**; the
   blind spot narrows as timestamps are included but does not close.

## Context

The hermes parity audit (rows F2–F5) found chatbook automations stateless per run:
they re-answer from scratch, repeat prior reports, pay the model call on unchanged
sources, and burn occurrences on transient provider failures. TASK-18936 closed
execution parity; this ADR closes run *intelligence* parity within the ownership
model ADR-018/077 fixed. Code verification established the constraints the design
must respect: no prompt seam in the executor module (the Library answer service
owns prompt assembly, system prompt test-pinned), automation failures open no
incident today (`record_task_failure` is wired only for briefings), run rows are
UNIQUE per schedule slot (retries cannot re-insert), and `[scheduling]` has no
list-valued config precedent.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Run state as a JSON column on `automation_definitions` | Rides ADR-018's sync stream and the server's payload-hash idempotency; the server would need to tolerate (or reject) unknown fields. |
| Continuity through the executor's `coverage_note` channel | The channel's documented contract is a retrieval-coverage sentence; overloading it hides continuity from prompt tests and invites fence-boundary drift. |
| Prepend continuity to the question | Alters the user's stored question and the scope snapshot — unacceptable. |
| Retry through the existing `_dispatch` path | The run-slot UNIQUE makes the duplicate insert return `None` and the spawn is silently skipped; retries must UPDATE + spawn. |
| Ladder `timed_out` runs | Three retries of a 300 s timeout quadruple worst-case wall time per occurrence; timeouts are policy bounds, not transient errors. |
| Defer incidents (as hermes does) without building the seam first | There is no automation incident seam to defer; `record_task_failure` is never called by the automation handler today. |
| Digest full source content | Requires re-reading entire sources per fire; the timestamp-augmented snippet digest is the bounded approximation, with the blind spot accepted. |

## Consequences

- `ScheduledTasksDB` moves to schema v8; the new columns and table must register
  in three places (migration DDL, `_AUTOMATION_RUN_COLUMNS`,
  `Scheduling/recovery.py`'s captured `(8, ddl)` layout) or backup validation
  drifts.
- The scheduler loop gains its first per-tick DB scan (due-retry check), inside
  the existing maintenance/execution admission wrappers and the emergency-stop
  hold.
- `ExecutionOutcome` grows an explicit skip signal, and the handler gains a
  `skipped`/`no_change` mapping (today every executor outcome maps to
  `completed`).
- An interrupted retry terminalizes as `failed/interrupted` at startup and does
  not re-arm; the next scheduled occurrence starts fresh.
- Monitor opt-in lives in run state (a local policy for local execution), so it is
  invisible in the server's copy of a definition — honest under decision 1.
- Workbench inspector shows run state read-only (watermark, monitor, ladder);
  no editing surface in this phase.

## Links

- Spec: `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md`
- Plan: `Docs/superpowers/plans/2026-10-18-scheduling-run-intelligence.md`
- Parity evidence: `qa/hermes-parity-2026-10-18/report.md` §F
