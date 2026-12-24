# Schedules and workflows

This document describes the unified scheduler (reminders, watchlist checks, briefings, automations), the transfer/ownership model with the server, the Schedules workbench, and the session-scoped execution exposed by the Workflows destination (ADR-138). Meetings is a capture surface outside the scheduler and is covered briefly at the end.

## Authoritative files

| Concern | File | Key symbols |
| --- | --- | --- |
| Loop | `Scheduling/scheduler/loop.py` | `SchedulerLoop` — `tick`, `_dispatch_due`, `_still_armable`, lateness causes (away/busy/stalled) |
| Queue | `Scheduling/scheduler/queue.py` | `PriorityQueue` rebuilt from DB + projections; drops server-owned and transferring rows |
| Handlers | `Scheduling/scheduler/handlers/` | `ReminderHandler`, `WatchlistCheckHandler`, `BriefingJobHandler`, `AutomationDefinitionHandler`; briefing/automation handlers are fire-and-forget off the tick |
| Trigger model | `Scheduling/schedule_compute.py` | `compute_next_run_at` — one_time, interval (60 s floor), daily, weekly, cron; **advance-from-now** (elapsed slots skipped, never replayed); never raises |
| Constants | `Scheduling/constants.py` | poll 30 s, missed-fire grace 60 s, handler timeout 300 s |
| Models | `Scheduling/models.py` | `ReminderTask`, `AutomationDefinition`, `AutomationRun`/`Result`, `AutomationFamily` (`recurring_question`, `agent_task` — enum-only, no executor) |
| DB | `Scheduling/db/scheduled_tasks_db.py` + `db/migrations/` | schema v7: reminders, automation definitions/previews/runs/results, audit events, sync tables, run ledger (`scheduled_task_runs`), incidents (`task_incidents`) |
| Service | `Scheduling/services/scheduling_service.py` | `SchedulingService` — CRUD, run-now, server transfer state machine, `recover_inflight_transfers` |
| Server sync | `Scheduling/services/sync_engine.py`, `server_client.py` | replays `pending_mutations`; typed server error hierarchy |
| Automations | `Scheduling/automation_execution.py`, `automation_health.py`, `recurring_question_scope.py` | `execute_recurring_question` = library RAG search + grounded answer; read-time health (never persisted) |
| Projections | `Scheduling/services/watchlist_projection.py`, `briefing_projection.py` | synthetic tasks from SubscriptionsDB cadences |
| Dreams | `Scheduling/services/dreams_projection.py`, `Scheduling/scheduler/handlers/dream_track_handler.py`, `Dreams/track_service.py` | `DreamsProjection`, `DreamTrackHandler`, `run_track_check` — local projected discovery/question-track jobs; tracked runs and due clocks live in DreamsDB |
| Liveness | `Scheduling/scheduler_heartbeat.py`, `tldw_chatbook/emergency_stop.py` | heartbeat JSON each tick; global emergency-stop file checked before dispatch (unreadable reads as **stopped** — fail-safe) |
| UI | `UI/Screens/scheduling/schedules_workbench.py` + siblings | three-pane workbench, results inbox, conflicts tab, sync status |
| Workflows | `UI/Screens/workflows_screen.py`, `Workflows/` package | local authoring surface + authoring/document/draft/session services — see below |

## Scheduler flow

1. **Define**: the workbench form → `SchedulingService.create_reminder` / `save_definition` → DB rows (`schedule_kind` one_time/cron for reminders; a `schedule` JSON dict for automations). Mutations call `request_reload()` so a new task arms on the next tick rather than the next periodic reload.
2. **Arm**: every poll interval (30 s) the loop freezes `now` and pops everything due (`next_run_at <= now`); server-scoped rows (`owner_id` starting `server:`) and rows in dormant transfer states are refused at both queue load and dispatch time.
3. **Execute**: emergency-stop check → run-ledger row (reminder/briefing types) → optional handler preflight (bounded 10 s) → the handler awaited inline under `wait_for` with the effective timeout (row override > 300 s default; ≤ 0 disables). Long handlers (briefings, automations) spawn `asyncio.Task`s held in strong-ref sets so a multi-minute LLM call cannot stall the serial tick; an overlap guard degrades too-frequent intervals to back-to-back runs, never concurrent. For detached jobs, this timeout bounds the awaited handler dispatch, not the spawned job's execution lifetime.
4. **Record reminders**: `mark_reminder_dispatched` advances the schedule from **now** (missed slots skipped), records `missed_at`/`missed_count` past the grace window with an attributed cause (`away`/`busy`/`stalled`), closes the ledger row, and dispatches notifications. Startup reconciliation fails `running` ledger rows left by a prior process.

`SchedulingService.recover_startup` reconciles stale automation runs, recovers
definition transfers, then reads local reminder transfers. For the stock
file-backed store, each of those calls runs in a finite worker with its own
storage admission. The app owns the recovery task through shutdown.
`TldwCli._run_scheduler_after_local_recovery` waits for the local pass after
the existing UI-ready check. The remote reminder lookup can finish while
the scheduler runs.

The automation definition form admits Save synchronously before starting its
`automation-form-save` worker. While the admitted save is pending, its button
shows **Saving…** and is disabled; repeated button or direct Save actions retain
the original operation instead of cancelling a waiter whose SQLite thread may
still commit. Validation errors, server refusals and failed writes keep the draft
open and restore Save for retry. Successful local saves and offline server saves
retain the service's `saved` and `queued` outcomes respectively (ADR-291).

Completion acknowledges the submitted raw form snapshot. Newer editable values
keep the form open and dirty; an unchanged successful form still closes. A
successful create adopts its durable definition ID before reading row metadata,
so another Save updates the same row even if that postcommit read fails. Only
the owner selector is locked during admission and after identity adoption;
failed creates restore it. A later confirmed discard returns the last successful
`saved`/`queued` outcome so the workbench refreshes the already persisted row
(TASK-36362). These are form-local acknowledgements, not cancellation of an
admitted physical write.


Hosted Results review actions (`r`/`d`/`o`/`a`) admit one mutation
synchronously before worker dispatch. Further review gestures show a busy refusal
until the mutation and repaint settle, so they cannot cancel an admitted per-row
Mark all read batch. Admission captures the selected result and its definition,
or the scope's current unread IDs; cursor movement, refreshed definition lookups,
and later arrivals cannot retarget it. A batch retains the existing per-row
success/failure count and failed rows remain unread for retry. Review-plus-outbox
transactions and each row's owner still belong to `SchedulingService` (ADR-291).

Reminder bulk toggle and confirmed deletion share one synchronous workbench
admission before worker submission. The batch freezes each row's ID and owner,
and toggle also freezes its desired enabled value. Further bulk gestures and
mark/clear gestures receive a busy refusal until mutation and refresh submission
settle; cursor navigation remains available. Completion removes only the captured
marks and preserves the existing per-row success/refusal/failure counts. Worker
submission failure retains marks for retry, and every settlement releases
admission. Service ownership, transfer guards and offline outcomes remain under
ADR-291; this screen-local guard does not establish physical cancellation of a
remote request or extend the batch lifetime beyond the workbench.

Full reminder-form Saves use named, non-exclusive mutation workers (TASK-37032).
Each callback captures its service, reminder ID, selected owner and copied form
payload before dispatch. Updates for the same captured owner/reminder wait for all
prior same-identity form workers to settle before calling the service. This keeps
an older accepted response from overwriting a newer acknowledged edit or deleting
its offline queue entry. Different reminders and separate creates remain independent;
creates never wait on other creates. A later dismissed form cannot cancel an
already admitted Save. The form's existing dismissal still prevents repeated Enter
from submitting it twice. Successful acknowledgements refresh the Queue; a deleted
or newly transfer-locked row's `None` service result uses the existing failure
feedback and refresh instead of a success toast. Mounted real-service/SQLite controls
hold an accepted first response, submit the same reminder again and verify the newer
Queue/SQLite value, including a second offline update. This is a full-form policy;
inline edits and global service callers retain their existing contracts. Worker
cancellation is never evidence of remote rollback; screen lifetime is unchanged.

Offline full-form updates project queued fields onto the existing server-write
allowlist and serialize datetimes as ISO strings. The computed local `next_run_at`
remains in SQLite rather than being replayed to the strict server update method.
Partial payloads and explicit nulls retain their shape. The pending mutation's
top-level idempotency metadata still belongs to `ScheduledTasksDB` and is stripped
only by the existing client seam, as ADR-291 requires. Private mounted controls
exercise durable offline queues and reminder sync replay through the real
`SchedulingServerClient` and `ServerNotificationsService` request schema with a
controlled API transport; retry, schema and conflict policies are unchanged.
Retaining explicit nulls in the durable queue does not establish remote null
clearing: the unchanged notification transport omits `None` request values.

## What can be scheduled

- **Reminders** — one-time or cron-recurring; notification dispatch.
- **Watchlist checks and briefings** use two local projections over
  [SubscriptionsDB v4](subscriptions-watchlists.md#briefing-schedules).
  Neither writes a reminder or automation row.
  - `watchlist:<subscription_id>` uses the source's check frequency and
    `[scheduling] watchlist_checks_enabled`. **Sources → Next check** is
    the feed fetch time, shared across Watchlists that use the source.
  - `briefing:<watchlist_id>` uses `briefing_schedules_enabled` and one
    opt-in schedule. `BriefingProjection` requires a successful feed check.
    A daily time follows its IANA zone and catches up only on the current
    local date. A rolling interval counts from the latest attempt or
    completion, including manual generation. `BriefingJobHandler`
    rechecks eligibility and revision before generating text from stored
    items. Both projections run only while Chatbook is open.
  - The editable Schedules queue excludes both projections.
    `UI/Screens/scheduling/briefing_summary.py` reads saved schedules
    separately. **Manage briefings** routes to **Watchlists → Briefings**
    for editing or stopping a single schedule. **Library Reports** opens
    the [cross-Watchlist read model](artifacts.md#daily-reports-the-read-model-adr-323).
    Settings controls dispatch for all lists. Disabling dispatch preserves
    schedules, feed checks and history.
- **Automations** — family `recurring_question`: a library RAG search plus a grounded answer on a cadence; findings land in `automation_results` and the results-tab inbox. Family `agent_task` exists in the enum only — no executor is registered.
- **Dreams discovery and question-track checks** — local, opt-in `[dreams]` projections; see below.
- **Meetings are not schedulable** — no handler, no projection, no task type.

`DreamsProjection` reads `[dreams] enabled` live and emits the local `dreams:cycle` task plus one `dream_track:<id>` task per **active question** item. Page-tracking uses the existing subscription/watchlist projection; paused, retired and page items emit no Dreams track task. `app_service_wiring.py` attaches the projection and `dream_track_check` handler in the same post-`_ui_ready` slice. `DreamTrackHandler` spawns checks into a strong-reference task set so they do not hold up the serial tick; `app_lifecycle.py` cancels them through the handler's separate bounded shutdown seam. `run_track_check` guards per-item overlap and records track runs plus `last_checked` in DreamsDB; that persisted clock drives the next projection instead of `mark_reminder_dispatched`.

## Server ownership and transfer (ADR-077/112)

`owner_id = "server:<user_id>"` rows are the server's to execute — the local loop never arms them, and manual run-now refuses them and any row mid-transfer. Transfers CAS `transfer_state` (e.g. `to_server_sent`); `recover_inflight_transfers` un-sticks crashed transfers at startup. Server-scoped history is server-authoritative — the local run ledger skips those rows.

## Workflows: local authoring and session execution

ADR-138 (`backlog/decisions/138-portable-workflow-definitions-and-local-execution.md`) governs portable workflow definitions and local execution. The current state on this branch:

- **Authoring is live.** The `Workflows/` package provides the model (`Revision` — immutable saved definitions with portable identity and lineage; `Draft`), a step catalog (contracts, field specs, discovery), the `DocumentService`, a draft-session service with confirmation versions, expressions, and `WorkflowAuthoring`. The app exposes them lazily (`ensure_workflow_authoring()` populating `app.workflow_documents` / `app.workflow_drafts`); the screen degrades to an "authoring owner unavailable" panel when they are absent. `WorkflowsScreen` is a library/navigator/editor authoring surface with save-revision, validate, import, and export.
- **Manual server definition exchange.** `Workflows/server_exchange.py` binds the active server and authenticated account for list, detail and create. Fetch sends reviewed definition JSON to `WorkflowAuthoring.import_definition()`. Publish requires a create receipt and compares the definition read back by its returned server ID. Portable identity remains in metadata, and existing local identities refuse imports.
- **Saved revisions can run.** `_run_saved()` opens setup and confirmation, then uses `app.ensure_workflow_session()` to compose one app-owned, in-memory sequential session. Run is enabled after the required services and saved-revision checks; an unsaved draft prompts for which revision to run. The supported execution path is keyless llama.cpp to Local Note, with existing session permissions and worker ownership. Execution is session-only, without persisted run recovery; the roadmap copy describes later branching/parallel scope.
- The `Image|Video_Generation/workflows/*.json` files are provider pipeline payloads, unrelated to this destination. `Docs/User_Guide/workflows.md` is a self-declared stub.

Specs: `Docs/superpowers/specs/2026-09-14-workflows-authoring-compatibility.md`, `2026-09-14-workflows-authoring-dev.md`, `2026-09-16-workflows-first-run-design.md` ("first sequential workflow: execution design checkpoint").

## Meetings (brief)

`UI/Screens/meetings_screen.py` (F7) records a call/room with a live labelled transcript (`Audio/meeting_owner.py`, `meeting_session.py`); Stop saves raw audio + segment transcript and queues the recording for Library ingest (diarization) as a searchable media item. Server-side meetings listing is a separate scope service. Relation to the scheduler: none.

## Config keys (`[scheduling]`)

`sync_interval_seconds` (300) + sync retry knobs, `scheduler_poll_interval_seconds` (30), `missed_fire_grace_seconds` (60), `handler_timeout_seconds` (300), `reminder_catchup_hours` (24), `watchlist_checks_enabled` (true), `watchlist_checks_shadow` (false), `briefing_schedules_enabled` (true), `daily_report_demo_banner_dismissed` (false). DB path override `scheduled_tasks_db_path` (default `<user_data>/tldw_chatbook_scheduled_tasks.db`).

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Emergency-stop file unreadable | Reads as stopped — holds work (fail-safe) |
| Handler timeout | Cancels the awaited handler; **reminder schedules still advance**. This does not bound work already detached into a spawned task. |
| Failed preflight | Distinct outcome + grouped incident; does **not** consume the occurrence (one-time stays armed) |
| Heartbeat/ledger/incident write failure | Never breaks dispatch (guarded, debug-logged) |
| Callback breakage | `on_reminder_dispatched` / `on_queue_changed` failures never fail a dispatch |
| Junk TOML values | `coerce_positive_float` fallback (bools rejected) |

## Governing decisions

ADR-291 (`291-local-server-hybrid-scheduled-tasks.md`), ADR-019 (watchlist scheduler migration), ADR-077 (`077-server-offloaded-scheduled-agent-tasks.md`), ADR-339 (`339-schedule-editor-shape.md`), ADR-112 (`112-per-task-schedule-ownership-transfer.md`), ADR-116 (`116-schedules-inspector-editing.md`), ADR-138 (workflow definitions and session execution), ADR-196 (`196-dreams-daily-discovery-and-tracking.md`; Dreams discovery/tracking). User guide: `Docs/User_Guide/schedules.md` (the authoritative behavior copy for liveness, preflight, incidents, lateness, run-now, transfers, timeouts).

## Verified gotchas

1. The scheduler worker is a **coroutine** worker (never `thread=True`) — the watchlists in-flight guard is lock-free on the one-event-loop invariant.
2. Missed-fire cause attribution is falsifiable: `busy` is backed by the previous tick's measured dispatch span.
3. `automation_health` is read-time only; persisting it would drift from the run ledger.
4. A reminder handler timeout advances its schedule — a wedged reminder handler can burn occurrences by design (bounded by the handler timeout).

Dreams startup uses a bounded first-dispatch wait plus a separate per-task guard
installed by `track_reconcile.first_dispatch_gate`. Timeout/error releases the
wait, while `DreamsDispatchGate.permits` retains refusal for pending Dreams-owned
subscriptions and linked reminders until persisted reconciliation is verified.
Unclassified watchlists stay held if ownership could not be read; unrelated
scheduler types and positively classified unrelated sources remain eligible.
Held occurrences do not enter the run ledger or advance their due clock.

## Inline reminder edit ownership

Each Frequency edit captures its reminder ID, field and submitted value. Its exclusive workbench worker is scoped to that reminder and field, so changing another reminder cannot cancel the first save. Same-reminder later intent keeps the existing supersession behavior; cancelling a client await does not imply remote rollback. Completion refreshes authoritative data. It only clears or paints the inline error when the reused detail row still belongs to the captured reminder; a failure after selection moves is reported as an earlier edit failure instead of overwriting the current row (TASK-36728; ADR-291, Proposed ADR-116 context).
