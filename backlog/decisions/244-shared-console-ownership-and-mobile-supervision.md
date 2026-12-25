# ADR-244: Shared Console ownership and mobile agent supervision

Status: Accepted (implemented)
Date: 2026-10-25
Related Task: [TASK-39433](../tasks/task-39433%20-%20Design-shared-Console-ownership-and-mobile-agent-supervision.md)
Spec: [Shared Console ownership and mobile supervision](../../Docs/superpowers/specs/2026-10-25-shared-console-mobile-supervision-design.md)
Plan: [Shared Console mobile supervision implementation](../../Docs/superpowers/plans/2026-10-25-shared-console-mobile-supervision-implementation.md)
Supersedes: [ADR-234](234-served-mobile-companion-surface.md), its separate mobile execution/storage contract
Amends: [ADR-236](236-served-desktop-approval-relay.md), its mounted-card, browser-lifetime and Canvas-coupled relay contract; [ADR-251](251-served-terminal-page-isolation.md), terminal page authority over a retained Console child
Amended by: [ADR-434](434-restored-legacy-mobile-run-files-and-single-import.md) (accepted 2026-12-24) for restored legacy run files, the already-imported check and an unused citation key

## Context

The operator needs to inspect and correct existing Console agents from a phone
over VPN, including individual subagents, and switch between existing chats.
Work must survive browser closure and network loss while `--serve` remains alive.
Served mode is first; native process attachment follows later.

The existing Console already supports viewless execution. `ConsoleRuntime` owns
the store/controller/bridge and accepted turns above the screen lifetime. The
legacy mobile service instead constructed a separate engine graph over three
databases under `user_data_dir()/mobile`. That isolated phone-created chats,
workspace bindings and run history from the normal Console. Its partial desktop
approval relay did not make those chats shared. Separately, served terminal
WebSocket teardown stopped the owning AppService child.

`AgentRunsDB.reconcile_orphaned_runs` also assumes one app instance per data
directory: its default constructor sweep can mark another process's live runs as
errors. Consolidating paths without qualifying that recovery owner is unsafe.

The private control broker also disconnected on event-queue overflow, while its
relay drainer started only on first mobile use. Applying owner-loss shutdown to
that unchanged transport would stop healthy agents after ordinary event traffic.

The storage split is an implementation divergence documented in ADR-234's
2026-10-16 amendment. It must be corrected as part of this work, not retained as
a second execution system behind an improved mobile UI.

## Decision

1. All served interfaces use canonical profile conversation, workspace and run
   stores. Remove mobile-only database selection and the separate mobile engine
   construction. Existing database responsibilities stay separate; phone-created
   chats become ordinary Console chats.
2. Keep execution in the existing Console runtime and domain owners. Retain one
   served child App/runtime per canonical profile/storage identity, containing
   that profile's open chats. A small served registry routes clients and live
   chat identities. The executing child/native process holds the OS-backed fence
   for the actual secured `agent_runs.db` resource before execution-capable opens,
   run recovery and dispatch. Profile tuples cannot partition a shared run file;
   validate aliases and safe creation identity. The parent owns routing only.
   Parent loss closes child admission and begins shutdown without releasing the
   fence until physical retirement. Native/served entry points, explicit sweeps
   and auxiliary execution writers must honor it; non-owning reads cannot sweep
   or migrate another owner's store. No new engine or scheduler is introduced.
3. Browser connections are revocable attachments. Retain the owning process and
   output drain across disconnect, and restore terminal modes (mouse, bracketed
   paste, cursor, alternate screen and sync) plus a full render on reattachment,
   without restarting the driver input thread or agent. Permit one terminal
   input/viewport attachment per Console at a time plus concurrent independent
   phone views. Stale attachments cannot mutate or tear down their successor.
   Server shutdown and explicit native lifecycle actions retain their cancellation
   boundaries.
4. Extend the existing authenticated mobile API and bounded process transport
   with runtime-owned snapshots, events and explicit commands. Control transport
   availability is independent of Canvas enablement; Canvas capabilities retain
   their existing session fences and feature revocation. Mobile view selection
   never changes the desktop active tab as an implementation shortcut.
   The served lifecycle starts private event draining before child publication
   and retains it without phone subscribers or mobile-surface use. Projection
   overflow drops/coalesces replaceable events and retains bounded reset state
   until a current snapshot reconciles affected views. It cannot close the host
   control channel, release its execution fence or trigger owner-loss shutdown.
   Native decisions and command responses/receipts retain their authority;
   genuine parent/control-channel loss still invokes bounded shutdown.
5. Commands identify the owning epoch/runtime, exact chat/session incarnation
   and applicable run/handle/round/revision. Reuse native admission, queues,
   hooks, workspace authority, permissions, decision resolution and subagent
   mailboxes. Add explicit-target seams where native active-tab operations need
   them; keep existing active-tab callers on the same underlying behavior. Phone
   Send owns immutable submitted text and checked target revisions. Extend native
   admission without capturing, clearing or invalidating on desktop drafts,
   attachments, prefill or staged RAG. Those phone composition features are not
   introduced in this release; normal committed chat context still applies.
6. Assign mutations stable command IDs and body-free receipts. Reconnection
   reconciles authoritative outcomes and a bounded snapshot/event boundary;
   it never blindly replays a mutation. Preserve unknown outcomes through owner
   loss instead of claiming exactly-once external effects. Server-issued command
   tickets bind action, target and epochs to an authenticated immutable five-minute
   monotonic submission expiry. Keep deduplication evidence for valid tickets;
   pruning never makes an expired ID executable. Retain unknown outcomes through
   review/recovery and reuse native turn/round identities where sufficient.
   Capacity pressure refuses new non-idempotent submissions without blocking
   exact-target native Stop. Ticket expiry does not cancel accepted work. Answer
   decisions once through their retained owner, including background/viewless rounds.
7. Consolidate legacy mobile data using existing maintenance/capture/recovery
   machinery with explicit coverage of legacy stores and referenced files.
   Journal source/destination identities, conflict mappings, per-DB committed
   batches and final verification. Preserve complete history, references and
   authority restrictions. Legacy source identity is physical, not implied by the
   active configuration; review ambiguous destination attribution and claim each
   source once with a receipt bound to its reviewed destination. Quarantine all
   imported automatic-work/result-delivery authority, including completed runs
   with undelivered results, until fresh native review. Preserve truthful statuses
   and delivery stamps; ordinary startup recovery and new manual turns do not
   approve imported chains. Fence writes through interruption; cut over only
   after verification. Keep originals as recovery copies; no automatic deletion
   or replay of imported pending agent work is authorized.
8. Build on the existing `/m` page, auth and static assets. Open on Chats and
   provide live transcript/decisions, main-agent controls, and direct subagent
   guidance/Stop with an always-visible target. Keep page-local navigation and
   drafts independent, make connection uncertainty visible, and queue no offline
   commands. Existing browser Library reading remains available.
9. Scope phone control first to the served runtime. Native discovery/attachment
   requires the later phase; exclusive native-or-served execution per canonical
   profile is the first release's coexistence limit. An active native owner or
   another served server prevents competing execution, while ordinary read-only
   access can continue without recovery sweeps. Never treat unregistered native
   rows as remotely controllable or infer owner death from a timeout. Existing
   dispatch recovery and maintenance admission remain separate authorities.

## Binding implementation contracts

### Schema heads, migrations, and read-only preflight

- **Installed schema heads:**
  - ChaChaNotes **v101** (`DB/migrations/chachanotes_v100_to_v101_mobile_consolidation.sql`) installs the mobile consolidation receipt table after all native migrations (including v87 trace child segments, v88 message/mix-in locators, v89 index removal, v90 trace-call run/sequence index, v91 sequence lineage, v92 local tool preferences and the merged Notes, Chat and Research histories through v100).
  - Workspaces **v16** (`DB/migrations/workspaces_v15_to_v16_mobile_consolidation.sql`) installs consolidation batch receipts and workspace binding authority holds after Research sync v15. Sync tables belong to the canonical profile and grant no legacy mobile import authority.
  - AgentRuns **v32** (`console_command_receipts`) and **v33** (`mobile_consolidation_batches`, `mobile_import_authority_holds`) store command deduplication receipts, passive imported command history, and execution-authority holds.
- **Supported legacy capture range:** Exact native ChaChaNotes **v81–v92** (preserving exact predecessor catalogs, including empty v86–v92 prompt-mixin tables v92 local tool preferences and the merged Notes, Chat and Research histories through v100 as unsupported-populated dispositions), Workspaces **v8–v10**, and AgentRuns **v24–v25** (retaining both ADR-147 and ADR-344 AgentRuns SQL catalog variants).
- **Read-only preflight (`Backup_Recovery/profile_paths.py`, `DB/mobile_preview_lineage.py`):** Before any selected native owner opens for writing, read-only must-exist nonimmutable SQLite inspection (`db.workspaces.preflight` plus existing Chat/Runs read roles) refuses known incompatible unmerged preview stamps (receipt-bearing Chat v86–v93 and Workspace v11 previews) with retained-copy guidance. SQLite may coordinate SHM and create an empty WAL; main and pre-existing WAL bytes, identity, and modes remain unchanged.

### Execution fencing and served terminal attachment (amends ADR-251)

- **Physical execution lease (`Chat/console_execution_owner.py`):** Nonblocking OS lease on the secured physical `agent_runs.db` parent/leaf, acquired lazily before execution-capable opens, sweeps, or dispatch. Read-only handles (`open_read_only`) never migrate, sweep, or acquire execution ownership.
- **Retained child & terminal reattachment (`Web_Server/served_console_hosts.py`, `Web_Server/console_web_driver.py`):** Terminal WebSocket upgrades validate the handshake and finish shared child startup before starting the 15 s heartbeat; stale or disconnected attachments detach without stopping the retained `TldwCli` child or input thread. The bounded terminal queue (64 frames / 1 MiB) yields once on enqueue to runnable consumers while still detaching stalled sockets. Explicit cold phone host bootstrap (`POST /api/v1/mobile/console/host`) waits up to 20 s for child control authentication; ordinary discovery/broker calls retain 5 s deadlines.
- **Owner-loss shutdown & Canvas independence:** Genuine parent/control-channel loss closes admission/wakes, fences the installed controller, and drains project-index, view-worker, and image owners before releasing the execution lease (uncertain cleanup retains the lease until process exit). Disabling Canvas revokes Canvas launches/capabilities only and leaves Console control and terminals alive.
- **Saved-session identity & cancellation isolation:** `ConsoleChatStore.resolve_saved_session` shares one shielded hydration operation across terminal, Buddy, Goal, and remote opens. Saved-session `CanvasScope` uses explicit boolean `ephemeral` state rather than ID equality. Native model-call cancellation binds exact `LoopDeps.should_cancel` per run actor so surviving fleet children retain independent Stop semantics.

### Private control transport, projections, commands, and receipts

- **Protocol separation:** Private loopback control protocol **v3** (methods `console.snapshot`, `console.events`, `console.ticket`, `console.command`, `console.receipt`) is independent of Canvas and public HTTP `/api/v1/mobile` protocol **v1**. Parent transport sequence (`ConsoleEventBuffer`, 64-frame cap) and native invalidation sequence remain distinct cursors; snapshot capture registers its parent boundary before native capture and only acknowledges a complete reconciled chain.
- **Command tickets & receipts (`ConsoleRemoteCommands`, `ConsoleRemoteReceipts`):** Child-only HMAC command tickets bind an immutable 5-minute monotonic expiry, server/Console epochs, exact `ConsoleTarget`, action, and payload fingerprint. `console_command_receipts` is capped at 4,096 rows; at capacity, non-idempotent mutations refuse while authenticated exact-target Stop/subagent Stop still runs via the idempotent native path and reports `stop_requested_exit_unconfirmed_receipt_unavailable_capacity`.
- **Command-owned input & refresh hints:** Phone Send uses `input_origin="command"` with all five confirmed target revisions (`settings`, `generation_settings`, `context_policy`, `identity`, `conversation_binding`), refuses cardless Ask compaction before durable acceptance, never clobbers desktop drafts/attachments/prefill, and preserves trace-Retry continuations. A flag-free `console.changed` event is a refresh hint that preserves confirmed gesture targets while `reset`, `reset_required: true`, disconnect, or failed refresh immediately revokes answerability.
- **Bounded projections & answerability:** Snapshot/receipt pagination caps at 100 rows / 64 KiB (2,000-codepoint / 8 KiB latest-output window); answerability claims require a live registered subscription (64-client / 100-round caps) and exact rendered round identity.

### Legacy consolidation, accounting bounds, and authority quarantine

- **Maintenance admission & two-partition capture:** Exclusive ADR-126 maintenance wraps two fixed capture partitions (legacy source + canonical rollback). Required canonical owners must be explicitly initialized before preview/apply. Missing optional parents/databases use journaled exclusive temp-inode creation (`mobile_path_intended` → `mobile_path_staged` → `mobile_path_observed`) with no name-only adoption. All native readers retire before publication or owner writes; interrupted operations resume receipt-first (`consolidate-mobile` / `recover`) with one-time physical source claims and a durable `mobile_committed` terminal.
- **Accounting bounds:** Cumulative materialization allowances bound work without promising universal profile fit: **16 GiB** public coordinator (4 GiB until ADR-434) coupled to the **16 MiB** private native proof child, **64 MiB** ordinary `require_mobile_cutover` coordinator (using live read-only `recovery.mobile.completion.read` transactions so concurrent App writes do not fail cutover), and bounded 4 KiB single-entry rollback verification reads.
- **Pre-write refusals & history custody:** Exact typed SQLite scalar row fingerprints and literal schema catalogs govern admission. Populated detached traces without a proved original conversation, `post_dispatch_promoted` voice calls, unresolved physical Git/worktree dependencies, and unsupported populated source portrait/review/prompt-mixin history refuse before any write. Imported `agents.history` files live under `agent_history/imports/<dest>/<source>`; passive `history.command` rows live in `mobile_consolidation_batches`.
- **Immutable holds & preservation:** `mobile_import_authority_holds` fences imported runs, chains, goals, wakes, progress, chat-starts, and workspace bindings with no hold-release API. Explicit `Discard` on validated imported checkpoints and eligible Goal `remove_payloads` preserve holds and receipts. Present-marker Notes startup offers disjoint paused candidates only (`import_review_required` banner) without activating sync. Canonical-copy replacement preserves unchanged installed builtin artwork and proven-empty default `agents.history` directories via authenticated SafetyCopy capture and direct-restored-generation observation.

## Alternatives considered

| Alternative | Reason rejected |
| --- | --- |
| Keep mobile databases and add more desktop relay features | Preserves split chat/workspace identities and a second engine that can drift from native hooks, permissions and runtime behavior. |
| Point the mobile engine at the desktop DB paths | Sharing rows does not share live controllers, pending decisions, mailboxes or cancellation; duplicate runtime ownership remains. |
| Move agent execution into a new headless daemon | Viewless execution and its native owners already exist. A new daemon would expand the task and duplicate established runtime behavior. |
| Make the character-grid terminal the primary phone UI | Does not provide adequate touch navigation, reading or explicit per-worker targeting for this use case. |
| Switch desktop active tabs to implement phone commands | Races with desktop input and can apply the wrong draft, settings or command target. |
| Persist and replay every disconnected command | Can repeat uncertain sends, approvals or tool effects. Reconciliation must preserve uncertainty instead. |
| Delete legacy mobile stores or leave them indefinitely active | Deletion loses user history; leaving a normal second write path preserves the rejected design. Verified consolidation and retained recovery copies resolve both. |

## Consequences

The implementation replaces the isolated mobile engine with served-host
lifecycle/attachment handling, a shared ownership registry, explicit-target
native seams, authenticated projections and command receipts, and recoverable
legacy consolidation. It does not replace the agent loop or invent a second
runtime state machine.

Durable mapping/receipt changes require the normal schema version increments,
executed SQL migrations, exact schema-catalog and backup/restore coverage.
Consolidation cannot claim atomicity across three independent DB owners; the
journal and startup fence govern partial progress.

The operator's app authentication continues to authorize phone control; VPN
access alone grants no app permissions. Existing local-file exclusions, project
instruction consent, capture/privacy policies and tool gates remain in force.
Server/child crashes remain normal durable recovery boundaries. UI snapshots,
timeouts and persisted run rows do not prove dispatch or external effects ended.

Release boundaries: phone control is scoped to single-host `--serve` mode;
native-Console phone attachment is Phase 2. Automated storage, runtime, API,
and served-browser UAT are qualified in software; physical iPhone/Android/VPN
sessions and live-provider runs remain outside automated qualification (see the
[qualification summary](../../Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md)).
