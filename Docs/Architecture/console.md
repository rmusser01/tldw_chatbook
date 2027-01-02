# The Console: live agent chat architecture

This document describes the Console (`chat` destination): the screen layout, the send lifecycle from composer to durable turn, approvals, run states, branching, compaction, and crash recovery. The Console is both the app's default first screen and the only surface that owns streaming provider traffic.

## Authoritative files

Bug reports ([ADR-358](../../backlog/decisions/358-bug-report-evidence-and-sharing.md))
consume retained Console evidence through `Utils/bug_report_capture.py`, without
initializing a Console or loading a whole Trace snapshot. The bounded repository
`read_report_event_tail()` respects attached lineage and inherited fences;
`CharactersRAGDB.get_report_trajectory_tail()` and
`AgentRunsDB.get_report_event_tail()` return metadata only. At most 1,500 source
candidates become 500 exported facts, preserving each source's causal order and
disclosing unknown cross-source chronology.

Optional fields use `ConsoleTraceNativeReader.read_report_tool_fields()` and
`project_semantic_revision_trace_tool_fields()` with immutable source ownership,
policy and masks. Unsupported, purged, oversized or unverifiable tool bodies stay
unavailable. No image/attachment/provider-exchange reconstruction is needed.
Current local session/workspace selection is frozen; imported shared Trace views
provide no automatic local Console evidence. App-wide logs remain a separate,
explicitly labelled source. Report content receives diagnostic redaction again,
including when source capture had PII redaction off.

| Layer | File | Key symbols |
| --- | --- | --- |
| Screen (view) | `UI/Screens/chat_screen.py` | `ChatScreen`, `compose_content()`, `_build_console_center()`, the 0.2 s transcript sync timer |
| Runtime holder | `Chat/console_runtime.py` | `ConsoleRuntime` — app-owned, idempotent `ensure_*` factories for store/controller/bridge/hooks; outlives every `ChatScreen`; per-session `_staged_evidence` map with shared revision/identity release fence |
| Received input/admission | `Chat/console_received_intent.py`, `console_received_turn.py`, `console_received_dispatch.py` | Detached input revisions, atomic session claim/promotion, runtime-owned received Send task |
| Checked configuration | `Chat/console_configuration_capture.py`, `console_configuration_preparation.py` | Current source-owned configuration capture and finite checked preparation before claim promotion |
| Config scheduling | `UI/Console_Modules/config_sync.py`, `console_spend_projection.py`, `Canvas/config_policy.py` | `prepare_console_presentation_sync()`, `run_coalesced_control_bar_sync()`, `ConsoleReadinessConfigProjection`, `_poll_runtime_canvas_enabled()`, `_watch_runtime_canvas_policy()` |
| Finite native work | `Chat/console_preparation_reads.py`, `console_native_commit.py` | Exact callback/handle custody through cancellation, retained save outcomes and terminal settlement |
| Controller (turn orchestration) | `Chat/console_chat_controller.py` | `ConsoleChatController`: `submit_draft()`, `_run_agent_reply()`, `retry_message()`, `request_mcp_approvals()`, `_set_run_state()` |
| Data models | `Chat/console_chat_models.py` | `ConsoleMessageRole`, `ConsoleRunStatus`, `ConsoleRunState`, `ConsoleChatMessage`, `ConsoleVariantSet`, `ConsoleDispatchRecoveryState` |
| Store (state + persistence) | `Chat/console_chat_store.py` | `ConsoleChatStore`, `ConsoleChatSession`, `append_message()`, `append_stream_chunk()`, `persist_message_if_needed()` |
| Agent bridge | `Chat/console_agent_bridge.py` | `ConsoleAgentBridge.run_reply()`, the `_StreamingModelAdapter`, fleet coordination, tool marker projection |
| Persistence service | `Chat/chat_persistence_service.py` | `ChatPersistenceService.commit_durable_turn()` — the durable turn boundary |
| Transcript grouping | `Chat/console_turn_grouping.py` | `group_console_transcript_messages()`, `ConsoleAssistantTurn` |
| Compaction | `Chat/console_context_compaction.py`, `console_context_policy.py`, `console_context_repository.py` | `CompactionPlan`, `ResolvedConsoleContextPolicy`, memory records |
| Session tool overrides & Inspector | `Chat/console_chat_models.py`, `Chat/console_tool_overrides.py`, `console_tool_override_store.py`, `console_tool_override_persistence.py`, `console_tool_inventory.py`, `DB/console_tool_overrides.py`, `UI/Console_Modules/tools_inspector.py`, `tools_inspector_wiring.py`, `Widgets/Console/console_tools_inspector_section.py`, `console_tool_details_modal.py` | `ConsoleSessionToolOverrides`, `ConsoleToolInventorySnapshot`, `ConsoleToolsInspectorController`, `ConsoleToolsInspectorSection`, `ConsoleToolDetailsModal` |
| Conversation Outputs | `Chat/console_outputs.py`, `Chat/console_outputs_reader.py`, `DB/conversation_output_queries.py`, `UI/Console_Modules/outputs_section.py` | `OutputEntry`, `outputs_section_state()`, `OutputsRequest`, `OutputsSources`, `read_outputs()`, `sync()`, `request_refresh()` |

Supporting modules: `console_chat_fork.py` (fork/branch), `console_prompt_queue_coordinator.py` (bounded prompt queue, ADR-098), `console_queued_dispatch.py` (sends the queue's named entries to their agents, waits for slots, and settles unfinished launches, ADR-137), `console_fleet_wake.py`, `console_queued_private.py` (a Temporary Chat's queued runs, which stay in memory), `UI/Console_Modules/prompt_queue.py` with `Widgets/Console/console_queue_agent_modal.py` (the queue strip, and the list that gives a draft or a waiting prompt to Main or a named agent; the draft's choice is kept on its session), `console_interrupt_rounds.py`, `console_dispatch_checkpoint.py` (crash recovery).

Frozen automatic Library preparation is delegated to `Chat/console_library_preparation.py` through the controller's unchanged entry point. Controller and runtime retain ownership of preparation transitions, timeout configuration and recovery.

Character presentation uses `UI/Console_Modules/character_context.py`. Stock active displays carry the original current-owner closure through the one-second run scope check into the same finite inner batch as idle display; direct/custom actions retain fresh no-argument dispatch. A stock display whose previous exact scope fingerprint names a different open conversation can skip the preliminary change-detection read: the existing stock reader selector must qualify first, and the unchanged refresh still validates fresh pair/groups/pair metadata and current ownership before publication. Otherwise a stock display check (active or idle) decides and reloads in that one finite inner batch (`_check_recent_batch`, TASK-33620.15.6): the batch ends after its first fresh pair when that still matches the displayed fingerprint, and otherwise loads and fence-reads as a refresh does, so a changed check opens one handle (one ADR-125 helper process) instead of two. Nothing publishes until the callback retires; a reload (or its load error) then advances the generation as `_begin` would and publishes once, with no intermediate Refreshing state. As in the original batch, an owner that moved on or a qualified body that changed during the read gets no publication, and a scope that moved during the load is reloaded by the original refresh. An unchanged check makes no more UI-loop handoffs than the original probe: one on-loop midpoint inside its pair, then the ambient scope confirmed on the loop after retirement, with no reader owner check. A check whose display shows a settled fingerprint (TASK-35961) qualifies on the loop only what runs there: the display entry's own checks, the two identity readers its selection calls (`_settled_character_refresh_readers`), `_await_database_work`, which then receives its finite callback on the loop, and, in the midpoint of each pair of its first scope read (every attempt), the readers that midpoint calls (`require_loop_readers`); the worker qualifies every reader before and after each read, as before, and a reader changed after the selection is refused there before anything is read (no handle opens) and the check takes the original route. Its UI-loop CPU is then no more than the original probe route's. For a display owner that is still current, a first read that did not settle, or a callback that failed (in that read or after it), is handed to the caller as the probe's outcome (`_CharacterScopeProbed`): the caller takes the original route's branch for it without probing the scope again on a handle of its own (TASK-35961). An unchanged read whose ambient scope or displayed fingerprint changed by its retirement, or a refresh dispatch customized during it, takes the original probe-then-refresh route; an owner that moved on gets nothing, as after the original probe. Every outcome that neither finds the scope unchanged nor publishes a reload drops the last-successful-refresh marker, a cancellation or a raised error included, as the original route's `refresh()` did on entry, so the idle two-second memo never serves a list the check did not reload. Forced/direct and custom routes keep their original change detection. The existing two-second display memo, invalidation, source checks and physical callback retirement remain separate contracts (ADR126/230).

Living character portraits reuse the disposable `CharacterExpressionAvatar` in the
Character rail. `UI/Console_Modules/character.py` resolves local performance
attachments off-thread on activation/source/invalidation changes; immutable spec
identity includes profile and attachment revision/tombstone/absence. Visible frames
read only the current owned speech snapshot, never streaming text or SQLite. Blink
and blinking obey existing motion preferences. Whole-portrait translation is
disabled by the zero idle-offset token (TASK-36699). Source/profile/
session/renderer changes fence old preparation; unchanged forced refresh preserves
the mounted animation. Live emote feed consumption is serialized independently of
ordinary source requests, preserving each explicit beat. Cheap actor/session/manual/
motion facts are checked before painting without copying the transcript. See
[portrait ownership and preparation](./character-chat.md#local-portrait-performance-attachments).

Console skill discovery (`UI/Console_Modules/skill.py`) prepares cold trust with its existing App worker, then recaptures the current stock source before reading context. The original decorated `SkillsScopeService.get_context(mode="local")` runs through `run_preparation_read`, including local-content admission, policy enforcement and catalog/trust checks. Runtime preparation-read tracking retains the physical call through cancellation and shutdown; source and view attachment checks gate publication afterward. Custom context, catalog, policy, disabled-builtins and trust-status callbacks retain the direct path. This changes scheduling only: no catalog cache, permission verdict reuse, or display proof is used as execution authority (ADR-126/230/231; TASK-35590).

The `/skill-cost` command projects the latest owned request-accounting sample and observed skill uses into a read-only modal. TASK-38931 keeps a bounded, content-free accumulator on the live chat session and checks incarnation, conversation binding revision and workspace at publication. Manual accepted handoffs count once per skill per turn. Admitted skill children with matching prepared input report an estimated rendered-text size separately from the parent's input total. The report works independently of trace capture. Temporary chats do not collect these observations. The command reuses scoped skill catalog discovery and discards its results when the originating chat is no longer current (ADR-230).

Cold context and cost estimates share tokenizer preparation with `ConsoleReadinessConfigProjection` (TASK-35591). The selected stock model/provider's original custom-tokenizer manager admission and encoding load run as finite, runtime-observed preparation reads, outside the config operation. Display estimates remain unavailable until their own request completes; model, manager, mapping, source and view changes invalidate readiness. Recorded provider usage still supplies Current spend while preparation is unavailable, provided every contributing history row has usage; mixed estimated history stays unavailable rather than reporting a partial total. Fingerprint, cache-break and Next-send estimates wait for readiness, and readiness participates in the settled display-cache key. The original token arithmetic and live action counters are unchanged. Custom callbacks and heuristic custom-tokenizer directory selection retain their direct path; this optimization covers cold stock backends and exact custom mappings, not long-text counting CPU or arbitrary extension callbacks. Backend loading errors remain unavailable and retry on the existing bounded display cadence.


Console attention event callbacks use `ConsoleRuntime.request_console_attention_refresh` (TASK-35592). Stock file-backed unseen-mark queries are coalesced through finite runtime preparation reads with operation-owned connections. Existing read revisions invalidate results after newer refreshes or exact receipt acknowledgements; source, store, runtime and disposal checks gate publication. Visibility, receipt-outcome classification, notifications and projection still run on the caller loop. Explicit `recompute_console_attention` and custom readers retain their synchronous contract; no durable mark or permission cache is added.

The app-owned `deferred_launch_wake` task reads the selected profile's
existing AgentRuns database through a finite worker. After the worker
returns, delivery checks the current source, quit state, and automatic-wake
switch before constructing a runtime. The existing durable recovery audit
still precedes hydration and delivery. Cancelling startup waits for the
admitted read to close. See [ADR-135](../../backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md).

Ordinary resume prepares the original active-workspace registry read after successful FULL sync and before restoring runtime answerability (TASK-35593). `prepare_console_workspace_reconciliation` supplies a single-use result to the original synchronous reconciler in that resume stack. Native admission, current registry generation, source/session/view checks and physical retirement remain intact; workspace repair and subsequent resume actions retain their order. Explicit saved-chat resume and custom callbacks keep their original routes. The prepared result is discarded at the end of the stack and is not a reusable display or authority cache.

FULL synchronization awaits the existing stock `ConsoleReadinessConfigProjection.warm()` before synchronous rail/control presentation (TASK-35594). This avoids entering native config admission on the UI thread when the display projection expires. The await is outside the workspace build scope and config operation; source/session ownership is checked by the existing projection, and the screen rechecks its attach visit and maintenance state before rendering. Refusal retains whole-FULL replay without declaring attach complete. An ordinary FULL keeps its refusal backoff through the checked projection and rail phases and resets it after both render. A refusal that only met a config or storage lock another thread held at that moment does not grow the backoff: its replay waits the fixed 0.2 s (TASK-48721). Direct controls, the active poll, and forced settlement retain their own retry behavior. Direct/custom presentation keeps its original fallback, live actions keep their checks, and cancellation retains the finite native read until physical retirement. No display lifetime is extended and general narrow polling remains Proposed (ADR-231). A queued readiness refresh keeps its entry-time session lookup inside the same cold/refusal cleanup boundary as the native read. If that session closes before worker entry, the worker publishes nothing and settles pending waiters. A refresh that fails or is refused (its read or default handoff raises, or the owner, source, runtime or pricing sources moved) schedules the existing coalesced control-bar retry, so a lone sync deferred on a cold display still converges. The retry waits 0.2 s and doubles that wait for each consecutive failure on the same owner, up to 5 s. A successful read or an owner change resets the wait. A projection keeps one pending retry, whoever started the failed read, and each new failure replaces it. A successful refresh with nothing changed publishes and schedules nothing. Cancellation, a closing screen and a disposed runtime also schedule nothing (TASK-38649). Cancellation still retains an issued finite read until physical retirement.


A stock context-presentation read registers its finite SQLite handle with both the controller and its bound runtime. Once Close fences the session, presentation refuses new reads for that session. Close waits for already-issued reads to retire before removing the tab. Close drains the controller's own read set for the session as well as the runtime's, so a controller-owned read the runtime never observed also retires first. That drain covers the session's reads and every app-scoped read (`session_id=None`), the same set `finalize_session_close` checks. Close runs it twice: early, so a cancelled issuing task can still settle before Close decides whether to release its fences, and again just before finalize, with no await in between. The second drain catches reads that started while Close waited for its hooks, such as the app-scoped Console browser read, which no session fence refuses. The prompt mix-in snapshot and attempt-snapshot reads register with the controller only. They also refuse to start once Close has fenced the session (TASK-42342).

Console/Canvas configuration scheduling follows [ADR-121's staged handoff](../../backlog/decisions/121-local-versioned-canvas-artifacts-and-browser-sandbox.md#staged-console-handoff-opportunity-2026-11-07-before-successor-implementation). Canonical Canvas background polls may decline either native config lock or a qualified temporary UI handoff; a declined poll is unavailable, never an enabled or restart-disable verdict. `config_sync` records owed CORE work inactive until the original stock off-loop warm stage, then carries the exact current successful receipt through physical read retirement into one guarded callback attempt. Identity joins only its actual issued publication, including `changed=False`. Warm failure, source/visit loss, cancellation, maintenance, visibility/view loss or a dropped replay retire the handoff; it also ends after that attempt while ordinary replay may remain owed. The coalesced callback lives in `config_sync.run_coalesced_control_bar_sync`; the whole watcher lives in `Canvas.config_policy._watch_runtime_canvas_policy`, reached through the runtime's live namespace delegate. Original CORE/draft/workspace ordering, 0.2/0.25 s cadences, effect-time checks, restart latch, custom-reader fallback and physical native-read custody remain intact. Physical presentation latency is qualified separately.

Stock capacity and history preflights use `Chat/console_tool_surface_preview.py::owned_preflight_tool_surface` to prepare the light-surface permission-switch read through the existing finite preparation owner. Branch selection and schema planning remain on the caller loop; only the current pass's boolean crosses the worker boundary. Source, session, callback and shutdown checks gate consumption, and cancellation waits for physical retirement. Direct synchronous previews and custom callbacks retain their existing route. The result is an estimate, not execution authority; dispatch and tool invocation retain their own fresh gates (ADR-230; TASK-34601.1). A preview whose last real read is still provably current answers on the loop without the hop: the same permission store and installed identity, the admission epoch unmoved, and the store file at the stamp taken before that read, which was settled then, while the service's producers are admitted and no in-process state would refuse a real read (`console_run_start_tools.proven_preview_switch`, `raw_participants.refused_in_process`, the file-stamp proof of TASK-33620.15.38's catalog anchor; ADR-230 amendment, TASK-33620.15.52).

Finite preparation callbacks temporarily use at most1ms interpreter thread handoffs to reduce scheduling convoys across fresh native reads (TASK-34406.11, ADR230). The existing bookkeeping lock counts overlapping physical callbacks; last exit restores the prior value if still owned. Lower prior or later different external settings remain. This affects interpreter scheduling only: original source, permission, native ownership and cancellation checks are unchanged.

Console presentation avoids an unused leading inspector/rail build before the
control pass (TASK-35610). Controls supply their freshly built inspector to the
existing rail projection; hidden inspector updates and the fresh post-await FULL
projection remain. Conversation appearance display caching records the last
successfully queried IDs, including absent rows, under its existing short TTL
and service identity. New IDs, expiry and writes require another original read;
failed reads do not renew the cache. Deleted appearances are removed on successful
refresh. These are disposable icon/color values, never storage or action authority.

An inspector build shares provider/config derivation through the existing synchronous
memo, discarded when that build ends (TASK-35612). A subsequent build, including
FULL's post-await projection, starts fresh. Checked-display coordinator contention
requests the existing repaint retry without entering its body or a nested metadata
fallback. A qualified expired display also defers to the existing finite checked
refresh, even when that direct call started the refresh (TASK-35646). The original
coalesced retry renders only after a fresh check; refused worker submission stays
retryable. Unknown/custom and unscoped callers retain their native route. If such
an entry later refuses display, retry waits for physical retirement and cleanup
errors still propagate. No source, pause, ownership, lifetime or action fence is
relaxed.

Independent provider-label and readiness builds also open that existing synchronous
scope (TASK-35613). Each loads current config once, reuses an enclosing scope when
present, and drops the memo on return or failure. The next independent call reads
again; config path posture checks and native action admission remain unchanged.

The transcript memory banner shares the controls' existing disposable context
inputs for qualified stock readers (TASK-35679). Cold preparation hides only
the banner while message painting continues. Effective-memory publication joins
the transcript tick gate, so a finite read can repaint an otherwise unchanged
transcript. The memo key retains reader binding/code/default identities, refusing
custom results after a stock reader is restored. Custom callbacks keep their
original synchronous post-gate path and call cadence. Branch-memory validation,
finite native retirement, freshness deadlines and live action reads are unchanged.

Attach/resume reconciliation launches from a synchronous after-refresh callback
into the finite `console-attach-reconciliation` view worker (TASK-35614).
Textual awaits async after-refresh callbacks inside the screen message pump;
holding that pump through native preparation prevented even draft typing.
The launcher deduplicates without cancelling an older visit's physical read.
Existing visit fences, bounded retries, runtime answerability and original
native-read retirement remain in the reconciler. The group participates in the
same exact-worker capture and view/App shutdown drain as other finite workers.
Typing remains session-owned while the reconciliation awaits; Send retains its
existing Preparing, fresh configuration and admission checks.
The resume-triggered hook indicator refresh is scheduled after reconciliation,
avoiding a duplicate read/repaint during the FULL await. Session-change and Send
refreshes remain independent. A failed attach can retain the previous indicator
count until reconciliation or explicit Hooks/Send refresh; permission checks still
read fresh state on the action path.

Explicit return acknowledgement (TASK-35615) captures its original current
unread token before deciding whether it needs an acknowledgement-only FULL pass.
An absent visit, refused read or absent token needs no acknowledgement; ordinary
attachment reconciliation still owns FULL. A real unread token retains the
existing FULL, after-paint scheduling, current-owner checks and compare-and-clear.
This avoids queuing a second FULL behind attachment for unsaved/already-read chats.

Bounded sidebar sections defer geometry retries while their owning screen is below
the top screen, waking through that owner's layout-refresh signal (TASK-40728).
Textual's `Screen.is_current` includes background screens, so this scheduling seam
uses identity with `app.screen`; background visibility alone does not establish
fresh layout. Foreground reconciliation and unmount cleanup retain their existing paths.
They wait the same way while updates are held (`App.batch_update`, TASK-47241):
Textual then runs after-refresh callbacks at idle without any layout, so an immediate
retry repeated forever. Textual also lays nothing out when a hold ends; the retry runs
after whatever next refreshes the screen. A waiting section stays scheduled, and the
right rail's outer pass follows its sections, so the rail waits for the same layout
(`ConsoleBoundedSection.reconcile_waits_for_layout`, TASK-55037). It also waits after
showing or hiding its own fold hint: until that is laid out, the old geometry asks for
the opposite when content is one row taller than the body. `layout_follows_refresh`
answers for both whether the next refresh lays the screen out. So whoever ends a hold
must refresh the screen; a bare `batch_update()` around a change to a rail section's
height leaves the rail stale until something else does.
`Tests/ProductionApp/test_hidden_host_routes.py --run-slow` enters every route while
updates are held, tries four terminal sizes, and fails if one callback of one widget
is asked for more than 100 times on entry, at any of them, or across the 10 s total
(ADR-385 rule 3). Its docstring lists what it cannot see.

CSS application retains upstream Textual style resolution. A bounded 1024-entry
candidate LRU uses live subject/ancestor names and the parsed rules-map identity;
it retains no widgets or resolved styles. Dynamic pseudo-classes, sibling order,
theme changes and virtual component styles still pass through upstream matching.
The static filter (TASK-35611) requires all known type/class/id names in each
selector alternative, separating its final subject compound from ancestor names.
Types follow Textual's CSS inheritance, including its opt-out. A rule is rejected
only if every comma alternative is impossible. Presence alone never establishes
a match: upstream still checks compound co-location and child/descendant order.
At the stylesheet matcher seam, a false final pseudo-state is rejected using
Textual's live `Selector.check(subject)` before its ancestor scan (TASK-35613).
Candidates remain present for refresh-flag computation; successful prechecks still
delegate the full match. No pseudo-state result is cached, and DOM query matching
is unchanged. Upstream-comparison tests restore both application and matcher seams.
Composer Send/Stop class changes use Textual's native `update_classes` batch,
avoiding intermediate style refreshes while preserving unrelated classes and the
final disabled, tooltip, queue and setup states (TASK-35614).

## Screen layout

Activation focus restoration checks the focused control and its ancestors, not only its logical pane. A visible collapsed Inspector handle remains the keyboard target while its full rail is hidden (`ChatScreen._restore_console_workbench_focus`, TASK-40758).

Top-to-bottom inside `#console-shell`: a `DestinationHeader` with speech controls; hidden legacy compat statics kept for contract tests; a dispatch-recovery callout; the dense `ConsoleControlBar`; then the main grid — left `ConsoleRailHandle` → `ConsoleLeftRail` (3fr) → center column (13fr, hosting either the transcript region or the embedded terminal workspace) → `ConsoleInspectorRail` (4fr) → right handle. Below the grid: status chips (position from `[console] status_chips_position`), staged evidence strip, dispatch-recovery region, prompt-queue region, the `ConsoleComposerBar`, command popup, and setup modal.

Multiple chats are store-level `ConsoleChatSession`s, one per tab on the session surface's tab strip. Sessions bind to workspaces via `session.workspace_id` (default the global workspace). The full Console refresh reconciles controls, transcript and background-run activity every 0.2 s while a run is live. A separate 0.1 s tick checks for new reply text in the active chat, so slow control configuration reads and retries cannot hold the answer behind them. Session switches call `UI/Console_Modules/session.py::_bind_composer_to_active_session()` before the first await: they save the outgoing draft, load the selected chat's draft, and update the active-tab highlight and title immediately. The shared tab/switcher activation path also focuses the composer before awaiting; background switches preserve keyboard focus.

New FULL presentation passes defer while `ChatScreen.on_screen_suspend` marks
the view suspended. An already admitted refresh retains its original checks and
retirement; subsequent requests keep `_console_sync_requested` and any whole-sync
coalesced replay pending. The existing attachment reconciliation and coalescer
consume that work on real resume using the latest store state. This is a
presentation boundary: app-owned turns, approvals, detached supervision and native
shutdown retain their existing owners (`_sync_native_console_chat_ui`,
`_run_coalesced_control_bar_sync`, and `on_screen_resume`).

`ConsoleSessionController._sync_console_session_draft` treats an already closed
outgoing owner's optional snapshot as absent and continues binding the active
chat. Current-active snapshot reads retain their failure behavior; surviving
resident revisions and typed suffixes retain their original reconciliation.
Exact visible handoff consumption delegates to the existing
`composer_run_controls.consume_visible_agent_handoff`, preserving the original
incarnation, revision, generation, edit-serial and segment checks.

Character-picker creation and character/persona Start Chat handoffs align the
workspace registry with the selected conversation through
`ConsoleWorkspaceController._set_active_workspace_for_console_session` before
publishing the activated chat (TASK-37620). A newly created global chat therefore
selects Default; a repurposed pristine tab keeps its existing workspace. This
prevents model-picker Apply/Cancel from resuming into the previous workspace's
chat. Resume reconciliation still honors genuine cross-screen workspace changes.

`ConsoleTranscript.refresh_messages()` keeps its awaited row reconciliation inside
the existing refresh lock and Textual's `App.batch_update()` (TASK-37145). Native
remove-before-mount teardown can span several repaint opportunities; the batch
retains the last committed compositor frame until the replacement can commit.
This closes TASK-33620.5's documented acknowledgement-to-echo residue without
changing the synthetic acknowledgement or exact store echo identities. The batch
unwinds on caller cancellation; TASK-34982's `finish_removal` still lets started
native removal finish independently. Row reuse, ordering and attachment checks
retain their existing owners. The held-Unmount regression in
`Tests/UI/test_console_transcript_ack_repaint.py` observes committed headless
compositor frames and repaint resumption after interval cancellation; it makes
no terminal-write or natural elapsed-blank-time claim. Runtime/store authority
remains under ADR-336 and accepted ADR-230; general polling is unchanged.

Project-instruction authority callbacks run directly when already on Textual's owning thread; worker callbacks use `call_from_thread` synchronously. A dispatch confirmation that never becomes answerable is cancelled after its finite notice deadline, preserving the chat's project-instruction preference. Once-mounted decisions retain the existing detached-view pause contract. Unsent-turn Restore/Discard releases only the exact refused turn's paused preparation -- a Library (retrieval) pause, or the destination/persistence pause a card Retry or Send once re-paused into (`SHELF_RELEASABLE_PAUSES`, TASK-33621.20) -- keeping the composer's current draft; newer preparations and authored input remain owned by their own flows. While the turn's transcript card is acting on it, the shelf does not offer it; teardown discards without releasing, because close and shutdown abandon every live preparation. Refusal and unexpected settlement diagnostics record status/error categories without draft, instruction, provider-error or endpoint bodies.

Workspace project guidance (ADR-241) uses the owning run's admitted roots and
final advertised readers. It prompts exploration for natural project questions
without scanning folders on attachment or changing Library settings. Initial and
retry dispatch retain their owning session's file aliases and Library scope when
another tab becomes visible, in both native and fenced tool protocols.

Console evidence formatting permits authorized file evidence alongside Library
references. Greetings, small talk, thanks and acknowledgements need no evidence,
source searches, citations or missing-file notices. Mixed requests handle the
conversational part normally and ground the source-dependent part. Retrieved
snippets must support the actual question; empty results describe only the
scope searched and do not establish that no relevant files exist.
File claims name their paths; `[S#]` labels refer only to the supplied
Library bundle. A mixed answer can omit Library labels when it uses no Library
evidence: canonical Console citation repair does not manufacture attribution.
Unknown and malformed labels still require repair. Dedicated Library answers and
generic local capture retain their stricter supplied-evidence/marker defaults.
Saved Never/Automatic and Blocked/Allowed values, manual staging, evidence capture
identity, and conversation/workspace scope intersection retain ADR-079 semantics.
This guidance release implements no project index; the optional folder-bound
cache described by ADR-241 requires separate implementation and qualification.
The [guidance qualification receipts](../superpowers/qa/2026-10-20-workspace-project-context/guidance/README.md)
record actual model/tool outcomes, saved policies and full Console snapshots,
including platform and harness limits.

Saved-conversation hydration holds the session controller's reentrant activation
window in the shared resume operation used by the rail, Library handoff and Ctrl+K
switcher. Enter and Send visibly refuse during that window, preserving the draft
until activation settles (TASK-35310).

Native Console view-refresh workers receive async callables through Textual's
existing worker API. Creating the coroutine before worker entry can abandon it
when work is refused, replaced or cancelled before starting. Controller proxy
callbacks retain late lookup and the original completion result through their
existing async wiring forwarder. This applies to view refresh; accepted turns
retain their separate app-owned lifetime (ADR-094). See the
[allocation and worker regression evidence](../superpowers/qa/2026-11-05-console-sync-coroutine-warning/README.md).

## Send lifecycle (dataflow)

Runtime staging belongs to an exact session. `_on_active_session_changed`
synchronously adopts any cold None-keyed launch at the first actual non-None
activation, before controller/project/review observers; an existing keyed state
wins and retires the unowned cold state. Reads never assign ownership and
adoption preserves the shared revision. Captured acceptance records a display-only
`evidence_source_count` on the exact assistant before both evidence leases release.
`console_sent_source_count` retains its compatibility name: repair-contract
ordinals supply the captured count; the existing prompted estimate is the fallback.
Reply and Run receipts say **attached**, including postacceptance refusal. This
count proves neither source authorization nor physical provider contact; the
gateway's actual outcome owner remains the sole yes/no/unknown contact projection.
Retry and both restore paths clear only this ephemeral count; durable canonical
citation payloads and recorded retrieval-link criteria keep their own owners.
A subsequent admission clears only that session's receipt.

Attach, release and session switch project current state through the runtime view
hook; display failures cannot cost a turn its captured evidence. Immediately after
normal `finalize_session_close(ticket)` return, runtime retires only that exact
session's staged state, before release fences and cancellation redelivery. A None
return may mean the last session successfully closed. Voice timeout, stale close
revision or unfinished native/preparation work cannot discard staging. Activation
pruning remains defensive cleanup. View attachment alone does not prove that an
Inspect viewport is mounted; the dropped-swap replay remains TASK-33620.7.2.

1. The stock composer enters `UI/Console_Modules/composer_run_controls.py::_dispatch_console_draft_send`. `wiring.receive_console_visible_intent` captures detached selection and authored input revisions, then calls `ConsoleRuntime.accept_received_intent`, which claims the existing per-session slot before checked configuration preparation. While Guardian is on, this route declines and the ordinary `prompt_queue.py::dispatch` takes the send, because the Guardian check runs there (ADR-204 contract 4, TASK-51749). Receipt grants no execution or durable acceptance. The view can show Preparing while the runtime owns the task; repeated presses cannot acquire a second claim.
2. The runtime checks the captured store/session/incarnation/binding and draft, attachment, prefill and settings revisions. Checked preparation then promotes that exact claim atomically into the existing controller submission, with no release/reacquire gap. `submit_draft` fences shutdown/capture-quiescence, registers the submit task, and appends an optimistic user echo with `persist=False`; a blocked send leaves no durable row. Custom/legacy complete-request entry retains its original fallback and callback affinity.

   During checked preparation, tool and persona policy resolve in an earlier finite read. The Workspace database operation for project bindings ends before RAG profile and skill trust capture so those sources can acquire their own storage admission. The finite preparation read still owns retirement of any database handles it opens.
3. If the origin is manual, the controller fires the `UserPromptSubmit` hook (see [console-run-hooks.md](./console-run-hooks.md)). A blocking hook refuses the send (run state `BLOCKED`, hook-origin SYSTEM row); captured stdout becomes a persisted hook-context row.
4. On proceed, the store persists the echo (creating the durable conversation), appends the hook context row, and appends an empty assistant placeholder.
5. Turn acceptance notifies the prompt queue coordinator, arms the one-shot `Stop` hook, and clears the composer.
6. `_run_agent_reply` freezes workspace/scratch/project state, composes the tool registry and review hooks, and executes `bridge.run_reply(...)` on a worker thread via `asyncio.to_thread`.
7. The bridge builds an `AgentService` with `review_tool_calls`, `guard_tool_calls` (hooks), `post_tool_call`, and an `on_step` callback. The agent loop calls the bridge's streaming adapter per model round; text deltas stream straight into the store from the worker thread; tool executions surface as TOOL markers via `on_step`.
8. **Approvals**: before dispatch the review hook collects pending calls and makes one `request_mcp_approvals` round trip — it mints a round id, mounts a `ChatApprovalCard` on the UI thread (or parks it for background sessions), and polls the event. Unanswered keys fail closed to deny/timeout so audit rows never claim a human Deny. Despite the "mcp" name, builtin tools use the same path.
9. Turn terminal: the controller maps the agent outcome (`RUN_DONE`/`RUN_CANCELLED`/`RUN_ERROR`/`RUN_STUCK`) to final content and stamps the run state — which discards pending-approval flags, retries deferred wakes, fires the armed `Stop` hook, and schedules micro-compaction on a fresh COMPLETED transition.
10. Persistence: the store flushes terminal content/thinking/usage through `ChatPersistenceService.commit_durable_turn` — the sole outer `BEGIN IMMEDIATE` that creates the conversation, library policy, and context policy atomically, returning a dispatch checkpoint. The finite native owner retains the original callback, physical handle and actual save outcome through repeated cancellation; shutdown drains issued work before creator close. A canceled accepted save settles through its retained terminal/recovery owner, without replaying an uncertain write.
11. Transcript render: `group_console_transcript_messages` folds each ASSISTANT message with its immediately following agent-owned TOOL markers into a `ConsoleAssistantTurn`; user-owned markers stay standalone and close the pending turn.

A completed provider outcome recovered after shutdown finalizes on the original
stream task so citation selection retains its owner; shutdown cancels any remaining
citation repair without sending another request. Explicit user Stop and unfinished
streams keep their stopped outcomes. The existing maintenance owner retains the
provider wrapper and observes its eventual exception even after the submit and its
per-session lookup have retired (TASK-35311).

Streaming details, transforms (skills → chat dictionaries → world info), swipes/branching, and the non-agent plain path are covered in [chat-pipeline.md](./chat-pipeline.md).

### Reading Console send diagnostics

Follow one `attempt_id` across `console_send_stage` events. If the visible
action ends before handoff, for example because admission refused the
draft, `ui_action` reports `not_dispatched`.

When Enter or Send hands a draft to the native runtime, `ui_dispatch` and
`ui_action` close with `preparing`. If the runtime then requests hook
consent, the **preparation** phase reports `awaiting_review`, followed by
`resumed` on approval before permissions are checked again. On the legacy
path, the **UI** phases themselves can close with `awaiting_review` and
`hook_review_continuation` reports the result.

A continuous 10 seconds of preparation schedules one `pending` event. The
timer pauses for review and starts fresh on resume. It never cancels the
send. As with other stages, `duration_ms` measures elapsed time since the
attempt started, including any review time.

Before `controller_submit`, look for `cancelled`, `refused`, `failed` or
`queued` to explain why this attempt did not reach the provider. Once
`controller_submit` starts, it owns the outcome. `provider_entry` records
the start of provider work.

For a visible chat, subtract the `duration_ms` of `reply_stored` from
`transcript_published` on the same attempt to measure the time from first
nonempty assistant content in the store to publication by the transcript
surface. Each stage is emitted at most once. Publication can follow controller
completion. It confirms a reconciled transcript, not terminal rendering or
visibility above the scroll fold. Switching away can leave the pair incomplete.

## First-send onboarding persistence (ADR-285)

A successful manual parent updates the app's onboarding flag immediately. The
runtime retains the original intake config identity and app/controller/store
objects for one deferred native one-key save. Received and mounted capture,
direct submission, every queued/claimed prompt, original ordinary trees, and
the original admitted RawCLI/Undo pending members block that save until their
source lifetimes return. RawCLI fences trusted raw classification before draft
transfer and independently before native generation capture; other command
routes keep their existing parsing. RawCLI/Undo pending membership carries
the same metadata count through physical/required/host cleanup and canonical
finish return, then wakes the save after original root/claim settlement. Lost
original pending membership conservatively retains the count. Election shares a metadata
lock with capture; asynchronous intake waits before capture and synchronous
intake refuses before input transfer during the actual write. The native config
transaction rechecks those original identities under its own lock.

A parent can return while children or hooks survive. The same tree retains its
source through native callbacks, canonical settlement, execution and DB scope
unwind; uncertain close retains protection. Disposal drains the save before
storage close. No Stop-specific generation exception or full-config snapshot is
used. External source changes remain strict refusals. A crash before deferred
persistence can show onboarding again on the next launch.

## Direct-user native RawCLI (ADR-094/285)

`UI/Console_Modules/raw_cli.py` attaches to the original Runtime's private
`console_raw_cli_custody` source. Before scratch allocation and the existing
nonexclusive Textual worker, it reserves one manual non-child OPAQUE owner and
one tool operation. Original app, store, session incarnation/binding, profile,
DB and selected folder or leased scratch stay pinned; source loss refuses and
banks the original draft rather than selecting a replacement. The existing
persistence gate still refuses temporary chats, and only the real local_command
row binds the owner. Required terminal settlement uses native write success or
exact original row/status/canonical-step readback. False and a prior terminal
status alone are insufficient; no retry or write replay is introduced.

The existing executor joins its actual admission/queue-relay threads for
qualified native calls. Model and Task7 callers hand off their exact original
catalog/provider/runtime and already-reserved operation, adding no owner or
charge. Standalone calls keep bounded helper waits and report missing proof.
Host custody ends at actual synchronous acceptance or source-validated discard,
and the original source/storage scopes and scratch lease remain live through
actual operation.finish return. Storage scopes then exit, followed by scratch
release and root/activity settlement. Cancellation before worker entry seals an original
start fence; wrapper cancellation alone cannot retire a callback that started.
Disposal seals new admission and drains original callbacks before storage close.
Unknown physical cleanup or required-write outcome can retain the worker,
original storage/scratch and OPAQUE protection indefinitely. Raw shell remains
an unsafe host-user command facility; containment is not a security sandbox.

## Confirmed historical Undo (ADR-084/089/285)

`Workspaces/change_revert_ownership.py` binds the original Runtime/bridge/provider
to Review single-file/Undo All and the Console turn card. Their actual positive
modal callback confirms only captured rows, paths and fingerprints. Finite native
preflight retires before human wait. Each confirmed batch obtains one complete
OPAQUE manual nonchild tool operation before its original worker is enqueued;
`run_preparation_read` supplies only the source/DB/capacity admission hop. Source
loss, native conflicts or changed rows/files refuse without selecting replacements.
Direct app-owned provider mutation requires that same active confirmed call.

Historical checkout and filters use the existing native Git process transport,
independently of snapshot qualification. Every attempted mutation requires the
post-revert snapshot; successful paths also require exact original DB readback.
Unprovable settlement reports partial results and retains the original worker,
storage and claim indefinitely. There is no replay, repair journal or polling.
Original source scopes, DB handles and any captured scratch-generation lease stay
live through original host acceptance/discard and operation.finish return. A
metadata-only scratch lookup cannot allocate or replace revoked generations.

The synchronous host marshaller uses the captured original host context: Textual
copies ContextVars, so native Undo authority is also restricted to the original
worker thread. Disposal seals new/unstarted work and drains already-started
obligations before closing storage. Proven activation-entry refusal can retire
unused work only after partial scopes unwind and finish returns; callback-body,
unwind or finish uncertainty never qualifies as unused work.

## Finite explicit references (ADR-285)

`console_reference_preparation.prepare_reference_expansion` wraps the original
controller's first-pass expansion in `run_preparation_read`. It freezes existing
explicit-reference registry/workspace/run-scope roots, launch cwd and exclusions;
this authority is separate from model tools and per-Chat scratch. A missing
configured reference sandbox contributes no root and is never created. Stock
file/folder reads hold complete READ roots; reachable Git or custom callbacks
hold initially OPAQUE activity. One non-child native tool operation survives
actual worker return, original controller assignment/discard and operation.finish
return. Runtime/controller read observers retain original close custody through
repeated cancellation; there are no required durable writes for this finite read.

File validation remains first, including for enumerated child names. Captured
exclusions never widen on live removal; changed roots, selections or added
exclusions refuse stale output. Git uses `Workspaces/native_git.py` qualification
and physical transport shared with real ShadowRepo. It checks both captured cwd
and actual repo top-level inside the same roots, then renders existing exclusion
pathspecs and whole-repo diff at the top-level. Every version/config/command launch
retains managed-tree and stream proof; unavailable cleanup can retain original
worker/storage and block disposal indefinitely. Raw draft/refusal records remain,
and received/voice/queued consumers use the same seam without duplicate expansion.
Later ordinary tree admission must consume its original covering claim before
reference enqueue; no unused future borrowing API or workflow entry is enabled.

## Shared native preparation (ADR-285)

App-owned Change Review uses the existing coordinator's fixed filesystem workers
and publisher with finite native snapshot ownership. Each discover/B/E/survivor
job admits opaque worktree activity and a native tool operation; inherited Git
configuration/include/ignore files are outside a bounded root-only footprint.
Actual worker and original publisher scope return are both required to retire
the operation. `baseline_completion` and `completion` retain the original typed
disposition; `await_baseline` timeouts and `wait_idle` alone are not drain or phase
proof. Both publication failures retire only physical observation, with an
unresolved disposition. Borrowing requires the original open owner's opaque
claim and never settles its parent/task claim.

Pending snapshot admission retries on existing activity releases and actual tool
slot releases/explicit limit increases through the existing publisher channel.
Editing capacity settings on disk alone is observed at the next ordinary native
admission; no settings poller was added. Native Git qualification requires >=2.36,
refuses promisor/partial-clone remotes, and refuses a configured external filter
only when a reachable path selects it (TASK-42101), all before helper-capable entry.
The `git` program itself comes from `Utils/path_programs.find_path_program`: fully
qualified `PATH` entries only, never the current directory or a batch file, which
`shutil.which` would hand out on Windows (TASK-43260).
Every configured filter driver is also emptied for the command, and `diff` never
starts Git inside a submodule, so no filter or external diff program runs.
It also suppresses hooks,
signing, fsmonitor, automatic GC/maintenance and external diff/textconv per command.
Global ignores and old history/restore semantics remain intact. Source mismatch
cannot fall back to standalone legacy capture. This qualification covers the
coordinated Console path and the app-owned consent initializer. The initializer
uses its existing bounded workers, a separate original configuration/registry/
binding source, finite opaque activity and one native tool operation through
actual readiness or discard return. Settings enable/retry is manual; lazy and
binding-triggered preparation is automatic. Busy work remains failed with an
explicit Settings retry. Shutdown seals ingress before capacity closes and
retains admitted workers/storage through physical return, even after a bounded
join or cancelled waiter. Configuration selection is metadata-only until an
admitted worker verifies and secures that same selected data path.

Native version/config/command launches share the original ticket and use
`Notes/git_process_containment.ProcessTreeController` via an asyncio Runner on
the actual synchronous callback thread. Direct-child return is insufficient:
stream completion, actual group-empty proof and handle close precede worker/host
return and operation.finish return, then root/claim retirement. Bounded TERM/KILL
failure retains that same worker and storage while the controller waits for late
proof. Genuinely unavailable proof retains cleanup-unproven custody indefinitely,
which can hold shutdown. Initial native attachment uses the existing platform
qualification; ordinary unsupported-platform behavior remains available and
qualified source loss never falls back. No new executor/reaper is involved. A future borrowing producer must keep its
covering root/source/storage live through the original `ticket.retired`; this
slice does not qualify premature parent completion.

Task 8D2's ordinary/phase admission remains incomplete. Its ordinary producer
must borrow the original covering opaque claim and reserve each initializer hold
before enqueue and parent finish; independent feature admission cannot be carried
unchanged into an already-owned ordinary tree.

D1 snapshot issuer construction is metadata-only. Its first pending admission resolves the
same lazy runtime capacity under captured activation on the existing publisher,
then subscribes before reserving; publisher close removes those subscriptions.
Never-admitted discover/B/E/survivor jobs retain UNADMITTED and send one transient
display-only failure to the original store/session/assistant. The notice follows
that assistant's path across navigation, performs no trajectory or snapshot DB
write, and cannot substitute for D2's required durable window disclosure.

`ConsoleAgentBridge.run_reply` keeps its ordinary execution/generation guards and
consumes `_prepare_native_reply`, the shared native preparation/finalizer frame.
The frame yields `_PreparedNativeReply` before its once-only `run_primary` call.
It retains the original service, first request plan, session/progress owner,
provider adapter, client lifeline, instruction/review callbacks and optional log
writer. No transaction, active review scope or context-variable token crosses
that yield; ordinary cleanup and Change Review still use the original frame.

The private `_prepare_workflow_reply(phase, task_id, binding, resolution, ...)`
consumer in `console_workflow_preparation.py` uses the same catalog composition
once, then original task authorization and Task7's complete task-only seed,
then the same first-request planner/service. It never consumes a draft, creates
a primary message/run/marker, starts the primary model loop, or publishes over
the ordinary latest-service slot. A seed that cannot fit is refused. Native
startup instructions are read under the finite root claim, confirmed outside
the claim, and revalidated before `_prepare_workflow_child` captures them.

Each finite callback uses `run_preparation_read`, fresh owned database/activation
scopes and an actual automatic execution owner with its reserved tool operation.
Cold composition uses a conservative OPAQUE finite claim before constructors;
it does not infer a bounded maximum from the requested task tools alone.
It rechecks identities after acquisition and ends with the callback;
later scheduling must batch eligible preparation before disjoint writes or
derive narrower complete read scopes. Cancellation/profile shutdown waits for
physical callback retirement. The returned original object must be retained
until the native child drains and its required durable checkpoint exists, then
`await prepared.close()` retires the original resources once. This does not
assert snapshot workers have drained. The existing gateway provider worker
re-enters workflow activation through `worker_guard` using the original ledger
and source while preserving native task/run ownership.

`console_workflow_wave.run_workflow_wave` consumes a fixed set of these original
preparations. It checks native capacity and complete task footprints, installs an
ordering fence under the existing WorktreeActivity admission mutex, and publishes
the required active window before activating the existing coordinator's B job.
Actual B callback/handoff retirement precedes concurrent native child launch.
The first committed member binds the durable anchor; no coordinator AgentRun is
created. At quiescence each child drains and checkpoints before the same
coordinator captures and publishes E. A later wave takes a fresh B, including
intervening manual effects as its baseline. Original consent-disabled preparation
keeps capture off. The app-owned ConsoleWorkflowCoordinator composes these waves
behind explicit phase approvals.

The fence grants no file access or capacity. Conflicting ordinary intake refuses
before acquiring a physical claim, and the existing ready manual queue wins
before a new wave. Finite snapshot jobs use the original native source and
physical admission without becoming ordinary trees. Native model/tool workers,
frame close, and launch return retain the original source and storage lifetime;
the unused primary model loop is not constructed for workflow preparation.
Required E failure retains the original window, fence and configuration source.
An observational worker may retire after proven physical return even when both
required publications fail; that does not make the missing E durable.

Final Task7 launch freshness reads run under the actual
native owner and complete host-only footprint before child row creation,
dispatch or allowance commit (see [agent-runtime.md](./agent-runtime.md#native-workflow-admission-adr-285)).
Human approval, result review and phase settlement belong to the app-owned public
coordinator. Mounted Console setup/detail views consume its bounded read and
command APIs. Full qualification receipts retain their source and platform scope.

## Run states and gating

`ConsoleRunStatus`: idle / validating / streaming / checking_citations / completed / blocked / stopped / failed / retrying. `_set_run_state` is the single writer of run state. The prompt queue projects Send and Queue availability from the session's admission and run state.

The viewed Console offers Stop and Ctrl+G during preparation when its runtime
can prove an exact cancellation owner. Cancellation of a received send before
durable acceptance preserves the authored draft, including edits made during
preparation. For a live accepted submit preparing to dispatch, the control
checks the same preparation, recovery and task identities as the Stop command,
using nonblocking lock acquisition. The command rechecks ownership. A Stop
received during a confirmed native save's postcommit work lets its required
effects finish before the same owner settles the turn. Redirect still depends
on active generation. The mobile cancel endpoint selects the requested chat
and delegates to the same controller entry point.

## Inspecting access (TASK-659.1)

The **Access** button stays pinned while the rest of the status bar scrolls. Its styles load at startup. The details dialog loads `screen_modal_console_access.tcss` on first open (ADR-097). Long profiles switch to the compact label to leave up to one page for run status. An emergency hold takes priority so **Clear** stays visible. During the hold the button is docked at the right end of the row, so a new label cannot move **Clear** away from a click (TASK-54461). Tab to the button and press Enter to inspect the selected chat. The folder counts omit private scratch. Narrow displays abbreviate read-only and writable as RO and RW. Open **Changes next run** to compare pending settings. Escape returns focus to Access.

- **Tools & MCP** opens Permissions for the grant’s profile when its revision and policy digest are available. Select a tool and use **Revoke** on the session approval. **Profiles** opens Tool Profiles. **Privacy & Security** contains **Disarm raw CLI**.
- A read-only folder limits structured access. An armed host shell can act with the OS user’s permissions outside those folders. Tool-specific rules and confirmation still apply.
- `Chat/console_effective_access.py` compares the selected session’s live workspace settings with the stream’s profile, admitted roots and composed providers. It uses cached SSH state and a strict permission snapshot. Folder guards remain authoritative. The view reads exclusion counts without invoking those guards, resolving excluded paths or allocating scratch.
- [ADR-423](../../backlog/decisions/423-console-request-tool-visibility.md) adds the latest main request’s runtime and catalog names to Access details. `Agents/agent_request_execution.py` observes the filtered schemas at dispatch for native and fenced requests. The UI loop replaces the view only for the original live admission. Helpers, late callbacks and completed streams cannot populate a new run. This leaves the initial tool count and permission checks independent.
- `Widgets/Console/console_access.py` refreshes on session and run changes and samples live state every half second while visible. It discards results after a switch. The stream owner releases its snapshot on completion, stop or failure.
- The button reuses one immutable permission snapshot for display while the store, file identity and timestamps, configuration generation and recovery epoch are unchanged. A failed read shows unavailable and is retried. Shell arming and temporary grants are sampled independently. Tool dispatch always runs its own checks.

See [ADR-424](../../backlog/decisions/424-console-effective-access.md) and [Console file authority](./console-file-authority.md).

## Approvals

[ADR-430](../../backlog/decisions/430-console-permission-review.md) covers
focused keyboard review and request-only previews. The worker captures
bounded proposed edits from dispatch arguments. MCP asks carry only a boolean
for existing input rules. Failed rule lookups omit that hint. Neither fact
participates in authorization. The mounted Keys control owns printable
shortcuts for one generation and loses that mode on blur or replacement.
The settings shortcut posts normal navigation without resolving the round.

Approval requests surface as `ChatApprovalCard` widgets in the session surface's task-card region. Card decisions (`approve_once`, `approve_session`, `always_allow`, deny, timeout) resolve the pending round; permission persistence itself flows through the MCP permission store (see [mcp-hub.md](./mcp-hub.md)). Approval waits are indefinite by default (`[mcp] approval_timeout_seconds = 0`, ADR-314); headless runs return all keys unresolved-deny without a card.

## Saved archive recovery (ADR166)

`Chat/archive_recovery/runtime.py` owns bounded session-partitioned result references, search handles and the shared restoration coordinator. `Agents/archive_recovery_tool_provider.py` authenticates app-issued capabilities separately from Library tools. The real visible Send producer issues an opaque user-origin proof; received intent, checked configuration and exact current runtime admission retain it without granting authority to generic or unattended callers. Direct and RAG-only runs still require Library Allowed, destination, Persona, kill-switch and primary-run gates.

Recovery runtime, provider implementation and native cards load on first use, after the initial interactive frame. Reserved tool names stay in the resident catalog. An optional disposable `prepare_view` hook mounts controls only after runtime custody has captured a manual or queued turn, then rechecks custody before submission; current answerability still gates admission. View syncs serialize initialization and require actual DOM attachment before and after awaited mounts; Textual's latched `is_mounted` flag alone is insufficient during app exit. Trace-transform validators live in `console_prepared_request.py` with the controller class/static call seams and live controller-global reads retained; recovery-only rider and review collection stay in the first-use recovery runtime.

The extracted `console_interrupt_rounds.build_tool_review_hook` handles search Persona approvals through the existing per-call review path. Restoration always uses a fresh exact-target/scope confirmation. `UI/Console_Modules/archive_recovery.py` renders trusted cards and receipts; explicit Open navigates only after settled effects and preserves original history and the source draft. Shutdown drains admitted archive work before current native owners close. Chronology appends chat schema85/workspace10 and remains local-only.

Confirmation cards retain the latest payload before their fixed controls mount, and their native mount callback renders that payload. A view acknowledges projection only after all six typed controls are mounted and outside native pruning/closing. Parent and child `is_mounted` flags can remain latched during retirement; a Select may already have lost its internal overlay. Deferred or retiring controls return false without changing exact-request, scope, expiry or one-shot consent gates.

## Branching, rewind, and variants

Confirming **Delete** on a message removes its subtree locally and opens an Undo receipt. An enrolled library holds publication until **Done**, Escape, or a backdrop click closes the receipt. Undo restores the saved messages and their original branch cursor in one transaction. Quitting with the receipt open brings the choice back on the next Console visit. Recovered-media cleanup retains references during that choice. [Receipt persistence](../../tldw_chatbook/Chat/console_delete_receipts.py) · [Mounted Console checks](../../Tests/UI/test_console_message_delete_undo.py)

- **Regenerate/swipes** fork a sibling node under the same parent; the anchor branch stays stored and resumable. See [chat-pipeline.md](./chat-pipeline.md) for the full mechanism.
- **Fork/branch of conversations**: `console_chat_fork.py` fences whole-conversation copies (`ChatPersistenceService.fork_console_conversation_bundle`); authority boundaries are ADR-334.
- **Image variants** remain a per-message variant set (`ConsoleVariantSet`, `store.add_variant`) browsed with variant-previous/next.

## Conversation memory and compaction (ADR-052)

Four separately-owned concepts: the model context window (server/model data with a 32,000-token fallback), the request builder's reservation/safety windowing, global defaults in Settings, and per-conversation overrides plus memory records. Compaction is tri-state (`[console] compaction_mode` = ask / automatic / off): trigger at token ratio 0.80, target 0.55; the summarizer runs as a content-free-ledger auxiliary call and is never inserted as a chat message; failure behavior is `stop_and_ask` or `omit_older_context`. Manual `/rewind` summarize actions create immutable prefix/range memory records. Micro-compaction runs fire-and-forget on a per-session cadence (`micro_compaction_every_turns`, 0 = off) with an in-flight guard.

The admission probe runs before commit in Ask and Automatic modes. When
compaction cannot make the request fit, the composer, queued and Buddy sends,
and turn actions use the same capacity message. A refused queue entry waits at
the head of the paused queue. A refused Buddy reply keeps its text in Buddy.
When an Ask hold needs a choice, the prepared composer can show the hold card.
Other entry points point the user to `/compact` in Console or Chat settings.

The pre-send compaction forecast is owned by
`UI/Console_Modules/context_spend.py`: the display estimator counts only current
static mandatory prompt/greeting/draft/staged input. `ConsoleReadinessConfigProjection`
carries local model input/output caps through its existing finite, current-owner
metadata read. The gateway and controls share `resolve_request_capacity` and
`positive_token_cap`. These remain estimates, not prepared-send authority.

When agent runtime is enabled and a bridge is present, next-send behavior is
unavailable, including light/plain-chat tool surfaces. Last accounting has no
positive current tool provenance. History above the displayed estimated trigger
retains a high-context advisory; it never becomes an ASK or Ready verdict.
`preview_tool_surface` is not invoked: its stock light path can reach
`PermissionStore.get_kill_switch -> load/mutation_fence`, including corrupt-store
backup/reset, despite its no-I/O docstring. No planner/provenance owner is added.

`/compact` captures `CommandOrigin` in its synchronous screen action and rechecks
chat plus visible-composer ownership before its deferred worker admits a call.
Started outcomes address that session. Cancellation reporting remains
TASK33621.102: command work is not accepted-turn custody.


## Crash and dispatch recovery

When opening a conversation, the transcript loads the primary run history for its markers. The overview and fleet share a separate worker read. It selects the latest primary, its step count and five visible steps, and the last meaningful detail for each child from one SQLite snapshot. Both inline legacy steps and newer step rows are included.

Interrupted turns persist a `ProviderContinuationCheckpoint`; the resume path validates the target/settings and stamps visible warnings, offering retry or discard. `ConsoleDispatchRecoveryState` plus the recovery region present retry/discard from the durable `ConsoleDispatchCheckpoint`. The 0.2 s transcript sync timer plus a 1 s "survivor tick" keep sub-agent activity visible after the primary turn settles.

Native handoff freezes two identities before admission (`console_library_destination.resolve_console_destination`): the exact selected provider and the canonical execution provider/protocol/full credential-free API base. The latter tuple lives in destination JSON V2 inside the existing dispatch column; the display origin stays origin-only. Ephemeral session-only bases never enter that tuple. `ConsoleTurnContext` copies it, and dispatch retry compares the entire destination. The 2048-byte destination limit is unchanged.

The bridge binds each provider candidate to its actual resolution as continuation JSON V3 before the runtime retains it. A child uses its own effective resolution. Store and repository validate the run target and accepted destination before signing or atomic handoff/CAS; after dispatch deletion the private assistant checkpoint retains the exact selection. Complete private history and explicit Resume therefore reject a different custom slug even at the same URL/model. V1/V2 bytes remain readable; legacy unbound virtual destinations cannot prove the original selection and refuse host recovery. Direct built-in legacy recovery remains supported, and a request target without `selected_provider` is an unbound legacy target that only a custom-hosted selection refuses (ADRs 063, 147, 179). A destination or dispatch checkpoint without a continuation tuple never fails the send: the run's continuation is ephemeral (see `console_continuation_binding`).

`AgentService._make_call_model` attaches the full live continuation once, at its newest exact native batch in a copied send payload. Earlier uniquely matching batches for that same owner lose only their redundant marker. Assistant/tool rows, call IDs, argument strings, results, steering order, other owners and original runtime history remain intact; malformed, duplicate or foreign markers are not normalized away. The strict request-owner guard, private token accounting and verifier protection of all checkpoint call IDs remain unchanged.

Capture On uses `LiveNativeContinuationCustody` only for the current host invocation. After projected persistence succeeds, the optional runtime acknowledgment binds the exact runtime checkpoint and each capped model result to the store's projected, optionally sealed checkpoint. The current generation, active path, message version and checkpoint are checked under the generation scope and again in the trace transaction. The issued surface retains one current raw reference with diagnostic representations suppressed; cold trace bytes cannot recreate that authority.

For a later native batch, `console_trace_service` proves the unchanged raw prefix, exact new call/result suffix, other continuation groups and frozen policy. It atomically replaces one continuation node and appends the new messages. `console_trace_continuation` stores a `native-continuation-round-v1` artifact containing only the new projected round and bounded metadata; the existing replacement edge identifies its predecessor. Both durable comparisons and the native reader resolve that node-aware chain with checkpoint limits. The ordinary full base stays readable. This makes new trace artifact and metadata storage linear in unique captured rounds; current assistant checkpoints and reconstruction CPU retain their existing costs. Fork/GC reachability follows the existing edges. Final-owner sweeping uses an operation-owned savepoint and temporary FK deferral for the segment/event cycle, checks the foreign keys of every table that references a swept trace table (not the whole database) before release and restores the caller's mode on success or rollback (ADR337).

Explicit Resume projects only assistant text, exact native calls and existing results through `ConsoleProviderGateway.expand_provider_continuation`. After existing target, runtime and permission checks, `begin_generation_attempt` rechecks the active checkpoint and persisted owner version under the generation scope before resetting live attempt bookkeeping; it preserves partial text, private bytes and durable versions. Executing, foreign or stale owners refuse. It does not retry or activate automatically. A final-only response without prior native state still follows ordinary text settlement.

### Native reasoning prefill

`/reasoning-prefill` and the Context editor share per-session next-send and
pinned input. The Console refreshes a saved pin through the persistence owner
before accepting a new send. Accepted submissions retain their captured text
and target. Stop hooks and automatic response corrections start a new turn
without the parent seed or target. A permanent delete releases the failed
response's reservation immediately. An undoable delete holds the reservation
until the receipt closes so Undo preserves the exact retry input. When a seeded
turn fails, its assistant metadata records `reasoning_prefill_retry_required`.
Retry and Resend check for the matching live reservation before modifying
the failed turn. The flag contains no authored text.

Pin edits share the first writer's reservation lock while staging. Once the
writer has captured the pin, another edit stays in the editor until a versioned
save is possible. Pending or failed writes prevent fresh manual and queue
admission, including after Clear or Disable. Cancellation drains the SQLite
worker before the editor can refresh its durable baseline. Sync requires the
hash of an explicit clear before another device can replace it.

The editor and send paths share the same read-only check for provider support,
agent tool mode, managed plugins and thinking storage. Local agent runs also
require native tool support from the server or the exact endpoint override,
and persistent runs require version 4 continuation storage. These checks run
before a reservation and again when the final configuration is available.
If Stop interrupts the last metadata refresh or the target changes before
dispatch, the Console releases the unstarted reservation. An existing failed
attempt keeps its retry input.
On full-echo targets, the gateway verifies the reasoning prefix before it
releases any answer text to the transcript or Inspector, including on fallback.
An empty stream and its completion retry each keep their own reported usage
and Inspector status. The agent accounts for both calls.

The gateway renews expired local target metadata before a protected tool
continuation and validates the same endpoint and serving identity again at
adapter entry. Protected local checkpoints use version 4. The managed
continuation formats retain versions 2 and 3. The authored preview is held by
the mounted Context inspector and omitted from exported payloads. See
[ADR-159](../../backlog/decisions/159-console-native-reasoning-prefill.md).

The recovery subtree in `UI/Console_Modules/provider_continuation_recovery.py` defers `ProviderContinuationTranscriptRegion.sync_recovery()` until mounted. Its `on_mount` queues a fresh builder read after Textual sets `is_mounted`, so a partial-mount poll cannot query pending action buttons or leave an old recovery state behind.

## Config keys (`[console]`, parsed in `config.py`)

Notable keys: `workspace_root` (compatibility-only for Console file authority — see [console-file-authority.md](./console-file-authority.md)), `compaction_mode`, `compaction_trigger_ratio`, `compaction_target_ratio`, `compaction_summary_max_tokens`, `compaction_auxiliary_timeout_seconds`, `micro_compaction_every_turns`, `compaction_failure_behavior`, `agent_max_model_turns` (2000), `agent_max_steps` (25000), `agent_max_wall_seconds` (86400), `agent_max_tool_call_seconds`, `raw_cli_permitted`, `status_chips_position`, `conversation_budget_mode`, paste-collapse keys.

## Boundaries

- **Screen** — layout, widgets, focus, the repaint tick, card mounting and disposable received-input feedback. The accepted sole stock unpromoted manual Preparing path can narrow presentation only with exact receipt/source/visit and completed-FULL witnesses; changed/custom/queued/background paths retain FULL work and trailing FULL replay. General polling remains Proposed (ADR-231). Never owns accepted agent work.
- **Runtime staging** — process-local session launch/count receipt and shared revision/identity release fence; no citation persistence or provider-delivery authority. Successful exact-session close retires content without touching canonical citations.
- **Runtime and received input owners** — one existing per-session admission slot, immutable captured inputs, checked preparation, atomic promotion and retained cancellation outcomes. Views hold no execution authority.
- **Controller** — the send lifecycle: origin semantics, hooks fire sites, approvals bridging, run-state map (single writer), retry/recovery, queue acceptance.
- **Store** — session/message state (thread-safe; written from both the UI loop and the bridge worker), the fork/branch tree, draft custody, and the `ConsoleChatPersistence` Protocol seam (`console_chat_store.py:822`) that the store's session/message persistence is written against. `Chat/` as a whole does import the DB layer: 42 files under `Chat/` import `tldw_chatbook.DB` (checked at `2b296e60b3`), among them `console_chat_store.py:290` (`InputError`, `TrajectoryRowWrite`), `chat_persistence_service.py:118`, `chat_conversation_service.py:17` and `Chat_Functions.py:50`. The Protocol keeps the store's *persistence calls* swappable; it is not an import boundary.
- **Bridge** — one `run_reply` execution: `AgentService` construction, tool provider composition, live step feeds, fleet coordination, marker projection.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Unsent-turn Restore/Discard cleanup fails | Safe warning; recovery stays available. Transient echo deletion precedes cancellation publication, so retry retires the echo and continuation before removing recovery. |
| Hook blocks a manual send | Run state BLOCKED; no durable user row; hook-origin SYSTEM row explains why |
| Approval card unanswered + timeout 0 | Waits indefinitely; cancel still works; headless runs fail closed per key |
| Approval round trip raises | Per-run decision stamps were cleared at entry — no stale prior-turn `approve_once` can leak |
| Provider continuation conflict | Send blocked with a recovery-required notice offering retry/discard |
| Stop during stream | Cooperative cancel via cancel events (the worker thread is never killed); late chunks after stop are dropped silently |
| Micro-compaction failure | Fire-and-forget; logged at debug only; never surfaces as an error |
| Stop/SubagentStop hook observer failure | Swallowed with a logged warning; cannot block settlement |
| Plugin-owned MCP tool in an agent turn | A plugin with an MCP component makes `_compose_mcp_provider` wrap the stock provider and each `PluginMCPProvider` in `MCPProviderGroup`, and `OrdinaryTurn.bind_catalog` checks every composed tool before the light surface narrows them. The member is `group.owners[tool_id]` and must be one of `group.providers`. A stock member is verified as before. A plugin member must be exactly `PluginMCPProvider`; its (installation, revision, component) must be an owned row of the captured plugin maximum, its mapping digest the captured hash, and its name `owned_mcp_tool_name` of that installation, component and its raw name (ADR-285 amendment, 2026-12-17). When a source maximum was captured, its source row must match too; plugin-owned rows make the footprint opaque, so a real send has none, and what binds the tool then is the owned row, the captured definition hash, the exact types and identity at dispatch. Any other tool fails the whole run before its first model call: outside the captured MCP maximum or with a changed definition ("ordinary MCP maximum widened"), a component or revision outside the captured plugin maximum or a missing owner field ("ordinary plugin MCP maximum widened"), a mapping for another definition ("ordinary plugin MCP definition changed"), another name or source row ("ordinary MCP name source changed"). At dispatch, a replaced group, member, table, entry, snapshot or mapping, or a definition edited in place, refuses that call ("ordinary MCP definition source changed"), and the captured-identity checks run again. The group takes each review call exactly as `MCPToolProvider` does, so the batched approval review covers its tools. A plugin without an MCP component keeps the stock provider unwrapped (TASK-47116). TASK-47117 |

## Governing decisions

ADR-052 (memory and compaction policy), ADR-314 (indefinite approval waits), ADR-082 (per-chat scratch), ADR-334 (fork and authority boundary), ADR-336 (turn lifetime), ADR-098 (bounded prompt queue), ADR-100 (active path), ADR-134/135 (fleet budgets/recovery), ADR-145 (live thinking), ADR-348 (fork & spawn), ADR-211 (destinations and bounded starts), [ADR-230](../../backlog/decisions/230-console-send-preparation-and-io-ownership.md) (received intent and finite preparation), and [ADR-231](../../backlog/decisions/231-console-polling-and-full-state-reconciliation.md) (accepted bounded manual Preparing amendment; general polling Proposed). Numerical latency, visible paint and remaining platform qualification stay open. Spec: `Docs/superpowers/specs/2026-10-02-console-chat-destinations-and-starts-design.md`. User guide: `Docs/User_Guide/console.md` and `Docs/User_Guide/console/`.

## Verified gotchas

1. Both the full poll and the reply tick use `sync_console_transcript`, including Change Review and the serialized viewport checks. New chunks replace a single body-free marker for the active chat. The store serializes activation, marker updates and acknowledgement. Publication clears only the marker captured before reading rows. Both the surface and the fallback check that the visit still permits publication after a refresh. Both timers stop together once the final full refresh completes and no visible reply is pending. A hidden host retains its marker without forcing repaints. Showing the host restarts polling for the attached view (ADR-385). Session-switch composer binding is synchronous.
2. `asyncio.to_thread` survives task cancellation, so Stop is cooperative (cancel events), not a thread kill.
3. Session-only TOOL-marker fields (`tool_output_full`, `tool_diff`, `raw_cli_presentation`, …) are never persisted or sent to providers.
4. `request_mcp_approvals` is owner-agnostic — builtin tools ride the same approval card path as MCP tools.
5. The review hook clears per-run decision stamps at entry so a raising approval round can never leak a prior turn's approval.
6. Approved Quit cancels the exact cache/flat browser workers before cleanup yields; the existing manager still drains their finite native reads. New read admission checks the same App's permanent shutdown flag as well as runtime disposal, because runtime detachment can precede the end of screen cleanup. Ordinary no-runtime/custom routes remain available before that terminal flag.


During a plain streaming update in the same session, unchanged message
identities and roles let the transcript reuse its causal spans and visible
window while adopting the new message models. Tool or thinking activity,
selection handoff, a hydrating window, and stream termination use normal
reconciliation.

### Learned response rules (ADR232)

The app-owned `ConsoleRuntime.ensure_response_rules` lazily binds the shared rule repository, helper pool, queue and controller on first native generation or manager access. `set_chat_controller` installs the lazy factory even for non-screen assembly. `response_rules/generation.py` holds successful completion until required lifecycle settlement and assessment; app shutdown drains retained preparation, transport and finite SQLite callbacks before retiring their owners. `response_rules/chat_state.py` stores native source fences and body-free tool evidence through `ConsoleChatStore` facades. `console_tool_result_observation.py` composes the existing Watchlists receipt observer with definitive rule facts.

`response_rules/goal_input.py` validates a real, accepted coordinator capability and the exact runtime custody handoff/parent version; ordinary SYSTEM content is not rule authority. A settled Goal's assessment is retained, but automatic repair is explicitly refused because ADR227 has no second-run continuation authority. Native/manual and genuine external-hook feedback otherwise share `ConsolePromptQueueCoordinator.admit_machine_followup` and one atomic receipt/checkpoint contribution.

The same scoped manager is used by `/rules`, Chat settings and canonical F4 Settings. It loads before or after a Chat exists; source/Workspace/profile changes revoke current tests, and Save uses the exact tested revision and binding CAS. Source CSS is `_console_response_rules.tcss`, included by the existing CSS builder. Successful Save refreshes the selected row, details and tested definition from the exact committed revision, which remains the input to subsequent promotion or Disable/Enable.

Rule phase events refresh the visible run chip directly from current in-memory state. They keep the control bar's nonblocking configuration deferral; rebuilding the hidden mode bar would re-enter configuration during a pause. Stop uses the already-bound controller for the viewed Chat and, for drafting/testing/checking, relies on that same rule event to repaint. It does not construct a controller or refresh provider selection to cancel admitted work.

Disable, Exclude and Delete first revoke affected assessment authority under a short current-user-scope fence, even if later persistence fails. That fence is released before writer admission. The mutation then rechecks the user scope and binding CAS, and invalidates again to fence work started during the wait. Rule writes acquire SQLite writer admission before the store/currentness mutation locks, recheck source and binding CAS after admission, and retain the short fences through commit or rollback. Temporary publication follows successful settlement; transcript adoption still uses its caller-owned transaction and completion observer. Waiting for another SQLite writer therefore cannot hold the synchronous Stop/source-revocation locks.

Recovery-card synchronization runs before the transcript message-token gate: pre-send holds and continuation changes must remain visible even when message projection is unchanged. The expensive message pipeline retains its existing gate.


### Native multi-model review (ADR281)

`console_code_review.py::ConsoleCodeReviewCoordinator` binds accepted USER intent,
narrows exact request grants, owns retained-review offers and binds actual later
primary actors. `_run_agent_reply` composes its authenticated provider only from
native acceptance or an accepted `AgentWakeAuthorization.review_boundary`.
Native accepted requests include “do multi-model code review” and “Can you review
my changes?”. A leading `$multi-model-review` alias consumes only original USER
arguments after the real skill substitution owner admitted its trusted binding;
expanded skill/source text cannot grant stages. Qualified verification still needs
later explicit native acceptance.
Local source reads reuse the composed permission owner; selected destinations reuse
project-instruction dispatch confirmation. Settlement hands an off-loop, bounded
original page to a mounted `ConsoleCodeReviewModal` for the exact active session;
only successful display acknowledges presentation before an authorized verifier.
The modal is presentation-layer code, so the Chat-layer controller reaches it only
through `review_report_presenter`, which `UI/Console_Modules/wiring.attach_review_presenter`
installs when a Console view attaches (beside `controller.app`). The presentation
functions live in `wiring.py`, a module already loaded at first paint, so no review
module (`console_review_delivery`, `console_code_review`, the modal) loads at Console
first paint; the controller registers the review ledger only once its review owner
has loaded. The presenter shows
nothing unless the runtime's attached Console view `is_current` (modals stacked over
the Console, including an open review modal, keep it current) and the owning chat is
active. The chat route is reused, so a suspended Console stays attached while another
screen is current. A review that settles with no view (the launch wake attaches only
the app), while Console is suspended, or in a background chat keeps its originals
pending. `ConsoleCodeReviewCoordinator.present_pending` then runs off the loop on:
a fresh view claim (a new runtime attach generation, or a controller that has not seen
this claim); a Console resume (`ChatScreen.on_screen_resume` calls
`wiring.review_view_resumed`, which covers the active chat); or a real switch to
another chat. For the switch, the runtime's store-activation hook calls the
controller's `review_session_activated` last, after its other activation work. That
hook is installed by `attach_review_presenter`, ignores a re-activation of the already active chat,
covers only the newly active chat, and hops onto the owner loop when the activation
arrives off it (with no running owner loop the switch is left unrecorded for the next
switch or claim). One pass runs at a time, and a claim, resume or switch made during
a pass is owed one full pass after it; ordinary ensure calls on the same view schedule
nothing. The pass skips fenced (Stop/closed) sessions and raises the verification offer
only after it presents a previously pending original, so an answered offer is never
raised again. A failed pass is logged by exception type only.
The transcript carries a body-free session reference. Reusing the reader for R2
updates both selector and body and fences older reads with a generation counter.
`ConsoleFleetWakeCoordinator.on_review_boundary` preserves ordinary-spawn counts,
finite chain allowance, manual priority and stop/close fencing.

Only an exact accepted review boundary gets `_resolve_accepted_review_capacity`
before capacity/schema freeze. It rechecks the accepted attempt, retained grant,
source, session, destination and priority before and after bounded metadata work;
no source lease or publication lock spans the metadata await. The gateway projects
that immutable resolution into the existing context cache target, without reading
mutable selection settings. Unverified capacity refuses the accepted continuation
without replay or refund. The normal first-request planner must still disclose or
permit discovery of review reading/guidance and retain `spawn_subagent`; otherwise
it pauses with `review_stage_tools_unreachable`. Ordinary sends and other wake
kinds retain nonblocking metadata and the conservative bootstrap fallback.

Completed engine history is serialized by `console_prepared_request` from the
admitted saved owner/checkpoint through `project_provider_continuation`: recorded
assistant/tool rows followed by the exact saved final assistant once. Runtime's
already-expanded canonical rows normalize back to that single semantic owner
before counting and whole-unit eviction. Persisted review-tool records retain
`CodeReviewToolProvider`'s body-free projection; replay never restores ephemeral
raw arguments. Selected historical groups coexist with the live group only in
the primary; child histories do not inherit the primary sidecar.

Captured eligible MANUAL/QUEUED turns derive replay provenance from the exact
saved revision plus continuation attachment. `ConsoleTraceService` recomputes
canonical rows and checks terminal response lineage, frozen policy and bounded
old span before the existing compound replacement. Old trace checkpoint rows
compare through the frozen credential/PII disclosure projection; provider rows
remain canonical. A first new host-custodied native batch uses existing per-domain
bootstrap append with exact retained message/attachment prefixes and current
origin proof. Existing native advance/retry, final binding, CAS and rollback gates
remain in place. Automatic AGENT_WAKE still uses CaptureOff; its transcript SYSTEM
notice remains a payload USER row.

Native report pages materialize at most 8,192 input characters, sanitize off-loop
(control escapes expand by at most four),
and keep source evidence as explicit captured references. The source selector reads
each captured document independently in at most 8,192 bytes per page, preserving
UTF-8 boundaries. First report display never expands cited source ranges. Whole
accepted originals and raw streams remain retained and exportable beyond model
transport limits. Export contains full original records, dispositions and evidence
references; it does not duplicate source documents for every citation. Source pages
expire with the session bundle. Explicit export/release still uses the existing
native destination/discard UI; model flags confer no permission.

Source guards can synchronously enter Textual. Service/source readers and native
stage/boundary callbacks pin a lease, call guards outside publication locks, then
revalidate live context, binding/revision/epoch and exact attempt/receipt as
applicable under the publication lock. Manual stage publication acquires boundary
admission before publication, after source callbacks. Guard exit also runs after
publication unlock. Stop can therefore acquire publication while a reader awaits
its UI guard; the reader subsequently fails closed on revoked authority.
Applied nonempty mix-ins also delimit a private clean-history cache boundary in
`console_prepared_request.py`. Windowing recomputes it from retained units before
the active turn; the frozen adapter-input witness survives system extraction and
private-key stripping. Only the Anthropic adapter consumes it, mapping the exact
source end through conversion and omitting stale/ambiguous ends within its existing
four-breakpoint budget. Empty/disabled mix-ins preserve prior wire behavior.
OpenAI retains automatic caching and its existing stable key; explicit history
breakpoints are unavailable in the current client capability contract. See
[provider caching qualification](llm-providers.md#cache-qualification-checked-2026-11-01).

Operational prompt mix-in persistence is defined by ADR-286. Immutable values and
strict preference codecs live in `Chat/console_prompt_mixin_models.py`;
`console_prompt_mixins.py` retains the public reexports and composition helpers; the frozen
`MixinAttemptContribution` lives in `Chat/console_prompt_mixin_service.py` and
borrows the existing acceptance/promotion transaction. Exact native anchors,
conversation-owned retry rows and body-free message/checkpoint markers survive
fork, promotion and terminal metadata writes. The strict fork envelope admits only
the validated companion marker pair, retaining status, attachment labels and trace
aliases without authority. Nonobject JSON metadata rewrites normalize to an object
before restoring the durable marker pair. Current-send composition borrows this seam without activating inherited chat choices.
The decorated controller entry delegates its agent loop to
`console_agent_reply.py`, retaining the controller's task/default contracts and
live defining-module dependencies. `console_settings_persistence.py` holds the
existing serialized settings drain; its task handles and CAS state remain on the
store. Fork projections live in `console_chat_fork.py`, sequence primitives in
`console_trace_models.py`, and memory-banner presentation in
`console_memory_banner.py`. Legacy maintenance starts through the runtime's
original readiness/delay gate before loading `console_trace_maintenance_runtime.py`.
These extractions preserve the existing authority and cancellation owners.

Receipt saves keep memory-backed SQLite on its owning loop, as native turn commits do; file-backed saves use the existing owned DB worker and cancellation retirement. The Subscription hybrid recovery catalog composes the frozen schema-86 lineages and requires their exact embedded stamp.


`ConsolePromptMixinService` now owns live selection CAS and admission capture.
`ConsoleSessionInputSnapshot` freezes the originating chat's references and
preference revision synchronously at received Send/Queue intake; the received
claim and checked configuration identity refuse changes during later native work.
The legacy direct submit path carries only the added frozen value and input
witness until its original configuration-resolution point, preserving existing
attachment/prefill custody. New automatic origins and hook/native follow-ups get
explicit empty mix-ins.

`PromptScopeService.mixin_source_identity` qualifies local UUIDs with a stable,
credential-free digest of the selected Prompt DB lexical path and exact backend/DB
object fences. Memory authorities have process-local lifetime. Coherent local
reads use the existing finite preparation-read owner, including cancellation
retirement and a five-second preparation deadline; current server capability
refuses capture. Bodies remain representation-hidden in
`ConsoleTurnConfigurationSnapshot.prompt_mixins`, request custody, and detached
execution copies. A queued text edit retains its admitted mix-ins while keeping
existing behavior for the other edit-time configuration fields; drain never reads
the library again. No configuration JSON recovery codec or persistent queue is
introduced. Durable attempt recording and composition use the same frozen execution input.

Selection saves join `ConsoleSettingsDurabilityOwner` and the store's existing
serialized settings drain as `PROMPT_MIXINS`. Rapid edits coalesce, native writes
retain exact session/incarnation/binding identity, and stale results cannot publish
into replacement chats. The existing Model recovery surface adds a failure-only
row with exact failure/revision retry. Supported selections round-trip through
private session state and the existing off-loop hydration batch; temporary
promotion seeds them through the existing restricted INSERT transaction capability.
Unknown/corrupt preferences stay unavailable and preserved, and new/copy/fork
chats start empty. Retry lookup maps legacy attempts to empty, returns recorded
empty distinctly, and refuses missing new-format records; persisted lookup also
checks the exact assistant anchor. Normal mix-in controls remain in the future
Prompts/Workbench integration.

Already-complete supplied custody/configuration is authoritative, including an
explicit or default-empty snapshot. Custom complete-input callers opt into
capture through the preparation seam or supply the exact frozen value; the runtime
does not guess whether empty means uncaptured. Tool/transport continuation keeps
the accepted envelope, while a new machine-origin turn starts empty.

Direct uncustodied capture also retains the service's private body-free source
currentness guard until admission. Queue rechecks after hook preparation and just
before enqueue. Manual Submit rechecks after hook/library/provider preparation,
before acceptance, and on the owning loop after the durable handoff drain before
issuing its native commit. Pending `_PreparedSendContinuation` keeps the same
representation-hidden witness/guard across pause and resume. A stale preaccept
source fails the optimistic echo and abandons the preparation through the existing
rollback path; drafts and attachments remain staged. Already-accepted/postcommit
envelopes and supplied complete configurations do not acquire this guard or reload
library bodies. No callback is stored in frozen configuration or serialized data.


ADR-286 current-send composition is owned by `compose_current_mixin_messages` in
`console_prepared_request.py`. It wraps the exact native current-user row after
ordinary text transforms, retaining a private attempt marker through semantic
preparation and agent/tool continuations; serialization removes it. Canonical
messages, history, retrieval and summary input remain clean. Retry and accepted
stopped-empty Resend read the original operational record (including recorded
empty), while Regenerate, edit-and-resend and explicit Continue capture current
choices. Raw damaged markers refuse Retry before dispatch.

Initial acceptance contributes the frozen attempt to the native transaction.
Replay accepts it before provider entry; a new empty regeneration assistant and
its attempt share the existing `create_message` transaction. A failed write
publishes neither row identity nor provider work. Temporary sessions retain full
`MixinAttemptWrite` batches by attempt identity, including predecessors; promotion
writes every batch once through the exact native-to-durable map, then publishes
the latest marker. Contribution identity hashes all frozen fields, including the
full literal body, rather than embedding bodies in fingerprint diagnostics.

The unreleased v86 marker-preservation trigger permits only the exact recorded
same-owner predecessor/successor transition. It continues to preserve valid markers
against arbitrary metadata writes. The exact recovery schema catalog changes with
that trigger; the native mix-in step remains 86, followed by native v87–v92
and shared Console consolidation at 93 (ADR-244).

Context Next Send uses the same literal composition and source fences with
`capture(publish_facts=False)`: it does not publish last-used/reconciliation facts,
schedule preference writes, or call the model. Prepared token/cost projections
include the bodies as mandatory active input; overflow retains existing recovery.


Task-38540 review refinement: synthetic Continue input is constructed and given an
exact native anchor by the shared continuation helper, including Retry and
Regenerate after restart. Accepted Retry/Regenerate and stopped-empty original
Resend record `replaces_attempt_id`; an ordinary new Continue is not a replacement.
Regenerate omits this optional relationship when the exact original snapshot is
unavailable or corrupt, so valid current choices remain usable. Exact Retry still
refuses; the new attempt must persist before dispatch and cannot restore trace
history through the damaged original.

The existing v86 attempt table now also has set-once `trace_call_id` and
`result_revision_id` proof fields. Initial FRESH/AGENT_FIRST call reservation binds
the call through the exact native dispatch checkpoint in that transaction. Tool
loops never replace this binding. A complete replacement's result revision seals
inside the existing generation settlement transaction. Clean-source restoration
requires a bounded accepted replacement chain to the exact origin call and exact
sealed result equality, so a surviving marker cannot authorize first responses or
post-result edits. FK deletion clears unavailable proof without deleting snapshots
or blocking diagnostic GC. Fork clears all three authority fields. Promotion
keeps accepted relationship/history but leaves result/trace seals unset for old
temporary attempts, which never owned a durable captured origin. New durable
attempts establish their own proof. The exact recovery table/guard catalog follows
these unreleased v86 changes.

### Mix-in controls and selected-generation display

The existing composer Menu → Prompts action opens Browse; its Mix-ins section owns enabled references and Before/After order. A queued entry retains its accepted snapshot even after Library edits, toggles or tab switches. Reopen restores references/flags/order; live and durable preference CAS revisions have distinct lifetimes. New/copy/fork chats do not inherit active selections.

Browse → Mix-ins admits its mode transition and definition read through a modal-owned worker. Close and Back remain responsive while a read is held; mode, source, session and unmount fences reject late publication. Original mix-in inspection explains that exact Retry content is retained with the chat even with diagnostic Capture Off, independently of trace purge.

`ConsoleChatMessage.mixin_usage_count` and `ConsoleVariant.mixin_usage_count` are transient display projections. Generation capture/apply moves the count with that generation; a manual or unqualified replacement carries `None`. This prevents the prior generation's Retry label leaking onto a replacement. Operational snapshot validation remains the only Retry authority. Unknown counts do not mean zero.


Final fork/replay ownership (ADR-286): the immutable fork fence and snapshot carry
`MixinForkState`, read in the existing caller-cursor owner for saved sources and
from owned receipts for temporary sources. The shared historical read/write seam
remaps copied anchors and retains Retry predecessors outside the prefix with null
anchors; fresh `MixinAttemptWrite` still requires two real live anchors. The SQL
copier inserts retained records before publishing each source marker exactly once,
including same-row Retry chains. Forks clear replacement/trace proof fields and
active choices. Temporary fork history survives source closure and is imported by
the restricted promotion contribution before any subsequent fresh Retry batches.
The live publication derives marker/count/classification from this owned state,
without render-time reads. Unavailable/partial/future markers remain unavailable;
unreadable generic metadata carries only an unavailable discriminator, never its
body or an invented receipt. `mixin_replay_status` is a transient display refusal
classification and travels with generation selection; it grants no Retry authority.

New current-choice Regenerate, edit-and-resend and Continue retain the shared
body-free capture-currentness witness across provider/hook/transform waits and
check before mutation/admission. Original Retry and already accepted configurations
remain source-independent. Expected unavailable/stale mix-in Preview failures
return bounded disable/remove/refresh guidance without unexpected-error traceback;
unexpected failures retain their diagnostic path. Ordinary server Browse checks
snapshot capability before entering Mix-ins and retains its server view on refusal.

### Ordinary integration and qualification boundary

The native integration moves complete metadata/source/physical admission
ahead of reference expansion, initializer/plugin/guidance effects and actual
attachment consumption. Existing received and accepted-turn records retain exact
inputs and private live custody; accepted-turn registration itself remains
synchronous. One original launch owner feeds the real bridge primary and all
actual borrowers/children. First persistence maps only through the original
store's committed publication. Required child writes, preheld late callbacks
and original worker/host/finish return retain the tree through disposal.
Existing optional omissions and manual/automatic busy/input restoration remain.
ADR285 records the native source and retirement contract. Source-specific
qualification and historical adverse outcomes remain in the
[workflow evidence index](../superpowers/qa/2026-11-01-native-phased-agent-workflows/README.md).

### Inspector Tools section and session tool overrides (ADR-375)

Per-conversation tool overrides use a strictly narrow-only sparse disable set (`ConsoleSessionToolOverrides.disabled_tools`, pure value types/codec in `Chat/console_chat_models.py` re-exported from `Chat/console_tool_overrides.py`), rejecting `NON_TOGGLEABLE_TOOL_IDS` (`runtime:find_tools`, `runtime:load_tools`). `DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql`, `DB/console_tool_overrides.py`, `Chat/console_tool_override_persistence.py`, and `Chat/console_tool_override_store.py` persist, hydrate, and CAS-store overrides in ChaChaNotes schema v92 `console_tool_override_preferences` (`conversation_id`, `schema_version`, CAS monotonic `revision`, `overrides_json <= 131072` bytes). The table is local-only (zero sync triggers, excluded from sync outbox payloads), checked by `DB/sql_validation.py`, and included in ADR-126 backup/restore (`DB/recovery_core_schema.py`, `DB/recovery_core.py`, `Backup_Recovery/sqlite_validation.py`). Reads fail closed via `ToolOverrideReadStatus` (`ABSENT`, `VALID`, `UNHYDRATED`, `CORRUPT`): unhydrated resumed sessions fence Send until off-loop `ConsoleChatStore.hydrate_tool_overrides` completes, and corrupt payloads refuse Send/Queue/Resend/Fork (`blocks_send`) without falling back to an empty set, surfacing `"Recovery required"` in `Widgets/Console/console_send_authority_summary.py` (`tool_overrides_corrupt`) with an explicit `reset_tool_overrides_row` recovery path.

At Send intake, `ConsoleSessionInputSnapshot` (`Chat/console_received_intent.py`) freezes `(tool_overrides, revision)` synchronously; `Chat/console_configuration_capture.py`, `Chat/console_chat_controller.py`, and `Chat/console_chat_fork.py` validate and propagate the frozen overrides through `ConsoleAgentBridge.run_reply`, `Chat/console_tool_override_enforcement.py`, and child/workflow/goal runs (see [tool-catalog.md](./tool-catalog.md#session-tool-override-narrowing-adr-375)). `Chat/console_tool_surface_preview.py` (`build_surface_capture_callback`, `remember_tool_surface_from_plan`) keeps the pre-override `ToolSurfaceMemory` catalog so toggling overrides updates context-meter estimates immediately without re-composing tools.

In the UI, `UI/Console_Modules/right_rail.py` lazily mounts `Widgets/Console/console_tools_inspector_section.py::ConsoleToolsInspectorSection` (`#console-tools-section`) below `Agents`, defaulting collapsed (`tools_open = False` in `Chat/console_rail_state.py::CONSOLE_TOOLS_DISCLOSURE_ID`) inside `ConsoleBoundedSection(section_id="tools", max_content_lines=14)` with roving single-Tab rows, per-group toggles, quick filter, and `Widgets/Console/console_tool_details_modal.py::ConsoleToolDetailsModal` (16 KiB bounded schema JSON, orthogonal `session_disabled` vs `lock_reason`, and `Settings → Tools & MCP` handoff). `UI/Console_Modules/tools_inspector.py::ConsoleToolsInspectorController` (zero Textual imports) coordinates lazy, event-driven off-loop projection and coalesced CAS saves through `UI/Console_Modules/tools_inspector_wiring.py` and `Chat/console_tool_inventory.py` (`gather_console_tool_inventory`, `apply_overrides_to_snapshot`, `estimate_tool_schema_tokens`), executing every DB/MCP/permission/skill read off-loop via `run_preparation_read`, `service._producer_lifetime.operation()`, and `operation_owned_connection`. Display projections never act as execution authority (ADR-230).

### Inspector Outputs section (ADR-436)

The section lists what the current conversation produced. It is a projection built at read time from six owners. It stores no rows, copies no content, and makes no retention promise.

| Kind | Owner read | Tied to the conversation by |
| --- | --- | --- |
| Image, Video | the branch's messages and their generation metadata; `VideoStore.resolve_state` for a video's file | the message being on the active branch |
| Canvas | `ConsoleCanvasController.list_session_canvases` | the Canvas service, for the active branch; one entry at its current revision |
| Files | `AgentRunsDB.change_snapshots_for_conversation`, one entry per run and root | the run's conversation, and its `assistant_message_id` on the branch |
| Note | `linked_notes()` | the exact keyword `conversation:<id>` |
| Chatbook | `artifact_read_snapshot().records_for_conversation()` | `metadata.conversation_id` |

- **Rows.** `Chat/console_outputs.py` is pure: records in, `OutputEntry` values out, then one `ConsoleInspectorSectionState` of at most 50 rows. An entry whose reply is known to be on another branch is dropped; one whose reply cannot be found stays, labelled "source reply unknown". Titles lose control characters and are never parsed as markup.
- **Reading.** `read_outputs()` runs on a worker thread, with read-only operation-owned connections. Each owner fails on its own, and the section names it. If the conversation's messages cannot be read, no entry can be placed on a branch, so every source is reported as failed. Failures log the exception type only.
- **When.** `UI/Console_Modules/outputs_section.py` reads only while the rail and the section are open. `sync()` runs on every Console sync and compares four values (session, persisted conversation, active leaf, workspace), the run history, and the change-review publication revision. Streaming chunks therefore cause no reads. That revision matters because change records are published after the run has ended. `request_refresh()` follows a successful note or Chatbook save, and an undo from a turn's file card that changed a file. At most two reads hold a thread; the newest request waits for a place and replaces any other that waits. An error in `sync()` is logged by type and shown in the section, and never stops the Console's own sync.
- **Stale results.** A result is shown only if it is the newest read and the four values are unchanged. Rows are cleared at once when the session changes.
- **Not noticed.** Undoing file changes on the Change Review screen, adding a variant to an image, linking or removing a folder, and edits made in Library change none of those values. They appear on the next read.
- **Links written on save.** Every Console note save uses `console_note_provenance_keywords`, and note and Chatbook saves record the persisted message ID. The conversation is the one that owns the message, not the active chat. The sync-owned `notes.conversation_id` and `message_id` columns are not written.

`right_rail.py` mounts the section (`#console-outputs-section`, a plain `ConsoleInspectorSection`) lazily below Tools. Its open state is `outputs_open` in `Chat/console_rail_state.py`, off by default.

## Physical execution owner (ADR-244)

`Chat/console_execution_owner.py` holds a nonblocking OS lease for the secured
physical run-store parent and leaf. `ConsoleRuntime` acquires it lazily before
constructing the sibling `agent_runs.db`; different chat filenames in that
parent share this resource. The empty runtime holder and saved-history readers
do not acquire it. Settings and retention writers share the App's owner; manual
worktree recovery shares its bridge's owner. A lost/unsafe lease refuses writes.

The Console route claims the lease before it builds `ChatScreen`
(`UI/Screens/console_unavailable_screen.py::create_console_screen`). A refusal
shows `ConsoleUnavailableScreen`, whose Retry claims again and keeps the
requested navigation context; navigation never installs it as the reusable
Console. Viewless starts (`console_launch_wake._ensure_launch_runtime`) return
`None` on a refusal (TASK-48530).

The executing App/child retains the lease through physical SQLite operations.
Disposal releases it only after the runtime drains, change-review publisher and
cleanup prove retirement. Bounded or failed cleanup retains the owner until
process exit; cancelling a waiter or losing a parent is never takeover authority.
See [ADR-244](../../backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md).


## Served lifecycle ownership (ADR-244)

Served mode selects `Web_Server/console_web_driver.py` through `TldwCli` only for
`CHATBOOK_SERVED_CHILD`. The App, ConsoleRuntime, native stores and execution-owner
lease survive terminal disconnect/replacement; a generation-fenced full repaint
restores the terminal without another input thread. Parent host ownership and the
saved-conversation reservation seam are documented in [web-server.md](web-server.md).
`ConsoleChatStore.resolve_saved_session` owns one saved-identity operation and
physical hydration task shared by terminal, Buddy, launch, Goal and remote opens.
Every observer shields its wait. Restored rows require completed progress/policy
readiness AND publication/adoption before host snapshots or remote commands can
expose them. Pure metadata reads do not adopt provisional presentation custody. Native
failure removes only that exact unpublished row. Presentation callers carry an
opaque cleanup proof through their final visibility/focus commit. Each one that
joins the same provisional row holds its own claim: cancelling or failing one
releases only that claim, and the row is rolled back when the last claim goes and
no opener is still waiting for it. A successful remote or other opener
publishes/adopts the owner and revokes cleanup.
A character activation is superseded, not failed, when the user goes to another
chat before it commits: it keeps an already opened row as an ordinary tab, does
not open one still loading, and never restores the chat it started from. The
store's activation epoch tells the two apart. An epoch that a failed open made by
putting the starting chat back (`failed_open_left`) does not count, and a blank chat made by a starting Console or the
neighbour of a closed tab is not the user's choice. An open that fails undoes
only its own switch (`undo_failed_open`), so it never moves a user who has gone
to another chat. A removed row takes its tab along (`remove_restored_row`), but
with no chat in front the repaint is left to the restore that follows: a sync
pass would make a blank chat first, because the app runs tasks eagerly
(TASK-51217).
Runtime shutdown drains the physical read and existing native teardown before
returning cancellation. Detached task/future failures are consumed.

A cold saved owner defaults to its durable conversation ID (including Goal's
sealed iteration binding); conflicting requested IDs refuse. A saved ID that
cannot be a session ID (it is not a widget identifier, starts with the reserved
`_x` marker, or is over 256 characters) gets a fresh session ID on each cold
open. A live session's first persistence retains its original ID. Saved opens
join its existing staged first-identity reservation across SQL commit and native identity/policy
publication without hiding that already-live session from normal controls.
Native new_chat and fork reserve their preallocated durable IDs in the same store
operation before the first commit/copy. They publish their intended settings,
assistant identity and opening draft before observers can return. New-chat local
project controls use the existing native metadata writer in the atomic creation
transaction; fork preserves native non-consenting controls. The disposable fork
view completion projects the ready owner and never rewrites its draft.

`app_served.py` watches the child control connection independently of Canvas
exposure. Genuine parent/control loss closes boot admission and automatic wakes,
marks the Console as tearing down, synchronously fences its already-installed
controller and requests ordinary App exit in a finally block. Native full shutdown
retains the original view and execution lease through ordered project-index,
view-worker and image retirement. Physical cleanup retains the lease on failure
or cancellation; the parent only permits a new host after observing actual process exit. Browser
revocation and Canvas disable do not enter this native shutdown path.

## Command-owned input and exact native controls (ADR-244)

`Chat/console_remote_commands.py::ConsoleRemoteCommands` is the runtime command
adapter for an existing `ConsoleHostIdentity` / `ConsoleTarget`. Its supported
actions are `create`, `open`, `send`, `steer`, `redirect`, `stop`, `subagent_guidance` and
`subagent_stop`, plus exact retained `decision` answers. Unsupported actions refuse. This seam does not select a desktop
tab or construct a second controller. Browser transport wiring and receipt
observation are separate owners.

Send requires text and all five last-confirmed target revisions:
`settings_revision`, `generation_settings_revision`, `context_policy_revision`,
`identity_revision` and `conversation_binding_revision`. It builds a
`ConsoleSessionInputSnapshot` with `input_origin="command"` and a command ID,
empty attachments/prefill, and no staged-RAG launch. Its native source witnesses
remain currentness requirements; desktop typing, prefill, attachment edits and
view changes cannot invalidate or clear this command. Composer snapshots retain
the original complete input comparisons. The same received-turn slot is claimed
with `draft_revision=None`, then the existing checked configuration, hook review,
permissions, native preparation and atomic promotion run under runtime custody.
The synchronous resident configuration proof precedes receipt; complete async
capture still follows the existing Preparing claim. Settings/binding changes
before promotion refuse stale input.

Command origin and its repr-hidden native input witness follow
`ConsoleTurnCustodyRequest` through the existing prompt queue; configuration
changes while queued are rechecked before its claim and native promotion. Command requests capture no desktop prefill and bypass only the queue's
composer rider checks; normal queue revision, context, permission, capacity and
continuation ownership still apply. Native `preserve_composer` behavior protects
drafts and acceptance callbacks through prepared continuations and durable
acceptance. Buddy's existing composer guards remain unchanged.

At the Ask compaction threshold, a phone command uses the native cardless refusal
before durable acceptance. Native cancellation passes `restore_draft=False` for
command input, preserving desktop text and revision even when it changes during
preparation. It does not reconstruct a saved composer afterward. The forecast
still describes only the active desktop composer; admission checks the captured
phone request. Compaction cards and `/compact` remain native desktop controls.

A missing Capture-On request after durable acceptance retains the exact native
TRACE_CALL preparation. Desktop Retry rebuilds from that frozen continuation,
including a phone turn whose tab is no longer selected. Successful rebuilding
consumes only the current controller-created `not_established` failure marker
under the durable lock, with both marker and continuation identities unchanged;
that marker is not a gateway recovery boundary. Unknown or replaced markers and
failed rebuilds retain the pause. Normal native reservation/contact checks still
run. Native Cancel settles DISCARD and honors the captured `preserve_composer`
flag, preserving phone-target and active desktop draft text and revision. These
remain native desktop recovery controls; no phone trace-action API is added.

Validated explicit phone Send issues the existing opaque user-origin proof.
Successful initial queue transfer retains that exact proof in the immutable
request; actual promotion accepts it once. Refused promotion releases it from
both native proof maps while retaining the paused request/body. The retained
request does not preserve reusable archive-recovery provenance after refusal,
and no generic promotion or automatic path reissues it. Native Library policy,
answerability and destination gates still apply independently.

`send()` returns the custody turn ID while it is Preparing. `execute()` returns
body-free `state`, optional `native_id`, and `reason`: Send is `pending`, guidance
is `queued`, accepted Stop is `accepted`, and native refusal is `refused`.
Neither queued guidance nor accepted Stop claims mailbox consumption or physical
worker exit. Main controls use explicit-session `steer_run`, `redirect_run` and
`stop_run`; existing active-tab methods delegate to those native controls. A
remote Stop needs an exact existing turn or live run and cannot stop a successor.


Native speech preparation retains ADR-284 ownership: the same preparation
daemon, service, transcriber and process admission survive logical cancellation
until actual handoff or retirement. Controller maintenance readiness propagates
to the dictation session; failed cleanup and late results remain fenced. Browser
detach only retires its view attachment and does not dispose that owner. Exact
phone Stop controls the selected turn/run, not microphone or model preparation,
and does not claim physical worker exit. Model loading leaves the user's Xet
configuration unchanged. The production progress probe supplies no attributable
transport progress, so opaque native loading has no universal stall deadline.

## Retained remote projection and decisions (ADR-244)

`Chat/console_remote_projection.py::ConsoleRemoteProjection` reads the existing
runtime/store/round owners without a ChatScreen, changing selection, hydration,
or provider construction. Discovery combines live identities with canonical saved
conversation listings; an unhydrated live persisted target pages native metadata
first, then canonical bounded history, including when fleet/decisions remain live.
The history cursor fences that metadata and canonical content revisions; a change
restarts from native metadata with reset. Saved-only history uses the canonical mobile read-only Library adapter.
Each non-null target is checked against host, session incarnation and supplied
turn/run/handle/round identities before reading and again before returning.

Snapshot sections are `chats`, `messages`, `fleet`, `decisions`, and `recoveries`,
with host identity, native `sequence`, `reset_required`, and `next_cursor`. Chat
rows include the five command `expected_revisions`. Pages contain at most 100
rows and 64 KiB; large message text continues at a character offset. Content/scope
revision changes reset continuation. System/automatic instruction bodies, hidden
thinking, quarantined generation text, provider credentials and full DB rows are
excluded. Recovery and unfaithful reviews expose only pending/Open terminal state.

The mobile stream handler in `Web_Server/static/mobile/app.js` treats an ordinary,
flag-free `console.changed` as a refresh hint. It preserves the last confirmed
controls during that refresh so a physical pointer gesture is not lost. It never
confirms a target or clears uncertainty from a hint. A `reset`, including
`console.changed` with `payload.reset_required === true`, and disconnect/errors
still invalidate confirmation immediately. Native target/ticket checks and the
five-revision Send fence remain authoritative when dispatching commands; no
command is queued for later dispatch or automatically replayed.

`InterruptRoundHost.remote_rounds` snapshots native ownership under its lock and
formats outside that lock. Ordinary tool approval summaries share the native
pure `Chat/approval_review.py` destination-first, bounded redaction policy with
the terminal card; phone serialization/redaction failure hides the review and
refuses answers. Raw shell, hook/skill/worktree/chat-create and project instruction
confirmations remain unsupported pending terminal reviews. Ordinary approvals
and validated user questions resolve through their original kind-specific native
resolvers; exact kind/session/incarnation/run/round scope and bounded completed
outcomes preserve one original winner. No remote policy grants or hook bypasses
are added.

Answerability belongs to a registered live subscription and an exact rendered
round. Registration is capped at 64 clients and rendered-round claims at 100.
Snapshot reads grant no answerability. Disconnect releases only that client's
claims, so another phone's visible round keeps its native human-input clock
answerable. Resolution and runtime disposal remove claims; native clock refresh
matches the rendered round, not merely the session/kind. The serving parent
supplies authenticated subscription IDs and disconnect/revocation wiring.

Saved first-identity observer registration and producer terminal outcome/removal
share the existing preparation RLock. The operation records failure even before an
observer Future is allocated; callbacks are delivered outside that critical
section. Manual Save, durable publication/discard/retirement use the same handoff.
Joined Character presentation carries the exact session, incarnation and durable
binding to final publication; failed noncreator cleanup cannot remove that owner.

## Fresh-profile tokenizer availability

The active custom-tokenizer service lives in `Chat/custom_tokenizers.py`: it owns
installed tokenizer mappings, token counting and admitted artifact writes.
`Utils.custom_tokenizers` aliases that same module object for existing callers;
manager/availability rebinding and native function globals share one namespace.
Reload through either path reloads the canonical service in that same object.

The token counter asks `custom_tokenizers_available()` before entering the custom
tokenizer tier. With no cached manager, the availability probe uses the native
pinned directory seam and no-follow stat to prove that the default tokenizer
root or mappings file is absent. Definite absence returns false without creating
a directory, manager or storage lease; it is not cached. Existing mappings and
uncertain/unsafe paths retain the original admitted manager path and errors.
Explicit manager construction, installation and mapping writes retain their
existing admission and pause behavior. A fresh unseeded served profile reached
the provider and completed its phone continuation with the tokenizer directory
still absent; see the [qualification packet](../superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md).


The served presentation boundary supplies the stock compact-model metadata loader
to the native remote-command owner. Explicit Send runs it through the existing
controller/runtime preparation-read observers, rechecks the exact target and all
five revisions, then uses the unchanged cold source-capsule checks. The loader
imports the original widget module without mounting a widget or opening a trust
service. A command owner without this presentation dependency refuses Send;
projection, Stop and other non-Send controls do not need it.

Library outcome display reads include the native session incarnation in their
cache/request identity. Saved chats retain stable canonical session IDs across
close and reopen (except where the saved ID cannot be a session ID), so the ID
alone cannot identify a restored owner. A new incarnation rereads trajectory
records; unchanged incarnations keep the existing read coalescing and worker retirement. During a fresh off-loop read the prior
projection may remain visible until the new read lands.
