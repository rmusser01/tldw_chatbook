# Chatbook modularity and maintainability implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Console changes locally testable, reduce dependencies that run against the layer map, and give each high-change subsystem a clear owner for its state and failures.

**Architecture:** Keep the existing Python application and four layers. Push decisions into the services that own them, pass explicit inputs at boundaries, and leave screen lifetime, durable storage and runtime authority with their existing owners. Reuse the existing service bundle, panel registry, tool catalog and agent loop.

**Tech Stack:** Python ≥3.12, Textual 8.x, SQLite with FTS5, pytest, Hypothesis, the existing standard-library AST checks, Ruff and mypy.

**Spec:** [October architecture review](../../QA/architecture-review-2026-10-25/report.md) and [original remediation roadmap](2026-10-25-architecture-review-roadmap.md), reconciled against [remote dev at 8a51e84cb6](https://github.com/rmusser01/tldw_chatbook/commit/8a51e84cb6f3810b34d224165e6ba5ed90a1fde7) on 2026-12-31. The [baseline and ownership inventory](../qa/2026-12-31-refactoring-baseline.md) links the task files at that commit, maps the import exceptions and records how to reproduce the measurements.

## Global Constraints

- ADR required: no
- ADR path: N/A
- Reason: this roadmap orders existing decisions and proposes work for review. No new interface, policy, storage format, CI gate or runtime choice is approved here.
- For each implementation task, read its Markdown and applicable ADR first. Record the ADR check in its plan after moving it to In Progress. Add or amend the relevant ADR **before** a new cross-module contract, state owner, durable boundary, gate or tool choice. Link it from the task, implementation plan and notes. The explicit ADR-250 amendment in phase 1 is required.
- Use one PR per independently verifiable behavior or pure move. Keep fixes, mechanical moves and interface changes separate. Keep the original public entry points until consumers, tests and compatibility obligations are accounted for.
- No new runtime dependency, schema migration, route change, provider behavior change, or alternate UI migration is part of this work. Protect ADR-097 boot budgets and ADR-385's app-free service direction. Read the design language and component patterns before UI edits. Rebuild generated CSS only from sources.
- Use targeted tests. A full sweep requires explicit user opt-in. Use scratch profiles, deterministic providers and real SQLite. Use two file-backed connections for concurrency and reopen tests. Never use a real profile for destructive experiments.

## Review Focus

1. A service is replaced while a turn is held. The turn refuses dispatch before contacting the provider (§1).
2. Stop, navigation or a failure lands on either side of durable acceptance. The draft, queue entry and reply settle exactly once (§2).
3. A retrieval result lacks workspace eligibility or source metadata. Retry and initial send preserve the same provenance and restrictions (§3).
4. A selection changes while a worker completes, or a category is left with an unsaved draft. Focus and edits stay with their rightful owner (§4).
5. A write conflicts, rolls back or is retried after reopen. Version, search results and sync evidence agree with committed state (§5).

---

## What to start

**Start with the in-flight Console custody change [#4343](https://github.com/rmusser01/tldw_chatbook/pull/4343).** The next implementation is TASK-36947.4.3 once its prerequisite lands. In parallel, validate TASK-38734, prepare the Library fixture audit under TASK-41759 and review draft [#4208](https://github.com/rmusser01/tldw_chatbook/pull/4208). None of those needs a second implementation.

The Console controller and screen each changed in 14 of the last 100 first-parent commits. Together they appeared in 22. A single submission method spans 2,289 lines. Shrinking the number of collaborators and giving each transition one owner comes before splitting that method.

| Phase | Deliverable | Starts after | Exit evidence |
|---|---|---|---|
| [0](#phase-0-reconcile-the-board-and-make-the-baseline-reproducible) | Reconciled scope and baseline | Now | Every candidate has a current owner or an explicit gap |
| [1](#phase-1-finish-console-service-injection) | Console services and custody | 0 | Controller works without an app reference, swap refusals preserved |
| [2](#phase-2-give-console-operations-a-single-owner) | Submission, reply and run orchestration | 1 for shared controller work | Phase tests plus equivalent direct, agent and recovery runs |
| [3](#phase-3-remove-dependencies-in-measurable-batches) | Dependency direction and import cycles | 0, serialize shared Console edits with 1–2 | Removed edges verified separately from rank changes |
| [4](#phase-4-finish-the-screen-extractions) | Library, Settings and screen ownership | 0, coordinate shared wiring with 1–3 | Real controller tests and fewer screen callbacks and category branches |
| [5](#phase-5-extract-data-access-behind-existing-contracts) | Data, configuration and client boundaries | 0, after affected contracts in 3 | Transactions and public behavior unchanged |
| [6](#phase-6-improve-everyday-code-quality-in-every-phase) | Error handling, static checks and remaining large modules | Start in 0, continue through every phase | Each reduction survives remeasurement and a regression test |
| [7](#phase-7-decide-whether-each-change-earned-its-complexity) | Reassessment and next queue | After each delivery group | Before/after evidence, named residuals, no duplicate work |

Phases indicate dependency order, not release dates. Only serialize changes sharing an owner, constructor, transition or generated baseline. Avoid a long-running integration branch. Rebase the next change on the result actually merged into `dev`.

### Ownership rules

**Continue** means use the listed task and its acceptance criteria. **Coordinate** means related work overlaps files or behavior. **Gap** marks work that lacked a matching ticket at review time. The [filed task index](#filed-tasks) now maps these gaps to TASK-78300 through TASK-78364. Use those records and check the live board and open PRs before starting. If scope changes, update the existing acceptance criteria first.

Of the 13 original workstream parents, 11 are Done. TASK-36947 and TASK-36951 remain open. The separate Settings parent TASK-1378 is open. Do not replay the original roadmap from phase one.

| Reuse as completed work | What still needs attention |
|---|---|
| TASK-36941, TASK-36942, TASK-36943 | Keep the corrected record, size and import checks. Verify old failure reports against current code. |
| TASK-36944, TASK-36945, TASK-36946 | Preserve Provider_Contract, the configuration extractions and registry-driven presets. The Agents boundary test still permits 29 specific pairs. |
| TASK-36947.2, TASK-36947.3, TASK-36947.5, TASK-36947.6, TASK-36947.7, TASK-43107 | Use the bundle, RAG service injection and shared profile openers. Finish the controller consumer. |
| TASK-36948, TASK-36949 | Keep owner registration, the ChatScreen unsaved-state probe, LearningRepository and existing sync/semantic ports. Other screens and DB aggregates remain. |
| TASK-36950 | Keep LoopState, the phased loop, dispatch table and AgentRunTools. Focus on setup and completion still inside the service. |
| TASK-36952, TASK-41757, TASK-36953 | Media already has a typed host. Client protocols already exist. Reduce remaining callbacks, large implementations and internal dependencies. |
| TASK-1378.1, TASK-1378.2, TASK-38600, TASK-45706 | Extend the existing panels and quality checks. No second registry, linter or typechecker. |

## Phase 0. Reconcile the board and make the baseline reproducible

- [ ] **Continue the existing governance work.** Read TASK-32809 and its children before touching budgets. Reproduce TASK-32463, TASK-34663, TASK-35309 and TASK-36960 against the candidate base. The five selected architecture files passed at this snapshot. Record stale reports on their own tickets. Do not raise ceilings or close historical tasks solely because today's check is green.
- [ ] **Resolve actual duplication.** TASK-34829 explicitly identifies itself as a duplicate of TASK-32013. Follow TASK-32013 for the remaining reverse name-binding census. Verify the live controller uses every expected name and the inventory covers every name used. TASK-41759 owns the moved fixture debt. Keep TASK-31650 for the cross-controller patch audit. Check TASK-32170 against the handlers already moved before scheduling any of its historic 20 rows.
- [ ] **Separate failing tests from moves.** Check TASK-36478.1 and TASK-41960 for Console and TASK-32199 for Library. Reproduce each affected node alone and with its nearest neighbors on the same interpreter and profile. Record the same failure on the base or fix it before moving its code. A test that patches the old module must fail when its replacement is deliberately broken.
- [ ] **Freeze the comparison.** Capture the SHA, dependency versions, counts, owner, open PRs and command results using the companion inventory. For a touched area, record its source methods, readers, writes, patch sites and entry points. Run existing user-path tests before changing ownership.

### Per-PR procedure

1. Pin current behavior with a focused test. For a pure move, show green on the old path and red when a controlled fault is introduced. For a missing property, show the new assertion failing on the base for the expected reason.
2. Change one owner. Run its focused tests, the listed cross-boundary tests and the relevant architecture guards. Prove the production caller uses the new path. Preserve failure and cancellation behavior as well as success.
3. Recheck counts after rebase. Update the affected architecture document, justified shrinking baselines and task evidence in the same PR. Review the diff and commit that slice independently. Revert that slice if a behavior, boot or authority check regresses. Never compensate by weakening the assertion.

All production paths below are relative to `tldw_chatbook/`. Commands run from the repository root. Proposed new files are marked **new**.

## Phase 1. Finish Console service injection

**Continue TASK-36947.4 under TASK-36947.** The owner's approved option (a) takes custody's app identity from `ConsoleRuntime`. [#3476](https://github.com/rmusser01/tldw_chatbook/pull/3476) closed unmerged. Use its scans as reference only. TASK-36947.4.1 already supplied the test factory. Preserve ADR-036, ADR-230, ADR-250 and ADR-336.

| Order | Existing owner | Change and proof |
|---|---|---|
| 1 | TASK-36947.4.2, #4343 | Verify the PR against the current runtime and ordinary-turn paths. Hold a turn, replace the runtime app, MCP service, workspace registry or config object independently. Each case must refuse, with zero provider calls. Remove each comparison temporarily to prove its test detects the change. |
| 2 | TASK-36947.4.3 | At both controller construction sites pass the frozen `ConsoleControllerHost` specified by the task. Resolve members from real `app_services.py` slices. Use narrow callbacks for live capabilities. Move late app patches to the shared factory. Verify host identity, absence of rebinding and the no-host path. |
| 3 | TASK-36947.4.4 | Change `Chat/console_interrupt_rounds.py`, fleet wake and screen/widget readers to use the host. Test answerable and unavailable approval, question, skill, worktree and fleet flows. Keep decision clocks and cancellation semantics. |
| 4 | TASK-36947.4.5 | With TASK-43107 already complete, remove retained app references in recovery, fleet attention and the kill switch. Walk the runtime-built controller between turns. A deliberately captured app must fail the check. Retain replacement detection. |
| 5 | TASK-36947.4.6 | Remove `controller.app` and last assignments. Run production and test scans, then a separate held-turn object walk. Name the exact permitted custody references. Check mobile resume. Update `Docs/Architecture/console.md` and amend ADR-250 sections 1 and 7 with the recorded ruling before changing the contract. |

- [ ] Finish the five rows in order, one independently verified change per existing child. Reconcile parent criteria with the documented custody exception. Do not generalize that exception to the idle controller.
- [ ] Check `Chat/console_runtime.py`, `Chat/console_chat_controller.py`, `UI/Console_Modules/wiring.py` and launch-wake construction together. A navigation change must not cancel an accepted turn or cause it to read a replacement screen.
- [ ] Coordinate `app_services.py` edits with [#4357](https://github.com/rmusser01/tldw_chatbook/pull/4357) for Logs (TASK-48349 on the PR branch) and [#4569](https://github.com/rmusser01/tldw_chatbook/pull/4569) for host lifetime. Keep their work separate. Reuse the app-free service approach for subsequent extractions per ADR-385 and TASK-46013.

```powershell
python -m pytest -q Tests/Architecture/test_application_services_bundle.py Tests/Architecture/test_app_string_lookup_census.py Tests/Architecture/test_chat_code_identity_ratchet.py
python -m pytest -q Tests/Chat/test_console_ordinary_tree.py Tests/Chat/test_console_optional_app_services.py Tests/Plugins/test_owned_hook_acceptance.py Tests/UI/test_console_runtime_ownership.py
```

**Exit** when no caller or test needs the controller's app, the idle walk is clean, the held-turn exceptions match the decision and the swap tests still fail closed.

## Phase 2. Give Console operations a single owner

### 2A. Remove controller plumbing first

**Continue TASK-36951.** Serialize the first two moves through `ConsoleChatController.__init__`. Their tickets have no formal dependency on each other. TASK-36951.3 explicitly depends on TASK-36947.4. The counts here are measured on the current code.

- [ ] **TASK-36951.1.** The `InterruptRoundHost` call has 126 keywords, 90 beginning with `read_controller`. List each dictionary and its lifetime, then let the host own round state under the existing lock. Keep session selection, clocks and policy external. Assert queue order, park/resume, cancellation, shutdown and two simultaneous sessions. Pin and lower constructor width as the task requires.
- [ ] **TASK-36951.2.** `ConsoleCompactionPreflight` in `Chat/console_context_compaction.py` gets 69 keywords, including 41 global readers. Import stable collaborators at their use site and pass one typed view of controller state. Retarget patches. A refused send must keep the held message and an accepted one must consume it once. Coordinate [#4645](https://github.com/rmusser01/tldw_chatbook/pull/4645).
- [ ] **TASK-36951.3.** `Chat/console_agent_bridge.py` currently gives `run_reply` 87 keyword-only parameters. Proposed signature for contract review is `run_reply(self, request: ConsoleAgentReplyRequest) -> tuple[str, RunOutcome]`. Group immutable per-attempt inputs by responsibility. Keep live cancellation, clocks and output sinks live. Pin omitted versus explicit values, create the request once at each real caller including `Chat/console_agent_reply.py`, and test direct, queued, maintenance and resumed entry points. Do not hide the same parameter list in a generic dictionary.

### 2B. Separate the send lifecycle without moving its authority

**Gap.** Plan the following as separate small tasks after checking TASK-34563.9 and TASK-34563.16 for overlapping capture and history work. Preserve the current `_submit_draft_body(...)-> ConsoleSubmitResult` contract, `ConsoleTurnPreparation` transitions, and controller/store ownership. ADR-230 distinguishes receiving input from durable acceptance. ADR-336 keeps runtime custody above the screen. ADR-345 governs hook ordering.

- [ ] **Pin the transition table.** Add **new** `Tests/Chat/test_console_submit_phase_boundaries.py`. Drive the controller with a recording provider and controllable barriers at the actual awaits. Assert the draft revision, queue disposition, durable rows, hooks, visible pending state, evidence release and provider calls for each row below. Run the same cases for direct and agent dispatch where applicable.
- [ ] **Extract admission and preparation.** In `Chat/console_chat_controller.py`, separate draft validation, hook refusal, configuration capture and evidence preparation at the existing transition points. Reuse `Chat/console_turn_preparation.py` and `Chat/console_library_preparation.py`. Keep validation order, submission origin and per-attempt identity. A resumed hold must not submit an extra turn.
- [ ] **Isolate the durable decision.** Leave writes inside the existing acceptance and rollback owners. Give the caller one explicit outcome for refused, paused, committed or recovery-required paths using existing result types. Fault immediately before and after commit. Never run pre-commit cleanup on a committed turn.
- [ ] **Separate dispatch and settlement.** Keep provider selection, streaming/non-streaming fallback, retry, completion and cancellation in the appropriate existing owners. Test visible reply placement after a branch switch and retry after reopen. Use TASK-33621.72 for the temporary-chat dispatch indicator. Coordinate [#4661](https://github.com/rmusser01/tldw_chatbook/pull/4661), [#4662](https://github.com/rmusser01/tldw_chatbook/pull/4662) and [#4688](https://github.com/rmusser01/tldw_chatbook/pull/4688).
- [ ] **Narrow the store.** Start with the dispatch-recovery query and claim methods in `Chat/console_chat_store.py`. Extract pure presentation/eligibility calculations first. Keep claim/release, queue writes and currentness checks serialized in the store. Race two callers against one recovery record. Only one may claim it. Tackle branch projections in a separate PR using the existing tree tests.

| Injected event | Observable result |
|---|---|
| Refusal or Stop before acceptance | No dispatch or committed assistant reply. Preserve the appropriate draft, hold or queue entry and release transient leases. |
| Navigation while blocked on approval | The runtime retains the turn. The decision returns to the right session. A hidden view cannot supply new intent. |
| Failure after acceptance, before dispatch | One committed turn, no duplicate history. Existing recovery policy determines whether retry is offered. |
| Provider error after partial output | Same trace and terminal outcome as base. Never replay an uncertain external call automatically. |
| Late completion after switching branches | Reply remains attached to the original message and branch. The current composer remains untouched. |

### 2C. Simplify agent setup, completion and screen wiring

- [ ] **Gap, native preparation.** Split `Chat/console_agent_preparation.py::_prepare_native_reply` at existing responsibilities. Move progress and step observation first, then child settlement, then plugin lifetime setup/teardown. Use explicit per-run state. Preserve context manager unwind order on partial acquisition and cancellation. Repeat with [#4051](https://github.com/rmusser01/tldw_chatbook/pull/4051) and [#4314](https://github.com/rmusser01/tldw_chatbook/pull/4314) accounted for.
- [ ] **Gap, agent service.** In `Agents/agent_service.py::_run_one`, separate schema discovery/loading, tool invocation and continuation finalization in that order. Feed the existing `LoopDeps` and `Agents/agent_run_tools.py`. Assert equal advertised tools, denial paths, budgets, child IDs, persisted step order and terminal events. Keep `Agents/agent_runtime.py` free of new service imports. Coordinate workflow tool checks with TASK-34100.5.3.3.1.
- [ ] **Gap, screen.** First extract the conversation-settings return lifecycle from `UI/Screens/chat_screen.py`, including claim, stale return, focus and teardown. Then split `UI/Console_Modules/wiring.py::build_console_controllers` by the collaborators it constructs. Keep Textual events and focus in the screen. Preserve the bare-screen and attach/detach safeguards from TASK-23144 and TASK-28029. A worker completing after unmount must not update a new session. Coordinate TASK-38721 on test coverage.

```powershell
python -m pytest -q Tests/Chat/test_console_interrupt_rounds.py Tests/Chat/test_console_compaction_ask_hold.py Tests/Chat/test_console_compaction_gate.py Tests/Chat/test_console_agent_bridge.py
python -m pytest -q Tests/Chat/test_console_send_gate_queue_race.py Tests/Chat/test_console_turn_preparation.py Tests/Chat/test_console_close_during_durable_postcommit.py Tests/Chat/test_console_dispatch_recovery.py Tests/Chat/test_console_dispatch_recovery_relaunch.py Tests/Chat/test_console_chat_store_tree.py
python -m pytest -q Tests/Agents/test_agent_service.py Tests/Agents/test_agent_service_on_step.py Tests/Agents/test_agent_runtime.py Tests/Architecture/test_agent_runtime_import_footprint.py Tests/Architecture/test_console_controllers_define_their_self_attributes.py Tests/Architecture/test_bare_chat_screen_shells_wire_their_controllers.py
```

**Exit** when the main methods read as ordered calls over explicit inputs, every extracted responsibility has its own direct tests, the matrix passes through real callers and each complex function targeted for simplification has fewer branches without introducing another equally complex owner. Compare input-to-echo and first reply on the same profile and chat length with `Tests/Performance/test_console_send_wall_clock.py`.

## Phase 3. Remove dependencies in measurable batches

There are three different measures. The layer test permits **148** upward source/target/kind rows. The Agents/Chat guard permits **29** same-layer pairs under a different rule. The import graph puts **1,545 of 3,460 modules** in one strongly connected component, meaning each can reach the others through some import path. The counts cannot be added. A rank correction can lower the first count without removing any dependencies.

- [ ] **Continue TASK-38734.** Verify the current outbound dependencies of `Provider_Contract/` and `provider_registry.py` before applying the task's rank change in `Tests/Architecture/test_layer_direction.py` and `Docs/Architecture/layer-map.md`. Prove an added higher-layer import still fails. Retire exactly the three justified DB rows if the proof holds. Record these as reclassified. If the package now loads higher-layer services, resolve that dependency before changing rank.
- [ ] **Gap, retrieval evidence.** Move `build_library_rag_evidence_bundle(results: Any, *, query: Any) -> EvidenceBundle` and only its pure helpers from `UI/Views/RAGSearch/search_handoff.py` to **new** `Library/library_rag_evidence.py`. Preserve ADR-024. Retarget `Chat/console_chat_controller.py`, `Chat/console_library_preparation.py` and `Library/library_rag_answer_service.py`. Keep view payload builders in the UI. Compare bundles field by field for local/server results, absent scores, stale membership and unknown authority. Keep the keyword-backed snippets from TASK-44146. Check [#4502](https://github.com/rmusser01/tldw_chatbook/pull/4502) first. Retire the three real upward references. A fresh import of the builder must not import a screen.
- [ ] **Gap, app wiring.** Trace the five-module cycle around `app_service_wiring.py`. The Calendar, Kanban, Skills and Collections wiring modules reach back through `_source_wiring`. Start with Calendar. Identify the exact factories read, pass them from composition or import their existing lower-level definitions, then repeat one module at a time. Keep lazy initialization and test patch targets observable. Enumerate the second, two-module cycle from the graph and apply the same test before cutting it. Do not convert imports to dynamic strings.
- [ ] **Gap, Agents and providers.** Start with the shared endpoint lookup used by DeepSeek, Groq, Mistral, OpenRouter and the general API module. Preserve ADR-179 and all custom endpoint behavior. Move only pure identity/endpoint data into the registry or contract layer. Pass runtime configuration from composition. Next handle request shapes, history budgets and tool policies in separate changes. For each, remove the last use, lower `FROZEN_CONSOLE_IMPORTS` and prove the reverse dependency has not moved elsewhere.
- [ ] **Continue TASK-38723** for remaining compatibility aliases. Inventory static, lazy, string-based, monkeypatch and supported external paths first. Retain a documented compatibility export if still needed. **Recheck TASK-38414** against current shutdown ownership. The six old `Utils.app_shutdown` entries are absent from the snapshot's allowlist. Use the shutdown test to distinguish resolved imports from a remaining behavior bug.
- [ ] **Process the [remaining owners](../qa/2026-12-31-refactoring-baseline.md#upward-imports-by-source)** by source family. Domain-to-UI dependencies get a view-free type, projection or caller-supplied action. DB-to-service dependencies get a caller-supplied value or existing coordination port. For config and runtime policy, separate pure defaults from startup and persistence. Defer compatibility-only exceptions with a specific consumer and retirement condition. Record each removed edge and the effect on the largest component.

```powershell
python -m pytest -q Tests/Architecture/test_layer_direction.py Tests/Architecture/test_agents_chat_boundary.py Tests/Architecture/test_app_extracted_patch_targets.py Tests/Architecture/test_agent_runtime_import_footprint.py
python -m pytest -q Tests/Library/test_library_rag_answer_service.py Tests/UI/test_library_rag_handoffs.py Tests/Chat/test_console_automatic_library_preparation.py
python -m pytest -q Tests/Calendar/test_calendar_app_wiring.py Tests/Library/test_collections_capture_app_wiring.py Tests/App/test_app_shutdown.py Tests/Chat/test_provider_endpoint_contract.py Tests/Chat/test_console_provider_endpoints.py
```

**Exit for the first batch** when the six named rows are accounted for separately, the selected wiring cycle is broken and at least one same-layer dependency family has been removed. With no intervening changes, 148 becomes 142. Report real removals, rank changes and net graph size independently. **Longer-term exit** requires no unexplained upward exceptions, no multi-module top-level cycles, and a decreasing absolute size and share of the largest executable component over successive batches. Do not claim success from package growth alone.

## Phase 4. Finish the screen extractions

### 4A. Library

Read [the Library decomposition recipe](../../../backlog/docs/library-decomposition-recipe.md), especially ownership, patching, move verification, rollback and size governance. Preserve the selected row, unsaved editor state and return destination. Matrix tests must exercise real controllers with typed stand-ins and the mounted screen.

- [ ] **TASK-41759 first.** Count current unbound `LibraryMediaController` calls separately from unbound `LibraryScreen` calls. Use `UI/Library_Modules/library_media_controller.py::LibraryMediaHost` and the stand-in test from TASK-36952.4. Replace per-field callbacks with the existing state owner where possible. Re-pin after each test family. Meet the ticket's below-151 criterion without transferring calls to another fake.
- [ ] **TASK-41758 next.** Re-measure the media module, now 12,501 lines. Use its existing browse and Trash controllers. Move find/handoff, mutation interlock, selection, analysis and reader/return behavior in reviewable clusters. Keep names working and record the allowed token changes in the task notes and the pure-move commits in `.git-blame-ignore-revs`. The ticket's ceiling is 5,313 lines per media controller module. A file split with back-references still needs ownership work.
- [ ] **TASK-41760 and TASK-31650.** Prove each remaining import is unused or required by a compatibility reader. Check both directions of the patch inventory. Coordinate focus changes with [#4679](https://github.com/rmusser01/tldw_chatbook/pull/4679) and [#4525](https://github.com/rmusser01/tldw_chatbook/pull/4525). Simulate the user moving focus during a save or Trash refresh.
- [ ] **Gap, Notes next.** Trace reader projection and selection in `UI/Library_Modules/library_notes_controller.py` and `UI/Screens/library_screen.py`. Retarget fake tests first, then move one coherent behavior and its local state at a time. Leave shared reader allocation and navigation in the shell. Respect [#4669](https://github.com/rmusser01/tldw_chatbook/pull/4669), [#4618](https://github.com/rmusser01/tldw_chatbook/pull/4618) and TASK-41806. Keep reconciliation, conflict choices, journal recovery and write ownership in Notes.
- [ ] **Remaining Library clusters.** Rank by measured callbacks and recent changes. Apply the same process to Prompts, Conversations, Search/RAG, Skills, Ingest, Collections and Export only where a screen still owns behavior. Resolve TASK-23152 and TASK-32105 evidence before moving prompt paths. Verify the actual patched name receives the call.

```powershell
python -m pytest -q Tests/Architecture/test_library_media_wiring.py Tests/Architecture/test_library_notes_wiring.py Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_library_support_layer_surface.py
python -m pytest -q Tests/UI/test_library_media_controller_stand_in_host.py Tests/UI/test_library_multiselect_media.py Tests/UI/test_library_media_reader_flow.py Tests/UI/test_library_media_trash.py
python -m pytest -q Tests/UI/test_library_notes_reader.py Tests/UI/test_library_prompts_canvas.py Tests/Architecture/test_screen_size_ratchet.py
```

**Exit** when the targeted behaviors run without constructing a LibraryScreen, the 353 constructor lambdas and 540 unbound screen references fall, and no equivalent debt appears on controllers. Include any extracted wiring builder in the count. Compare click-to-paint and focus after recompose on the same fixture.

### 4B. Settings and other destinations

- [ ] **Continue TASK-1378.** Inventory the 194 category comparisons. `UI/Settings_Modules/category_panels.py` already registers Network, Providers & Models and Speech/TTS. Only the first two have zero-comparison assertions. Check Speech's remaining branches before considering it complete. Coordinate the registry with [#4617](https://github.com/rmusser01/tldw_chatbook/pull/4617).
- [ ] **One category per PR.** Start with a small remaining category such as Workspaces after verifying actual branches. Pin render, search, scope, dirty count, save failure, revert, return focus and navigation. Implement the existing `SettingsCategoryPanel` methods in a focused sibling, register it and remove obsolete comparisons. Test both enum and string IDs. Repeat for simple categories, then draft-heavy ones and finally shared storage/config controls. Keep ADR-303 save models and public copy constants intact.
- [ ] **Continue TASK-43114, TASK-43115, TASK-43116 and TASK-43118** where they apply. Reproduce backup blocking and unsaved dialogs on a scratch profile. Confirm the recorded owner decision for ambiguous leave behavior before changing it. Use the TASK-36948.3 public probe pattern for remaining owners. Preserve unknown-state handling under ADR-126.
- [ ] **Gap, remaining destinations.** After each area's behavior is stable, apply the same test-first sequence to `UI/Screens/personas_screen.py` and `UI/Screens/watchlists_collections_screen.py`. Separate selection/editor projections from persistence and background scheduling. Coordinate any host-service work with ADR-385 first. Keep the screen as the Textual adapter.

```powershell
python -m pytest -q Tests/UI/test_settings_category_sweep.py Tests/UI/test_settings_workspaces_category.py Tests/UI/test_settings_save_commit_models.py Tests/UI/test_settings_pending_save_drafts.py Tests/Architecture/test_module_size_ratchet.py
python -m pytest -q Tests/Backup_Recovery/test_unsaved_editors.py Tests/Architecture/test_participants_public_names.py
```

**Exit** per category requires zero category-specific branches in the coordinator for the migrated behavior, a lower measured comparison ceiling and unmodified save semantics. Complete TASK-1378 only after its full targeted Settings checks pass and the screen coordinates the registered owners.

## Phase 5. Extract data access behind existing contracts

### 5A. Persistence

- [ ] **Use the completed TASK-36949 work as the model.** Trace the current transaction from `DB/ChaChaNotes_DB.py::CharactersRAGDB` through `DB/learning_repository.py`. Inventory nested calls, connections, FTS triggers, soft deletion, version checks, sync and semantic revision callbacks. Preserve the caller's transaction and error types. Coordinate schema-sensitive changes with [#4673](https://github.com/rmusser01/tldw_chatbook/pull/4673). No migration or schema bump is justified for a pure move.
- [ ] **Gap, character cards first.** Start with bounded page reads, then single-item reads, then create/update and delete/restore in separate PRs. Proposed **new** `DB/character_repository.py` follows `LearningRepository(db)`. Preserve the public facade, including `add_character_card(card_data: Dict[str, Any]) -> Optional[int]`. Compare results through the facade and repository, including stable page ordering and stale versions. Do not give a repository a second connection or independent commit.
- [ ] **Gap, next aggregates.** Repeat for notes, conversations and message-tree queries in that order, rechecking whether an existing store already owns each operation. Keep cross-aggregate writes under one transaction. Start with reads where the owner is unambiguous. Leave schema migration dispatch and established sync intent ownership in place.
- [ ] **Continue TASK-34896, TASK-34897, TASK-34905 and TASK-32808.11** for overlapping connection helpers, producer lifetime, transaction managers, validation and draining. Reproduce existing nesting and read-only enforcement before consolidation. Avoid changing transaction policy in the same PR as a repository extraction. Reconcile TASK-45919, TASK-45923 and TASK-41039 if the affected DB tests fail at base.

**Failure matrix:** write then roll back the outer transaction, update with a stale version, delete then restore, search before and after commit, retry on a freshly opened connection, and force a conflict from a second connection. Inspect rows, FTS hits and sync/semantic effects after reopen. Reverting a delegation must never require reverting user data.

```powershell
python -m pytest -q Tests/ChaChaNotesDB/test_learning_repository_transactions.py Tests/DB/test_character_cards_paging.py Tests/DB/test_semantic_guard_transaction_boundaries.py
python -m pytest -q Tests/DB/test_fts_soft_delete_index_witness.py Tests/DB/test_search_conversations_fts.py Tests/DB/test_character_conversation_selected_branch_fts.py Tests/ChaChaNotesDB/test_chachanotes_db_properties.py
```

### 5B. Configuration and server client

- [ ] **Gap, configuration.** In `config.py::_load_settings_uncached`, characterize defaults, TOML, legacy overlays, environment precedence, malformed input and last-known-good reload. Isolate normalization by section using existing config-safe helpers. Keep source selection, lock ownership, persistence and publication at the boundary. Verify no eager feature import, repeated read, credential logging or lost in-memory edit. Preserve TASK-22223 and coordinate TASK-33276.
- [ ] **Gap, API client.** Keep the TASK-36953.1 narrow client protocols. Start with the chat-conversation family in `tldw_api/client.py`. Separate request construction and response translation from the shared transport. Keep the existing public signatures, error mapping, pagination, transport ownership, authentication and retry semantics. Use recording transports to compare path, method, payload and cancellation. Coordinate TASK-33277 on construction latency. Repeat by endpoint family only after this passes.

```powershell
python -m pytest -q Tests/test_config_load_settings_table_guard.py Tests/test_config_last_known_good.py Tests/test_config_hot_reload.py Tests/test_config_console_defaults.py
python -m pytest -q Tests/Architecture/test_server_service_client_protocols.py Tests/tldw_api/test_chat_conversation_client.py Tests/tldw_api/test_chat_conversation_schemas.py
```

**Exit** when facade callers require no changes, isolated tests prove the new owner, durable and transport tests agree with the base, and a fresh import respects the layer and startup budgets.

## Phase 6. Improve everyday code quality in every phase

### 6A. Make error handling intentional

- [ ] **Continue the specific cases first.** Reproduce TASK-42254 on shutdown cancellation, TASK-43109 on late stream cleanup and TASK-23152 on prompts sync. Trace the current logging site before editing. A stale ticket or moved log message is not proof a handler still swallows errors.
- [ ] **Gap, inventory the rest.** Group broad catches by effect. Prioritize data loss, stuck work, cancellation, permission decisions and false success before cosmetic fallbacks. Start a small UI pilot in `Widgets/enhanced_file_picker.py`, which has 23 `except Exception` handlers whose only statement is `pass`. For each, record expected failures, whether the operation can continue and who reports failure.
- [ ] Catch expected types at the narrowest operation. At legitimate isolation boundaries keep broad containment with a specific fallback and redacted context. Preserve exception causes where safe. Never dump provider requests, secrets, private paths or untrusted content into logs. Leave an intentional best-effort fallback documented and tested. Verify both the expected failure and an unexpected defect. Do not replace every silent catch with a toast.
- [ ] For repeated code, continue TASK-32808.9 and TASK-32807.6. Consolidate only matching semantics and lifetimes. Use descriptive domain names, annotate changed public APIs and explain invariants in docstrings. Keep existing externally supported names.

### 6B. Reduce static debt using the existing gates

| Work | First slice | Accept when |
|---|---|---|
| Ruff, ADR-355 | Review draft [#4208](https://github.com/rmusser01/tldw_chatbook/pull/4208) (TASK-45705 on the PR branch) before adding gate changes. Triage PLE1205 logging arguments, B023 callback capture and ASYNC240 blocking path operations before mechanical batches. | Zero F findings under the existing exemption. No rising rule count or new blanket suppression. Lower the checked-in counts with proof. |
| Ruff follow-through | Review B904 exception chains and B905 mismatched iterable lengths case by case. Test deliberately unequal lengths. | Intentional truncation stays intentional. Required pairing rejects mismatches. Error messages remain safe. |
| mypy, ADR-429 | Continue TASK-300. Burn down the existing kernel, DB, app services and Agents scope in small owner batches. Start with return types, optional members and service protocols. | File/code counts fall without broad ignores, blanket casts or wider Any. Preserve the pinned gate's existing scope and exclusions during fixes. |
| Type coverage | Add clean contract modules first, then one Chat, Library, provider or UI family at a time. Follow ADR-429's scope process and record any necessary amendment. | Report newly covered files and remaining uncovered areas separately. TASK-300 stays open until its project-wide criteria are met. |

Use the CI versions at the reviewed head, Ruff 0.16.6 and mypy 2.3.0, or the versions pinned by the eventual merge base.

```powershell
ruff check tldw_chatbook --select F --output-format concise
python Tests/lint/ruff_gate.py
python Tests/lint/mypy_gate.py
python -m unittest Tests/lint/test_mypy_gate.py -v
python -m pytest -q Tests/UI/test_file_picker_bookmarks_lazy.py Tests/UI/test_file_picker_start_dir.py Tests/Chat/test_console_runtime_shutdown.py
```

### 6C. Measure complexity without rewarding cosmetic moves

- [ ] **Gap, reporting first.** Reuse the [review scripts](../../QA/architecture-review-2026-10-25/scripts/README.md). For changed functions record qualified name, physical span, branches, nested scopes, direct collaborators and tests. For moved code compare the former owner with the whole destination family. Exclude type-only imports from executable dependencies. Check dynamic imports and callback wiring separately.
- [ ] **Gap, prove a guard before proposing CI.** Add fixtures for a new back-edge, a harmless type-only import, a lazy cycle, a rename, a moved oversized function and a genuinely split owner. Confirm the check distinguishes those cases. Review false positives on recent PRs. A permanent gate needs an ADR and a separate task. Until then report complexity in reviews and use the current mandatory gates.
- [ ] **Finish the long tail.** Each row below is a separate candidate after repeating the overlap check. Use the measured list of 87 functions over 500 lines to select the next item by change frequency, failure cost and branching. Retain a large declarative table when splitting it would obscure ownership. A line count alone does not authorize an extraction.

| Remaining hotspot | First responsibility to isolate | Regression evidence |
|---|---|---|
| `Chat/console_chat_controller.py::resume_durable_postcommit` | Recovery eligibility versus dispatch, alongside §2B | One resumed reply, unchanged refusal and retry after relaunch |
| `Chat/console_agent_reply.py::_run_agent_reply`, `Chat/console_streaming_request.py::chat_call_impl` | Request preparation versus stream settlement | Same direct/agent inputs, cancellation, usage and non-streaming fallback |
| `LLM_Calls/LLM_API_Calls.py::chat_with_anthropic` | Provider projection versus event decoding | Same text, tool events, usage and terminal error mapping |
| `Agents/local_tool_provider.py::_default_specs` | Group declarations by existing tool family | Identical tool names, schemas, order, permission requirements and read-only exclusions |
| `Backup_Recovery/sqlite_validation.py::authorize` | Group existing read decisions without changing authority | Existing accepted and refused fixtures match. Keep all policy changes outside this move. |
| `Notes/file_notes_git_service.py` and `Widgets/Library/library_file_notes_workspace.py` | Separate operation results from view rendering | Same review, cancellation, declined write and focus behavior |

```powershell
python -m pytest -q Tests/Chat/test_anthropic_streaming_usage.py Tests/Chat/test_console_refused_stream_retry.py Tests/Agents/test_local_tool_provider.py Tests/Backup_Recovery/test_sqlite_validation.py Tests/Notes/test_file_notes_git_service.py Tests/UI/test_library_file_notes_workspace.py
python -m pytest -q Tests/UI/test_personas_editor_save_in_place.py Tests/Watchlists/test_watchlists_collections_screen.py Tests/State/test_conversation_settings_navigation.py
```

## Phase 7. Decide whether each change earned its complexity

- [ ] Repeat the baseline on the rebased result. Record starting and ending SHA, ticket and PR, moved responsibilities, counts, newly covered cases, remaining exceptions and rollback commit. Include original and destination files. Never mark a task Done with open criteria.
- [ ] For affected screens compare cold start, first usable key, dispatch and click-to-paint on alternating base/head runs, same fixture, dimensions, chat length and host load. Report raw samples and median. If a repeatable slowdown or a boot-budget breach appears, isolate the offending slice and revert or correct it before proceeding.
- [ ] Inspect the actual caller in a mounted shell or headless integration path as appropriate. Check cancellation, stale selection, error recovery, data durability and teardown. Keep a negative control proving the test can detect the old coupling.
- [ ] At each phase boundary distinguish code removed, dependencies reversed, exceptions reclassified, tests retargeted and debt transferred. Publish the next small batch against the latest board. Leave unresolved cases with one named owner and a concrete reproducer.

**Completion standard.** A subsystem can be exercised through its own interface, the application path uses it, and its state has one owner. Close the roadmap only when each accepted work item meets its task criteria and the residual inventory has an explicit disposition. A passing size check, more files or a smaller percentage alone is insufficient.

## Filed tasks

The 65 tasks below share the label `refactor-2026-12-31`. At filing, 16 were high priority, 40 medium and 9 low. There are 37 dependency links. The board is authoritative for current status, priority and blockers.

**Start with the five high-priority tasks with no recorded prerequisite** — TASK-78300 (send behavior), TASK-78310 (agent schemas), TASK-78315 (retrieval evidence), TASK-78316 (Calendar wiring) and TASK-78321 (provider endpoints). The header table gives the preferred sequence. A shared file or open PR calls for coordination. Only required predecessor outcomes are recorded as dependencies.

### Existing work intentionally excluded

- Phase 1 and phase 2A retain TASK-36947.4 and TASK-36951. The stacked [#4345](https://github.com/rmusser01/tldw_chatbook/pull/4345) and [#4348](https://github.com/rmusser01/tldw_chatbook/pull/4348) complement [#4343](https://github.com/rmusser01/tldw_chatbook/pull/4343). The Console return and wiring tickets exclude the off-screen reconciliation already tracked by TASK-51256, TASK-51258 and TASK-51259 on branches.
- Media remains with TASK-41758, TASK-41759 and TASK-41760. Settings remains with TASK-1378. Watchlists has an app-free service and view in stacked [#4695](https://github.com/rmusser01/tldw_chatbook/pull/4695) and [#4697](https://github.com/rmusser01/tldw_chatbook/pull/4697) under TASK-51272 and TASK-51273. Reassess the remaining Textual-only concerns after those land.
- Keep transaction infrastructure with TASK-33132 and its related existing work. Retain TASK-300 for mypy coverage and [#4208](https://github.com/rmusser01/tldw_chatbook/pull/4208) for Ruff gate changes. The five new lint tasks address findings, one rule and one measured family per ticket.
- Phase 0 reconciliation and phase 7 evidence apply to the implementation tickets. No duplicate umbrella task, mandatory CI policy, schema migration or UI cutover is implied. A new CI gate remains contingent on the reporting trial and a separate ADR decision.

### 2B — Console submission and recovery

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78300](../../../backlog/tasks/task-78300%20-%20Pin-Console-submission-outcomes-across-the-durable-commit.md) | Pin Console submission outcomes across the durable commit | High | — |
| [TASK-78301](../../../backlog/tasks/task-78301%20-%20Separate-draft-admission-from-Console-submission.md) | Separate draft admission from Console submission | High | TASK-78300, TASK-36947.4, TASK-36951.2 |
| [TASK-78302](../../../backlog/tasks/task-78302%20-%20Isolate-the-durable-acceptance-decision-for-a-Console-send.md) | Isolate the durable acceptance decision for a Console send | High | TASK-78301 |
| [TASK-78303](../../../backlog/tasks/task-78303%20-%20Separate-Console-dispatch-and-terminal-settlement.md) | Separate Console dispatch and terminal settlement | High | TASK-78302, TASK-36951.3 |
| [TASK-78304](../../../backlog/tasks/task-78304%20-%20Separate-recovery-eligibility-from-Console-store-claims.md) | Separate recovery eligibility from Console store claims | High | TASK-78300 |
| [TASK-78305](../../../backlog/tasks/task-78305%20-%20Separate-durable-resume-eligibility-from-retry-dispatch.md) | Separate durable resume eligibility from retry dispatch | High | TASK-78302, TASK-78304 |
| [TASK-78306](../../../backlog/tasks/task-78306%20-%20Isolate-Console-message-tree-and-branch-projections.md) | Isolate Console message tree and branch projections | Medium | TASK-78304 |

### 2C — Agent preparation, execution and screen wiring

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78307](../../../backlog/tasks/task-78307%20-%20Give-native-reply-progress-and-step-events-one-per-run-observer.md) | Give native reply progress and step events one per-run observer | High | TASK-36951.3 |
| [TASK-78308](../../../backlog/tasks/task-78308%20-%20Separate-native-child-settlement-from-reply-preparation.md) | Separate native child settlement from reply preparation | High | TASK-78307 |
| [TASK-78309](../../../backlog/tasks/task-78309%20-%20Isolate-plugin-acquisition-and-unwind-for-native-replies.md) | Isolate plugin acquisition and unwind for native replies | High | TASK-78308 |
| [TASK-78310](../../../backlog/tasks/task-78310%20-%20Separate-per-run-schema-discovery-from-AgentService-orchestration.md) | Separate per-run schema discovery from AgentService orchestration | High | — |
| [TASK-78311](../../../backlog/tasks/task-78311%20-%20Extract-the-run-scoped-tool-invocation-boundary.md) | Extract the run-scoped tool invocation boundary | High | TASK-78310 |
| [TASK-78312](../../../backlog/tasks/task-78312%20-%20Separate-continuation-and-terminal-persistence-from-run-setup.md) | Separate continuation and terminal persistence from run setup | High | TASK-78311 |
| [TASK-78313](../../../backlog/tasks/task-78313%20-%20Extract-Console-conversation-settings-return-ownership.md) | Extract Console conversation settings return ownership | Medium | TASK-36947.4 |
| [TASK-78314](../../../backlog/tasks/task-78314%20-%20Split-Console-controller-construction-by-collaborator-lifetime.md) | Split Console controller construction by collaborator lifetime | Medium | TASK-78313, TASK-36951.1, TASK-36951.2 |

### 3 — Import direction and dependency cycles

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78315](../../../backlog/tasks/task-78315%20-%20Build-Library-retrieval-evidence-outside-the-UI.md) | Build Library retrieval evidence outside the UI | High | — |
| [TASK-78316](../../../backlog/tasks/task-78316%20-%20Remove-the-Calendar-wiring-dependency-on-central-composition.md) | Remove the Calendar wiring dependency on central composition | High | — |
| [TASK-78317](../../../backlog/tasks/task-78317%20-%20Remove-the-Kanban-wiring-dependency-on-central-composition.md) | Remove the Kanban wiring dependency on central composition | Medium | TASK-78316 |
| [TASK-78318](../../../backlog/tasks/task-78318%20-%20Remove-the-Skills-wiring-dependency-on-central-composition.md) | Remove the Skills wiring dependency on central composition | Medium | TASK-78316 |
| [TASK-78319](../../../backlog/tasks/task-78319%20-%20Remove-the-Collections-wiring-dependency-on-central-composition.md) | Remove the Collections wiring dependency on central composition | Medium | TASK-78316 |
| [TASK-78320](../../../backlog/tasks/task-78320%20-%20Break-the-app-and-app-entry-import-cycle.md) | Break the app and app_entry import cycle | Medium | — |
| [TASK-78321](../../../backlog/tasks/task-78321%20-%20Resolve-shared-provider-endpoints-below-the-Console.md) | Resolve shared provider endpoints below the Console | High | — |
| [TASK-78322](../../../backlog/tasks/task-78322%20-%20Decouple-agent-routing-and-local-providers-from-Console-settings.md) | Decouple agent routing and local providers from Console settings | High | TASK-78321 |
| [TASK-78323](../../../backlog/tasks/task-78323%20-%20Move-shared-request-and-capacity-contracts-below-Chat.md) | Move shared request and capacity contracts below Chat | Medium | — |
| [TASK-78324](../../../backlog/tasks/task-78324%20-%20Share-history-budgeting-without-Console-imports.md) | Share history budgeting without Console imports | Medium | — |
| [TASK-78325](../../../backlog/tasks/task-78325%20-%20Pass-tool-policy-and-instruction-evidence-without-Console-imports.md) | Pass tool policy and instruction evidence without Console imports | Medium | — |
| [TASK-78326](../../../backlog/tasks/task-78326%20-%20Make-remaining-run-metadata-independent-of-Console-types.md) | Make remaining run metadata independent of Console types | Medium | — |
| [TASK-78327](../../../backlog/tasks/task-78327%20-%20Resolve-remaining-domain-to-presentation-import-exceptions-by-owner.md) | Resolve remaining domain to presentation import exceptions by owner | Medium | — |
| [TASK-78328](../../../backlog/tasks/task-78328%20-%20Separate-database-coordination-inputs-from-feature-services.md) | Separate database coordination inputs from feature services | Medium | TASK-38734 |
| [TASK-78329](../../../backlog/tasks/task-78329%20-%20Separate-kernel-policy-inputs-from-application-services.md) | Separate kernel policy inputs from application services | Medium | TASK-38734 |

### 4A — Library controllers

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78330](../../../backlog/tasks/task-78330%20-%20Make-Library-Notes-selection-and-reader-state-testable-without-the-screen.md) | Make Library Notes selection and reader state testable without the screen | Medium | — |
| [TASK-78332](../../../backlog/tasks/task-78332%20-%20Move-prompt-selection-and-draft-conflict-state-out-of-LibraryScreen.md) | Move prompt selection and draft conflict state out of LibraryScreen | Medium | — |
| [TASK-78333](../../../backlog/tasks/task-78333%20-%20Isolate-Library-conversation-reader-selection.md) | Isolate Library conversation reader selection | Medium | — |
| [TASK-78334](../../../backlog/tasks/task-78334%20-%20Isolate-Library-result-selection-and-handoff.md) | Isolate Library result selection and handoff | Medium | TASK-78315 |
| [TASK-78335](../../../backlog/tasks/task-78335%20-%20Move-skill-selection-and-reader-state-out-of-LibraryScreen.md) | Move skill selection and reader state out of LibraryScreen | Low | — |
| [TASK-78336](../../../backlog/tasks/task-78336%20-%20Give-the-Library-ingest-controller-its-job-selection-state.md) | Give the Library ingest controller its job selection state | Low | — |
| [TASK-78337](../../../backlog/tasks/task-78337%20-%20Isolate-Library-collection-selection-and-capture-state.md) | Isolate Library collection selection and capture state | Low | — |
| [TASK-78338](../../../backlog/tasks/task-78338%20-%20Give-the-Library-export-controller-its-scope-and-status.md) | Give the Library export controller its scope and status | Low | — |

### 4B — Other screens

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78331](../../../backlog/tasks/task-78331%20-%20Isolate-Persona-editor-selection-and-dirty-state-projections.md) | Isolate Persona editor selection and dirty-state projections | Medium | — |

### 5A — Database access

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78339](../../../backlog/tasks/task-78339%20-%20Delegate-paged-character-reads-through-the-existing-database-facade.md) | Delegate paged character reads through the existing database facade | Medium | — |
| [TASK-78340](../../../backlog/tasks/task-78340%20-%20Route-individual-character-lookups-through-the-character-read-owner.md) | Route individual character lookups through the character read owner | Medium | TASK-78339 |
| [TASK-78341](../../../backlog/tasks/task-78341%20-%20Isolate-character-creation-and-versioned-updates.md) | Isolate character creation and versioned updates | Medium | TASK-78340 |
| [TASK-78342](../../../backlog/tasks/task-78342%20-%20Keep-character-deletion-and-restore-inside-one-transaction-boundary.md) | Keep character deletion and restore inside one transaction boundary | Medium | TASK-78341 |
| [TASK-78343](../../../backlog/tasks/task-78343%20-%20Separate-note-record-reads-from-the-shared-database-facade.md) | Separate note record reads from the shared database facade | Medium | — |
| [TASK-78344](../../../backlog/tasks/task-78344%20-%20Delegate-note-mutations-without-changing-sync-ownership.md) | Delegate note mutations without changing sync ownership | Medium | TASK-78343 |
| [TASK-78345](../../../backlog/tasks/task-78345%20-%20Give-conversation-reads-a-focused-database-owner.md) | Give conversation reads a focused database owner | Medium | — |
| [TASK-78346](../../../backlog/tasks/task-78346%20-%20Separate-persisted-message-tree-queries-from-conversation-reads.md) | Separate persisted message tree queries from conversation reads | Medium | TASK-78345 |

### 5B — Configuration and API client

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78347](../../../backlog/tasks/task-78347%20-%20Separate-settings-normalization-from-configuration-publication.md) | Separate settings normalization from configuration publication | Medium | — |
| [TASK-78348](../../../backlog/tasks/task-78348%20-%20Separate-chat-conversation-requests-from-shared-HTTP-transport.md) | Separate chat conversation requests from shared HTTP transport | Medium | — |

### 6A — Failure handling

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78349](../../../backlog/tasks/task-78349%20-%20Classify-silent-exception-handlers-by-user-impact.md) | Classify silent exception handlers by user impact | Medium | — |
| [TASK-78350](../../../backlog/tasks/task-78350%20-%20Make-file-picker-fallback-failures-explicit.md) | Make file picker fallback failures explicit | Medium | TASK-78349 |

### 6B — Ruff findings

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78360](../../../backlog/tasks/task-78360%20-%20Correct-logging-arguments-in-one-PLE1205-module-family.md) | Correct logging arguments in one PLE1205 module family | Low | — |
| [TASK-78361](../../../backlog/tasks/task-78361%20-%20Bind-deferred-callbacks-in-one-B023-module-family.md) | Bind deferred callbacks in one B023 module family | Medium | — |
| [TASK-78362](../../../backlog/tasks/task-78362%20-%20Remove-blocking-filesystem-calls-in-one-ASYNC240-module-family.md) | Remove blocking filesystem calls in one ASYNC240 module family | Medium | — |
| [TASK-78363](../../../backlog/tasks/task-78363%20-%20Make-exception-causes-explicit-in-one-B904-module-family.md) | Make exception causes explicit in one B904 module family | Low | — |
| [TASK-78364](../../../backlog/tasks/task-78364%20-%20Verify-unequal-length-pairing-in-one-B905-module-family.md) | Verify unequal length pairing in one B905 module family | Low | — |

### 6C — Complexity reporting and remaining large functions

| Task | Outcome | Priority | Requires |
|---|---|---|---|
| [TASK-78351](../../../backlog/tasks/task-78351%20-%20Report-function-complexity-and-dependency-changes-across-moves.md) | Report function complexity and dependency changes across moves | Medium | — |
| [TASK-78352](../../../backlog/tasks/task-78352%20-%20Validate-complexity-reporting-against-moves-and-import-cycles.md) | Validate complexity reporting against moves and import cycles | Medium | TASK-78351 |
| [TASK-78353](../../../backlog/tasks/task-78353%20-%20Separate-agent-reply-execution-from-reply-end-cleanup.md) | Separate agent reply execution from reply-end cleanup | Medium | TASK-78303, TASK-78309 |
| [TASK-78354](../../../backlog/tasks/task-78354%20-%20Separate-direct-request-construction-from-stream-settlement.md) | Separate direct request construction from stream settlement | Medium | TASK-78303 |
| [TASK-78355](../../../backlog/tasks/task-78355%20-%20Separate-Anthropic-request-projection-from-response-decoding.md) | Separate Anthropic request projection from response decoding | Medium | — |
| [TASK-78356](../../../backlog/tasks/task-78356%20-%20Group-local-tool-declarations-without-changing-the-advertised-catalog.md) | Group local tool declarations without changing the advertised catalog | Low | — |
| [TASK-78357](../../../backlog/tasks/task-78357%20-%20Group-backup-SQLite-authorization-decisions-by-operation.md) | Group backup SQLite authorization decisions by operation | Medium | — |
| [TASK-78358](../../../backlog/tasks/task-78358%20-%20Isolate-file-note-Git-operation-outcomes-from-the-view.md) | Isolate file-note Git operation outcomes from the view | Medium | — |
| [TASK-78359](../../../backlog/tasks/task-78359%20-%20Render-file-note-Git-outcomes-without-repeating-service-decisions.md) | Render file-note Git outcomes without repeating service decisions | Low | TASK-78358 |
