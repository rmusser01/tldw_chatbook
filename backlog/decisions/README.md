# Architecture Decision Records

Canonical ADRs for `tldw_chatbook` live in this directory.

ADRs explain why significant architectural decisions were made. Backlog tasks, Superpowers specs, and implementation plans explain what work is being done and how it is being executed.

## Index

| ADR | Status | Decision |
| --- | --- | --- |
| [ADR-401](401-converge-native-sync-schema-histories.md) | Accepted | Recognize both installed Notes and Chat histories before native upgrade or detached restore. |
| [ADR-435](435-rollback-selected-when-it-starts.md) | Accepted | Keep Finish open for an interrupted Replace until `rollback_started`, even when rollback credentials were planned or written. |
| [ADR-377](377-windows-textual-timer-waits-use-the-event-loop.md) | Accepted | Use the event loop for Windows Textual timer waits. |
| [ADR-414](414-production-sync-owner-transactions.md) | Accepted | Product-store ownership for two-way Sync v2. |
| [ADR-429](429-static-typecheck-gate.md) | Accepted | Enforce per-file mypy baselines and reject syntax errors. |
| [ADR-378](378-native-chat-attachments-and-managed-media-originals.md) | Proposed | Native Chat attachments and managed Library Media originals. |
| [ADR-380](380-editable-personal-collections-and-reviewed-import.md) | Accepted | Editable personal collections and reviewed import from the original legacy library. |
| [ADR-379](379-reading-list-content-sync.md) | Accepted | Separately enroll Reading List content, resolve scoped links and verify explicitly kept copies. |
| [ADR-381](381-prompt-library-artifact-sync.md) | Accepted | Native Prompt Library records and recipe formats. |
| [ADR-400](400-owned-workspace-sync.md) | Accepted | Exchange named workspace identity, metadata and archive state with the personal home. |
| [ADR-413](413-research-studio-snapshot-sync.md) | Accepted | Exchange saved Research Studio outputs without publishing new specialist records. |
| [ADR-367](367-watchlist-article-listening-and-controlled-playback.md) | Accepted; Windows-first gate passed | Keep saved article listening and bookmarks in SubscriptionsDB, with source-owned WAVs, serialized output ownership and native playback qualification before dependent implementation. |
| [ADR-001](001-adopt-backlog-decisions-as-canonical-adrs.md) | Accepted | Use `backlog/decisions/` as the canonical ADR location and require ADR checks for significant architectural choices. |
| [ADR-002](002-openai-compatible-model-discovery.md) | Accepted | Keep OpenAI-compatible model discovery local, manual, and scoped to configured providers with explicit user persistence. |
| [ADR-003](003-settings-library-rag-defaults.md) | Accepted | Keep Library/RAG Settings scoped to persisted global defaults while Library owns active search and Console owns staged context. |
| [ADR-004](004-settings-storage-defaults-restart-boundary.md) | Accepted | Keep Settings storage defaults persisted under `database` config while active storage handles remain restart-boundary owned. |
| [ADR-005](005-console-workspace-server-readiness.md) | Accepted | Keep Console workspace switching local-first while exposing honest server-readiness, handoff, runtime, and ACP task/run states behind adapter boundaries. |
| [ADR-006](006-provider-aware-generation-settings.md) | Accepted | Keep Settings as the owner of persisted generation defaults while Console resolves effective session settings and provider adapters translate sampler/thinking controls into provider-specific request payloads. |
| [ADR-009](009-local-skill-trust-boundary.md) | Accepted | Use a passphrase-rooted authenticated trust boundary with logical quarantine for Chatbook-managed local skills. |
| [ADR-010](010-console-conversation-local-marks.md) | Accepted | Keep Console conversation stars as durable local-only marks outside conversation metadata, sync, server payloads, and chat metadata mirror reports. |
| [ADR-011](011-chatbook-workbench-ui-system.md) | Accepted | Adopt a shared Textual-native Workbench UI System with stable composition, explicit state, visible workflow controls, responsiveness gates, and route-owner migration policy. |
| [ADR-289](289-media-search-plain-text-fts-boundary.md) | Accepted | Keep raw media search text separate from optional preformatted FTS MATCH expressions across the local media-reading boundary. |
| [ADR-016](016-palette-liveness-and-hotkey-layer.md) | Accepted | Palette commands must be live (notify-only commands deleted or wired); Ctrl+N destination hotkey layer zipped from `SHELL_DESTINATION_ORDER`; generic BINDINGS-driven F1 help. |
| [ADR-018](018-watchlists-tui-screen.md) | Proposed | Replace the placeholder Watchlists destination shell with a full three-pane TUI screen reusing the local/server scope service and mirroring `tldw_server` Watchlists IA. |
| [ADR-022](022-textual-8-runtime-floor.md) | Accepted | Support Textual 8.x, test MCP against exactly 8.0.0, and fail closed on unreviewed future major versions. |
| [ADR-025](025-shared-stt-artifacts-and-runtime-routing.md) | Accepted | Use Parakeet ONNX for explicit supported languages, faster-whisper for automatic/broad routing, transcribe.cpp for curated optional breadth, and a shared verified model-artifact core. |
| [ADR-369](369-managed-speech-artifacts-load-first.md) | Accepted | Pinned speech models (parakeet-mlx first) install as MLX/NeMo managed artifacts and load from the managed store with a resident lease; off-manifest names keep the library download; the hands-free child loads the parent-leased path; amends ADR-025. |
| [ADR-021](021-file-backed-notes-disk-authority-and-recovery.md) | Proposed | Keep linked note files disk-authoritative, project them locally, and store journaled safety plus opt-in recovery replicas in an independent recovery database. |
| [ADR-292](292-brand-asset-source-and-export-boundary.md) | Accepted | Keep validated Chatbook brand masters authoritative, commit reviewed exports, isolate the optional export toolchain from runtime/default CI, and keep asset-bearing work off the public remote until release clearance. |
| [ADR-293](293-portable-database-note-session-coordinator.md) | Accepted | Keep the active Database Note draft, revisioned save queue, editor-conflict gating, and flush outcomes in a portable coordinator outside Textual presentation and separate from File Notes authority. |
| [ADR-295](295-structured-prompts-and-auxiliary-improvement-calls.md) | Superseded by ADR-297 | Original structured Prompt and auxiliary improvement decision; replaced after discovering the existing server schema-v1 collision and composer segment boundary. |
| [ADR-029](029-local-private-data-boundary.md) | Accepted; amended 2026-10-03 (ADR-217, OS keychain opt-in) | Enforce owner-only POSIX storage for local private artifacts, make config persistence single-owner, keep persistent logs payload-free, and contain legacy Notes sync paths. |
| [ADR-297](297-versioned-prompt-artifacts-and-safe-improvement-transactions.md) | Accepted | Use schema v2 plus a first-class Prompt/Recipe discriminator, segment-safe composer transactions, recipe-fill responses, and sensitive auxiliary provider calls. |
| [ADR-030](030-derived-index-lifecycle-and-atomic-media-migrations.md) | Accepted | Keep media SQLite authoritative, reconcile derived semantic-index deletion asynchronously, and make versioned media migrations genuinely atomic. |
| [ADR-298](298-local-library-agent-tool-boundary.md) | Accepted | Share one byte-bounded lexical-only local Library read contract across Console and MCP while keeping Console mode selection and MCP policy boundaries distinct. |
| [ADR-031](031-bounded-evaluation-and-tool-worker-execution.md) | Accepted | Adapt synchronous eval providers off-loop, make eval failure and cancellation terminal states truthful, and record the retired ToolExecutor contract as superseded. |
| [ADR-032](032-immutable-installed-distribution-assets.md) | Accepted | Treat installed distributions as immutable, package explicit runtime assets and vendored notices, and verify built artifacts outside the source checkout. |
| [ADR-300](300-local-agent-tool-permission-boundary.md) | Accepted | Register workspace-local agent tools as a first-class provider reusing the MCP permission store under a synthetic server key, with fail-closed approval and workspace-root path confinement. |
| [ADR-302](302-local-agent-process-execution-boundary.md) | Accepted | Bound model-invocable process execution to fixed-argv read-only git tools without the `process` risk tag (with a binding tripwire), and reject a raw shell tool in favor of tldw_server's governed virtual-CLI design. |
| [ADR-033](033-application-session-state-ownership.md) | Accepted; amended 2026-10-03 (ADR-217, one binding coordinator) | Keep runtime authority, screen snapshots, and revisioned single-slot handoffs behind explicit application-scoped owners. |
| [ADR-034](034-shared-rail-disclosure-glyphs.md) | Accepted; amended 2026-11-28 (TASK-38728, glyphs defined in `Utils/Utils.py`) | Give the rail disclosure glyphs a single owner in `Widgets/destination_rail.py`, re-exported by `Chat/console_glyphs.py`, replacing a two-file duplication held together by a test in a third. |
| [ADR-035](035-file-notes-session-git-index-controls.md) | Accepted | Let File Notes report and reversibly stage current-session paths without taking ownership of pre-existing Git index state. |
| [ADR-036](036-application-service-composition-lifecycle.md) | Accepted; amended by ADR-250 (deferral clause) | Compose application service graphs once at dependency-ready boundaries and bind them to the existing provider and Sync owners without adding a service container. |
| [ADR-037](037-roleplay-assistant-identity-and-persona-user-profile-separation.md) | Accepted | Separate assistant Personas from human User Profiles and persist authority-scoped character identity for trustworthy TTS authorship. |
| [ADR-038](038-file-notes-guarded-session-commit.md) | Accepted | Let File Notes create one reviewed local commit only when the complete staged delta exactly matches current Chatbook session ownership. |
| [ADR-304](304-global-and-studio-tts-settings-ownership.md) | Accepted | Keep application-wide TTS configuration in Settings, separately persist sparse Studio preferences, preserve character profile authority, and keep runtime operations in Lab. |
| [ADR-305](305-versioned-prompt-artifacts-and-safe-improvement-transactions.md) | Accepted | Store Console block Prompts and Recipes as schema-v2 artifacts with a first-class discriminator, compiled compatibility text, sensitive provider calls, and segment-safe composer transactions. |
| [ADR-043](043-console-rail-compact-collapse-yields-to-explicit-toggle.md) | Accepted | Console rail compact-collapse rules are the responsive default rendering, not a hard block: explicit rail toggles are honored at any width with the main-column min-width waived, so manual toggles never silently no-op. |
| [ADR-045](045-qwencloud-dual-api-provider-boundary.md) | Accepted | Treat QwenCloud Responses and Chat Completions as two wire modes of one first-class provider while reusing the shared Console, native-tool, readiness, and model-catalog boundaries. |
| [ADR-046](046-roleplay-chat-display-identity-and-template-provenance.md) | Accepted | Keep human chat display identity separate from User Profiles and Personas, with safe resolved projections and explicit character-template provenance. |
| [ADR-049](049-local-prompt-retained-version-history.md) | Accepted | Expose local Prompt and Recipe sync snapshots as bounded retained history with indexed paging, atomic keyword capture, and conditional restore as a new current version. |
| [ADR-308](308-audio-cpp-generated-model-setup-ownership.md) | Accepted | Generate immutable audio.cpp launch artifacts from structured global settings and a built-in exact-package recipe registry while retaining the manual server.json path. |
| [ADR-051](051-private-tts-clone-reference-assets.md) | Accepted | Store canonical TTS clone references as private profile-owned assets with typed admission and separate explicit portability. |
| [ADR-052](052-console-conversation-memory-and-compaction-policy.md) | Proposed | Separate model capacity, mandatory request safety, conversation budgets, and branch-valid generated memory across their durable owners. |
| [ADR-053](053-mcp-unified-standalone-runtime-boundary.md) | Accepted | Replace FastMCP with the public `mcp-unified` strict stdio runtime while preserving Chatbook's standalone catalog, in-app Library boundary, permission policy, and bounded canonical mappings. |
| [ADR-054](054-deterministic-visual-transcript-compaction.md) | Accepted | Keep visual transcript pages deterministic, on-device, request-scoped, exactly accounted, capability-gated, and safely recoverable through text compaction. |
| [ADR-055](055-library-destructive-action-reversibility-rule.md) | Accepted | One reversibility rule for Library destructive actions: soft deletes owe a receipt + Undo with Trash as the durable story, hard deletes state permanence, draft discards confirm without receipts, and blank-note GC is the guarded named exception. |
| [ADR-056](056-context-use-visual-compaction-evaluation.md) | Accepted | Evaluate visual transcript compaction by using image history as context for downstream answers rather than requiring full transcript OCR. |
| [ADR-057](057-portable-chatbook-prompt-records.md) | Accepted | Add versioned portable Prompt records inside the existing Chatbook 1.0 Prompt content seam. |
| [ADR-058](058-thread-scoped-test-socketpair-exemption.md) | Accepted | Permit only same-thread connections made dynamically inside the real socketpair implementation while preserving the test network guard's process-wide default denial. |
| [ADR-059](059-notes-folder-import-and-device-local-sync-ownership.md) | Accepted; amended 2026-12-10 | Use hierarchical ownership-aware Database Note folders and device-private journaled multi-root sync. Import once retains exact approval at app-session scope and refuses irreversible content replacement. |
| [ADR-073](073-notes-sync-round-trip-and-interoperability-constraints.md) | Accepted | Amend Notes lasting sync with single-binding ownership, representation-safe file writes, composite journaling, explicit Sync-v2 and backup boundaries, and per-mutation server fencing. |
| [ADR-061](061-library-ingest-parse-progress-channel.md) | Accepted | Carry local parse progress over a bounded, non-blocking, generation-fenced process channel while lifecycle results remain authoritative. |
| [ADR-062](062-hosted-chat-completions-provider-boundary.md) | Superseded by ADR-063 | Original hosted Chat wire decision with ephemeral-only reasoning continuation. |
| [ADR-063](063-hosted-provider-wire-and-durable-tool-continuation.md) | Accepted | Keep hosted Chat wire mechanics neutral and persist private provider continuation with message-owned sync, conflict, export, and model-specific replay semantics. |
| [ADR-064](064-deepseek-dual-api-provider-boundary.md) | Accepted | Treat DeepSeek Chat Completions and Responses as two strict modes of one provider with stateless explicit history and durable reasoning/tool continuation. |
| [ADR-065](065-active-ingest-source-admission-and-override.md) | Accepted | Refuse same-backend active-source ingest duplicates by default, with lexical identity, atomic folder admission, and an inline one-shot override. |
| [ADR-067](067-library-top-level-pagination-contracts.md) | Accepted | Keep top-level Library paging source-owned while standardizing exact bounded pages, stable-ID owning-page reads, complete facets/trust aggregates, and truthful recovery. |
| [ADR-316](316-console-project-instruction-context-boundary.md) | Superseded | Original Console project-instruction context boundary, replaced by ADR-317 after local-state and preflight ownership review. |
| [ADR-317](317-console-project-instruction-local-state-and-preflight.md) | Accepted | Keep project-instruction control state local-only, detect binding retargets, and prepare ephemeral tool context before unchanged security review. |
| [ADR-069](069-project-skills-folder-convention.md) | Accepted | Discover project-local `.SKILLS/` folders at startup and workspace creation, offering prompt-driven, fingerprint-gated import that copies content into the ADR-009 trust boundary quarantined rather than live-loading it. |
| [ADR-072](072-checkpoint-harness-process-ownership.md) | Accepted | Bound the suite-health checkpoint harness to retained cooperative process signals with PID-version-safe Darwin cleanup. |
| [ADR-074](074-portable-actor-packs-and-local-persona-visual-runtime.md) | Proposed | Keep Shared Visual Identity and Persona Visual as separate local runtimes inside one self-contained portable Actor Pack envelope. |
| [ADR-075](075-durable-character-emote-metadata.md) | Proposed | Match the pinned server emote grammar while persisting bounded final-expression metadata and immutable visual references. |
| [ADR-076](076-library-lifecycle-progressive-disclosure.md) | Accepted; amended 2026-10-03 (ADR-217 setup owner) | Library uses destination-local, profile-persisted lifecycle composition rather than a global Beginner/Expert mode or a second onboarding wizard. |
| [ADR-077](077-server-offloaded-scheduled-agent-tasks.md) | Accepted | tldw_server is the execution authority for server-scoped scheduled agent work (single-owner execution, notifications pass-back, phase-1 side-effect-free runs), amending ADR-291's execution-unavailable clause. |
| [ADR-321](321-structured-agent-tool-outcome-provenance.md) | Accepted | Carry optional structured tool outcome provenance across the internal provider/runtime step boundary, with safe legacy fallback and no SQLite or external provider-wire migration. |
| [ADR-079](079-console-library-conversation-authority.md) | Accepted; amended by ADR-210 (2026-10-01), TASK-33620.3 (2026-10-29), 2026-11-30 (owner decision 14, TASK-33621.209) and 2026-12-17 (TASK-46522, Send without compacting on a threshold-stopped recovery card) | Separate manual search, automatic retrieval, and assistant Library tools with local per-conversation authority, fail-closed runtime composition, and minimized turn activity. |
| [ADR-081](081-mcp-prompt-reduction-recommendations.md) | Accepted | Keep MCP prompt-reduction recommendations local-only, MCP-only, telemetry-free, and routed through the existing permission-store APIs. |
| [ADR-082](082-console-per-chat-private-scratch-space.md) | Accepted | Give each live Console chat private temporary scratch, remove implicit cwd/config authority, preserve explicit Workspace bindings, and defer cleanup safely around late tool threads. |
| [ADR-083](083-console-edge-rails-and-workspace-tree-ownership.md) | Accepted; superseded in part by ADR-210 | Make Console rails application-edge owners, use per-section Context ceilings with ordinary outer scrolling, and partition named-workspace conversations into a native Tree. |
| [ADR-084](084-change-review-consent-and-asynchronous-finalization.md) | Accepted | Make Change Review explicit per workspace, asynchronous after Console completion, durably published, and conservatively bounded before tool dispatch. |
| [ADR-330](330-mcp-profile-driven-rag-search-contract.md) | Accepted | Keep MCP RAG search media-only while default requests follow the active profile through the shared runtime with truthful score and reranking provenance. |
| [ADR-329](329-library-media-reader-ia.md) | Accepted; amended by ADR-212 | Make Library Media an adaptive reader with a permanent Reader: an independently collapsible Library rail and Items list, five-column grips, and preferred-versus-responsive pane state. |
| [ADR-086](086-library-adaptive-reader-shell.md) | Accepted; amended by ADR-212 | Share one structural adaptive reader shell inside Library while keeping Media, Conversations, Notes, Prompts, and Skills behavior destination-owned. |
| [ADR-087](087-console-read-only-next-send-estimate-projection.md) | Superseded by ADR-088 | Original read-only projection decision; replaced after review found it still passed historical media through provider base64 serialization on the composer sync path. |
| [ADR-088](088-console-lightweight-next-send-history-projection.md) | Accepted | Share a lightweight pre-serialization Console history projection so next-send pricing observes admitted text/media without database writes or base64 encoding. |
| [ADR-089](089-console-per-turn-change-review-ownership.md) | Accepted | Make agent-turn cards and Change Review the Console file-change owners, add guarded per-turn Undo All, and retire the redundant Inspector projection. |
| [ADR-090](090-console-thinking-block-ownership-and-replay.md) | Accepted | Store actual displayable model thinking separately from private continuation, with variant-correct ownership, optional provider-resolved replay, honest proprietary evidence, and answer-only human-readable surfaces. |
| [ADR-091](091-bounded-epub-archive-admission.md) | Accepted | Isolate ebook parsing in one-worker pool generations and reject EPUB ZIP structures whose expanded resource cost exceeds fixed safety bounds. |
| [ADR-092](092-console-full-semantic-capture-policy.md) | Accepted | Keep Safe as the default while allowing scoped Full semantic exchange capture with frozen run policy, invariant credential/binary protections, distinct export profiles, and conversation-scoped erasure. |
| [ADR-335](335-offline-tiktoken-runtime-assets.md) | Accepted | Ship a closed immutable tiktoken table inventory for offline estimates and chunking while preserving explicit cache authority. |
| [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md) | Accepted | Keep virtual CLI read-only and independently gated while raw user and model shell execution remains explicitly dangerous, one-shot, scrubbed, bounded, and re-armed per launch. |
| [ADR-096](096-console-safe-capture-retention.md) | Accepted | Bound default Safe exchange capture to the first system row, latest user row, and newest eight rows; compact readable legacy Safe blobs transactionally while leaving Full semantics unchanged. |
| [ADR-098](098-visible-bounded-console-prompt-queue.md) | Accepted | Keep a visible, bounded, process-local prompt queue per Console session with FIFO turns, explicit pause/recovery, and immutable owning-session execution context. |
| [ADR-099](099-persistent-terminal-session-runtime-boundary.md) | Accepted | Add app-global, process-lifetime user Terminal sessions through admitted PTY/ConPTY backends, bounded terminal emulation, independent launch arming, and honest cleanup certainty. |
| [ADR-100](100-console-active-path-before-first-cursor.md) | Accepted | Represent a deliberately empty Console active path with a local before-message pointer, reconstruct its original prompt on restart, and preserve legacy unset fallback. |
| [ADR-101](101-one-shot-pinned-workspace-tool-execution.md) | Proposed | Execute local workspace filesystem, patch, read-only Git, and equivalent Virtual CLI operations in one-shot workers pinned to the run-admitted root identity. |
| [ADR-102](102-personal-context-profile-authority-sync-and-encryption.md) | Accepted | Unify Chatbook and tldw_server as encrypted peer replicas of one canonical Personal Context Profile contract with whole-object Sync V2, runtime-local agent grants, and purge-generation fencing. |
| [ADR-103](103-fast-pr-lane-and-required-gate-aggregation.md) | Proposed | Require a serial minimal-dependency PR fast lane through the existing stable derived-artifacts context while moving comprehensive coverage to main, nightly, and manual events. |
| [ADR-105](105-portable-notes-organization-and-agent-lessons.md) | Accepted | Consume the server's complete Notes organization group, preserve device-private filesystem ownership, and layer conflict-safe Agent Lessons on ordinary untrusted Notes. |
| [ADR-104](104-token-budgeted-agent-tool-disclosure.md) | Accepted | Replace fixed tool-count disclosure and lifetime activation caps with model-relative schema-token budgets, ranked search, and replaceable working sets. |
| [ADR-106](106-human-reviewed-agent-lesson-promotion.md) | Accepted | Force foreground approval for Agent Lesson mutations and permit only exact, human-reviewed promotion through existing instruction and trust authorities. |
| [ADR-107](107-portable-tool-use-packs.md) | Proposed | Export one flattened Tool policy profile as deterministic policy-only content; import it unbound with exact mapping, first-bind confirmation, and deny tombstones. |
| [ADR-113](113-collections-capture-authority-and-legacy-boundary.md) | Accepted | Separate Local and Server Collections capture authority from Media and preserve obsolete generic containers as explicit read-only legacy data. |
| [ADR-114](114-llamacpp-lab-console-connection-authority.md) | Accepted | Keep llama.cpp process ownership, HTTP/model readiness, Console session adoption, and durable provider defaults separate behind one sanitized connection target. |
| [ADR-411](411-llamacpp-runtime-ownership.md) | Accepted for implementation planning | Identify exact llama.cpp runtime generations, install pinned bundles side by side, and select a retained qualified generation for rollback. |
| [ADR-408](408-llamacpp-model-associations-and-projector-authority.md) | Accepted for implementation planning | Remember exact managed-model tuning/runtime references and hold explicit projector companions with the owning launch through exit. |
| [ADR-390](390-llamacpp-launch-fit-and-profile-comparison.md) | Accepted for implementation planning | Use explicit runtime-assisted fitting, generation-bound launch evidence, and device-private local profile comparisons. |
| [ADR-117](117-vllm-lab-console-readiness-and-profiles.md) | Accepted | Treat vLLM setup as a generation-fenced launch-or-connect workflow with verified Console adoption and device-local non-secret launch profiles. |
| [ADR-118](118-chunking-lab-local-execution-and-recovery.md) | Accepted | Keep Chunking Lab local-first, with faithful full-recipe previews, immutable A/B results, conflict-safe catalog saves, and private recoverable session checkpoints. |
| [ADR-122](122-bundled-pixel-migu-character-and-buddy.md) | Accepted | Include pixel-migu as optional fresh-profile character and Buddy content using existing ownership and runtime boundaries. |
| [ADR-124](124-canvas-mermaid-subset-and-immutable-runtime-profiles.md) | Accepted | Add an offline Mermaid syntax subset inside Canvas's existing zero-egress runtime, with immutable packaged profiles, security-first refusal and independent save/preview status. |
| [ADR-125](125-lock-safe-private-sqlite-validation.md) | Accepted | Isolate live SQLite privacy/proof descriptors in bounded helpers while preserving private storage, WAL locks and metadata-only TTS startup. |
| [ADR-127](127-fresh-install-private-data-root-recovery.md) | Accepted | Select durable home-level private storage for fresh installs blocked by shared default ancestors. |
| [ADR-138](138-portable-workflow-definitions-and-local-execution.md) | Accepted; authoring slice active | Preserve portable workflow definitions and the sequential editor; file exchange assumes stable paths, and execution integration is deferred. |
| [ADR-139](139-independent-buddy-conversation-and-workspace-bindings.md) | Accepted | Give one Buddy independent artwork ownership, explicit conversation/workspace binding, and directed interaction while retaining Console execution authority. |
| [ADR-140](140-official-kokoro-pytorch-runtime.md) | Accepted | Use the official optional Kokoro PyTorch runtime with scoped MPS Fourier fallback and preserve existing TTS settings and lifecycle owners. |
| [ADR-144](144-character-expression-playback.md) | Accepted | Present Dynamic or Static Console character expressions with bounded preparation and visibility-aware playback. |
| [ADR-145](145-reviewed-petdex-import-and-pinned-https.md) | Accepted; destination partially superseded by ADR-146 | Import reviewed Petdex artwork with pinned HTTPS and preserved native notices. |
| [ADR-146](146-independent-buddy-petdex-publication-and-character-creation.md) | Accepted | Publish reviewed Petdex artwork to an independent Buddy and create durable characters through guarded management entry points. |
| [ADR-147](147-conversation-archive-and-exact-resume.md) | Accepted | Preserve saved chat identity through reversible archive, scoped search, transcript review and exact Console resume. |
| [ADR-148](148-mcp-hub-rail-ia-and-responsive-triad.md) | Accepted | Split the agent tool catalog out of the built-in server rail row into its own Agent tools section, and stack the inspector as a bounded band below 120 columns. |
| [ADR-347](347-mcp-hub-bulk-permission-actions.md) | Accepted | Add filter-scoped shift+space/C bulk permission actions executed as N ordinary profile-scoped set_tool_state writes. |
| [ADR-149](149-offer-first-canvas-guide-and-inline-skill.md) | Accepted | Offer Canvas before proactive authoring; load bounded packaged guidance in the owning Console run and provide an optional trusted inline skill. |
| [ADR-153](153-bounded-run-webhook-delivery.md) | Accepted | Reuse one lazy webhook delivery worker with finite admission, explicit best-effort drops and idle retirement. |
| [ADR-154](154-agent-denial-streak-boundary.md) | Accepted | Count authoritative tool denials per run and stop at a coherent completed-batch boundary. |
| [ADR-155](155-agent-worktree-recovery.md) | Accepted | Recover recorded agent work through exact consent, pinned operations and durable physical-owner proof; retain baseline checkouts after discard. |
| [ADR-156](156-live-per-run-stream-usage-attribution.md) | Accepted | Attribute bounded current-call usage to each live run with explicit provider/local provenance and existing UI cadence. |
| [ADR-157](157-per-definition-child-wall-time-caps.md) | Migration sequencing superseded by ADR-158; policy retained | Allow definitions to tighten child time limits while preserving uncapped identity and capped continuation ceilings. |
| [ADR-158](158-agent-runs-migration-order-after-worktree-qualification.md) | Accepted | Implement definition caps in AgentRuns18→19 independently of unresolved worktree execution; preserve cap policy and qualify recovery before its later migration. |
| [ADR-159](159-console-native-reasoning-prefill.md) | Accepted | Keep native reasoning prefill adapter-qualified, with exclusive per-turn seed ownership, conversation-owned pins, and exact tool/recovery semantics. |
| [ADR-164](164-rechunk-run-lifetime.md) | Accepted | Keep Re-chunk work and feedback for the app session so Library navigation cannot discard a running operation or its receipt. |
| [ADR-167](167-tool-profile-write-lifetime.md) | Accepted | Keep admitted Tool Profile writes and bounded outcomes application-owned across Settings recreation and shutdown. |

| [ADR-172](172-library-artifacts-browse-and-navigation.md) | Accepted; implementation pending | Browse reports and registered Chatbooks in Library while retaining kept-copy identity, source ownership, app-owned sharing, and the linked ZIP-pack manager. |
| [ADR-350](350-local-console-prompt-draft-shelf.md) | Accepted | Store explicitly managed unsent Console drafts in a capped, local-only shelf inside the Prompts database and promote them through existing Prompt and collection contracts. |
| [ADR-185](185-network-chat-ircv3-and-tldw-pydle-boundary.md) | Accepted; ADR-186 amendments proposed | Preserve the approved Network Chat ownership and separately maintained Codeberg pydle fork boundary. |
| [ADR-186](186-network-chat-handoff-reliability-amendments.md) | Proposed | Clarify bounded callback/transport delivery, late-reply isolation, current screen lifecycle and truthful release completion for the PTO handoff. |

| [ADR-194](194-structured-note-language-and-local-editor-validation.md) | Accepted | Persist portable note language and run source-preserving structured-document checks and formatting locally, with versioned sync and normal editor undo. |
| [ADR-197](197-console-hook-configuration-review.md) | Accepted | Review standalone user hook definitions before execution, with persistent local consent, next-Send admission, and native Console/Settings access. |
| [ADR-198](198-gc-policy-freeze-boot-heap.md) | Accepted | Freeze the long-lived heap at `_ui_ready` and after each screen pre-import pass (young collect first); keep CPython's default GC thresholds; never disable the collector. Partial win: shortens gen-2 pauses, does not remove them (TASK-33545). Amended 2026-10-10 (TASK-33620.15.3): the Console re-freezes at idle (full collect of the unfrozen heap first), and a compaction at 25% frozen growth bounds frozen garbage. Owner decision 2026-10-22 (TASK-33620.15.9): kept as built, accepting an idle compaction of about 235-490 ms CPU after a conversation switch. |
| [ADR-162](162-managed-agent-plugins.md) | Accepted | Manage immutable agent-capability packages with Git marketplaces, reviewed adapters, workspace activation and authenticated lifecycle recovery. |
| [ADR-163](163-expanded-console-hook-runtime.md) | Accepted | Extend shared hooks with explicit lifecycle events, structured effects, permission-gated MCP calls and bounded scheduler continuations. |
| [ADR-166](166-agent-assisted-archive-recovery.md) | Accepted | Search local archives from Console agents in either retrieval mode under Library authority, with exact-target confirmation and separate restoration/opening. |
| [ADR-210](210-console-region-ownership.md) | Accepted | Give each Console region one job — authority header, identity tab strip, one Chats browser, three-group Inspect, four-slot status strip, run-owning composer — and re-home every duplicated control. |
| [ADR-212](212-shared-adaptive-pane-shell.md) | Accepted | Share the adaptive pane shell (grips, messages, rail rows, compact search input) between the Library and Roleplay through destination classes, neutral resolver aliases and an opt-in Tab region. |
| [ADR-217](217-first-run-setup-shape-and-surfaces.md) | Accepted | One setup owner on a Textual-free setup core serves the first-run corridor (Quick 4 steps, Full 11), a re-run dashboard, single-step sheets and `tldw-cli setup --plain`; a stable step total; a Console probe-turn test message; provider keys stay in config.toml by default with the OS keychain optional. |
| [ADR-219](219-console-chat-destinations-and-bounded-starts.md) | Accepted | Let Console agents create workspace or casual drafts and start background work with destination defaults, scoped approvals, shared finite budgets, and durable recovery. |
| [ADR-351](351-file-notes-replica-retention.md) | Proposed | Bound the ADR-296 File Notes replica's recovery data: 50 most-recent checkpoints per unprotected note, 30-day tombstone/revision expiry on root change and session end, with protected paths and the most-recent tombstone never evicted. |
| [ADR-355](355-ruff-lint-gate.md) | Accepted | Gate ruff in CI: F-class findings stay at zero, and B/ASYNC/PLE debt is ratcheted per rule against a checked-in baseline produced by a pinned ruff version. |
| [ADR-357](357-lightweight-rag-state-path-resolution.md) | Accepted for implementation | Resolve protected RAG state paths and profile metadata without importing optional engines. Renumbered from the RAG draft of ADR-355. |
| [ADR-221](221-prompt-injection-cold-start-caches.md) | Accepted | Pay prompt-injection cold starts (book fetch, entry processing, pattern compilation) once per store generation: a monotonic WorldBookManager generation counter, a lock-guarded 8-conversation LRU of built processors keyed (conversation, character, generation), precompiled entry keys, and id-set recursion dedup; chat dictionaries adopt the same contract. |

| [ADR-211](211-ephemeral-provider-failure-presentation.md) | Accepted | Keep sanitized provider failure presentation transient across the gateway, agent outcome and Console while preserving typed fallback semantics and diagnostic persistence. |
| [ADR-224](224-conversation-timestamp-normalization.md) | Accepted | Migrate `conversations.last_modified` and `flashcards.next_review` to the ADR-173 canonical UTC shape (schema v78→v79) so the keyset, due-card, and character-list queries compare and order on raw indexed columns; a partial expression index serves the character visibility predicate and NOCASE order. |

| [ADR-182](182-personal-context-memory-evolution.md) | Accepted | Evolve memory through existing owners, starting with an offline baseline, truthful provenance and selection inspection, and measured local retrieval. |
| [ADR-201](201-versioned-profile-evidence-and-temporal-claims.md) | Accepted (design only) | Bind future V2 Personal Context evidence to exact source authority/version/span and distinguish support, approval and temporal claim changes. |
| [ADR-202](202-dependency-aware-personal-context-forgetting.md) | Accepted (design only) | Fence future forgetting across existing owners with source suppression, durable recovery and honest peer acknowledgements. |
| [ADR-203](203-personal-context-provider-disclosure-authority.md) | Accepted (design only) | Separate restrictive model audiences from Sync and agent authority using qualified destination/purpose-bound local grants. |
| [ADR-188](188-opt-in-proposal-only-memory-consolidation.md) | Accepted (design only) | Bound opt-in new-source consolidation to canonical proposals, exact foreground review and native disclosure/budget/recovery owners. |
| [ADR-189](189-reviewed-memory-feedback-and-repair-ownership.md) | Accepted (design only) | Route explicit corrections and repair through canonical profiles and foreground Notes/lessons, with bounded non-authorizing guidance. |
| [ADR-192](192-personal-context-v2-canonical-data-contract.md) | Accepted (design only) | Freeze inactive V2 aggregates, complete digest/attribution rules and restrictive disclosure without enabling native consumers. |
| [ADR-193](193-native-v2-profile-compatibility-and-admission.md) | Accepted (design only) | Require current profile-wide consumer qualification and exact native atomic admission before V2 use. |

| [ADR-232](232-console-learned-response-rules.md) | Accepted | Learn native Chat-scoped response rules, assess permitted execution evidence, and admit bounded correction through current Console custody; preserves source ADR-219 provenance. |
| [ADR-242](242-console-radio-portrait-performance.md) | Accepted (design only) | Add reviewed local six-pose character performances and output-timed TTS presentation within the existing Console rail; preserve moods, motion preferences and portable artwork formats. |
| [ADR-244](244-shared-console-ownership-and-mobile-supervision.md) | Accepted (design only) | Replace mobile-specific storage/execution with canonical Console ownership, retained served hosts, explicit mobile controls and recoverable history consolidation; supersedes ADR-234's split and amends ADR-236. |
| [ADR-385](385-ratatui-terminal-client-host-process-and-terminal-handoff.md) | Accepted 2026-12-13; rules 2 and 3 for Windows, provisional on Linux and macOS | Replace the Textual UI one destination at a time with a ratatui client of one Python host process that keeps all profile ownership and execution, share the terminal by guarded handoff, reuse ADR-244's Console protocol, gate even the opt-in shell on the Console spin fix, a hidden state, the start-up unlock and recovery, a guard against a second host and per-platform checks, and block Textual screen deletion on packaging, served-mode and CI decisions; amends ADR-244 decisions 6 and 9 and ADR-236 decision 2. |
| [ADR-285](285-native-phased-agent-workflows.md) | Accepted (design only) | Reuse Console execution for approved shared-worktree phases, with task scope, durable admission/results, active-time limits and explicit recovery. |
| [ADR-286](286-console-prompt-mix-ins.md) | Accepted (design only) | Add literal Before/After Mix-in library artifacts through the existing composer Prompts button, with chat-owned selections, exact retry snapshots and current-send-only caching semantics. |
| [ADR-356](356-native-phase-orchestration-runtime-ownership.md) | Accepted; implementation in progress | Rebuild PR3411 orchestration on native lifecycle owners, injected restrictions and supported recovery reconciliation, without Python implementation attestation. |
| [ADR-407](407-watchlist-briefing-clocks-and-activation.md) | Proposed | Keep one Watchlist briefing schedule with an explicit daily local time or rolling interval, consent and durable occurrence claims. |

| [ADR-366](366-tiered-development-and-release-ci.md) | Proposed; activation awaits live qualification | Bound development smoke with conservative broad fallback, immutable nightly regression and exact-candidate release gates on hosted runners. |

## Historical Decision Material

Some older decision material exists outside this directory. See [historical-index.md](historical-index.md). Historical entries are context, not canonical ADRs under the current immutability rules.

## When An ADR Is Required

Create or link an ADR when a task makes or changes a significant architectural choice, including:

- Storage, schema, migrations, sync, conflict policy, or data ownership.
- Provider/runtime boundaries, adapters, service contracts, or cross-module interfaces.
- Security, privacy, encryption, authentication, permissions, or data exposure.
- Dependency, framework, tooling, packaging, or runtime policy choices.
- Long-lived UX/application structure choices, such as navigation model or screen ownership.
- Decisions that reject a plausible alternative future contributors may ask about again.

Do not require an ADR for routine bug fixes, small UI polish, copy-only changes, mechanical refactors that preserve existing boundaries, test-only changes, or direct implementation of an existing ADR.

## Workflow

1. Read relevant ADRs before implementation planning.
2. Add an ADR check to every implementation plan:
   - `ADR required: yes/no`
   - `ADR path: backlog/decisions/NNN-short-title.md or N/A`
   - `Reason: brief explanation`
3. If an ADR is required, create it before implementation starts.
4. Link ADRs from Backlog task plans, Superpowers plans, and implementation notes when relevant.
5. At closeout, record ADRs created, superseded, or followed.

## Immutability

Accepted ADRs are immutable except for typo fixes, link repairs, or metadata that does not alter the decision. If a decision changes, create a new ADR and mark the old one as `Superseded by ADR-NNN`.

## Numbering rule

One number per decision. A new ADR takes the next free number, which is the
highest number in use plus 1 -- gaps are never backfilled.

If two files end up with the same number, the oldest file (by its `Date:`
field, else its add-commit time) keeps it. Each younger file takes the next
free number and gains a renumbering-provenance note naming its old number.

`scripts/check_adr_numbers.py` (run by `./scripts/preflight.sh` and the
required `derived-artifacts.yml` job) fails on any collision and names the next
free number. The 50 numbers that were shared before TASK-36943.3 were
renumbered on 2026-11-03; [renumbered-adr-index.md](renumbered-adr-index.md)
maps each old number to the files that held it and the number each holds now.
[renumbered-adr-references.tsv](renumbered-adr-references.tsv) lists every
reference in living material that was rewritten to a new number, with the file it
was attributed to. Done tasks, `Docs/QA/` reports and superpowers specs, plans and
reviews keep their original numbers; resolve those through the index.

## Naming

Use numeric filenames:

- `000-template.md`
- `001-short-title.md`
- `002-short-title.md`

Do not reuse numbers.

| [ADR-187](187-server-sharing-release-contracts.md) | Accepted | Consume durable clone receipts, paginated shared sources, and observed Notes link deletion versions without weakening server contracts. |
| [ADR-206](206-shared-ssrf-address-classification.md) | Accepted | One shared `Utils.egress.address_is_fetchable` predicate classifies resolved addresses for every fetch-side SSRF guard (egress pipeline and skill remote fetch); NAT64 `64:ff9b::/96` reconciled to rejected on both layers. |
| [ADR-208: DB migration .sql files are the executed source of truth](208-migration-sql-files-are-the-executed-source.md) | Migration .sql files execute; decorative twins deleted; packaging pins the file-backed set. |

| [ADR-227: Native Console goal runs](227-native-console-goal-runs.md) | Accepted | Bounded native goal iterations, evidence, storage and current-dev runtime integration; preserves source ADR-141 provenance. |
| [ADR-240: Retire the MCP destination; Settings hosts the Tools & MCP hub](240-mcp-destination-retirement-tools-hub-in-settings.md) | Accepted | Re-home the four-mode MCP workbench intact as a Settings category (ADR-172 retirement template); `mcp`/`tools_settings` alias Settings and ctrl+9 survives as a compatibility deep-link; amends ADR-015 (14 -> 13 destinations). |

| [ADR-243: Source-bound portrait compositing](243-source-bound-portrait-compositing.md) | Accepted for planning | Reusable manual expression regions, three component edits, exact local six-pose assembly and profile-local provenance; amends ADR-242 generation/authoring. |
| [ADR-250: Application services bundle](250-application-services-bundle.md) | Accepted; amended 2026-11-28 (TASK-41046, section 2 rule 3) | A frozen, typed, per-feature `ApplicationServices` bundle published once from `app_service_wiring`, with today's app attributes as shrink-only aliases and one shared `open_profile_storage` factory for the MCP server, mobile service and CLI tools; amends ADR-036's deferral clause. |

| [ADR-253](253-compact-discovery-before-plain-chat.md) | Accepted | Try budgeted compact discovery before plain chat and retain its ceiling during schema loading. |

| [ADR-282: Opt-in Console OS notification dispatch](282-console-os-notification-dispatch.md) | Accepted | Separate default-off desktop channel with fixed argv, bounded literal identity, content-free diagnostics, and timeout ownership through orderly process exit. |
| [ADR-286](286-console-prompt-mix-ins.md) | Accepted | Add literal Before/After Mix-in library artifacts through the existing composer Prompts button, with chat-owned selections, exact retry snapshots and current-send-only caching semantics. |

| [ADR-358: Bug report evidence and sharing](358-bug-report-evidence-and-sharing.md) | Accepted for implementation planning | Copy one bounded, user-reviewed Markdown report from retained logs and governed Console evidence, with diagnostic facts by default and redacted tool content only by opt-in. |
| [ADR-359](359-isolated-self-hosted-ci-runners.md) | Accepted; host qualified | Separate disposable local CI test/control pools, repository-scoped registration and hosted rollback. |
| [ADR-376](376-writing-destination-and-two-mode-harness.md) | Accepted | Promote `writing` to a top-level shell destination (`f10`) in lockstep with `SHELL_DESTINATION_ORDER`/`SHELL_DESTINATION_SHORTCUTS`, use two CSS-switched modes on one mounted `WritingScreen`, and amend ADR-071 with a duck-typed screen-local `handle_focus_toggle()` hook for `ctrl+shift+f`. |
| [ADR-417](417-writing-background-helpers-and-quiet-inbox.md) | Accepted | Persist Writing background helper jobs in `writing.local` (`v0 → v1` schema + `recovery.py` migration) and run bounded read-only Research/Character/World-Info/Custom helpers through an app-lived, review-first `WritingHelperRuntime` Quiet Inbox. |

### Console approval resync references

| Decision | Status | Scope |
| --- | --- | --- |
| [ADR-235](235-console-approval-interaction-and-feedback.md) | Accepted | Captured Console approval actions, supported choices, lazy Details and observed decision feedback; existing grant authority/lifetimes preserved. |
| [ADR-354](354-served-webauthn-passkey-login.md) | Accepted | Served WebAuthn passkeys; younger decision renumbered from235 under the oldest-Date ownership rule, with authentication behavior unchanged. |

## Console resource retirement and rendering decisions

| Decision | Status | Scope |
| --- | --- | --- |
| [ADR-225](225-app-scoped-sqlite-retirement.md) — App-scoped SQLite retirement | Accepted | Retire settled app-owned native connections after their producers, preserving borrowers. |
| [ADR-226](226-lazy-textual-strip-cache-allocation.md) — Lazy Textual Strip caches | Accepted | Defer each native FIFO allocation until first use. |
| [ADR-360](360-beautifulsoup4-core-dependency.md) — BeautifulSoup dependency | Accepted | Declare the installed dependency directly. |
| [ADR-361](361-owner-free-textual-background-color-cache.md) — Textual background colors | Accepted | Use color keys and detached per-owner results. |
| [ADR-362](362-owner-local-textual-box-model-results.md) — Textual BoxModel results | Accepted | Reuse equal results on each native widget owner. |
| [ADR-363](363-console-render-pass-backdrop-tints.md) — Console backdrop tint reuse | Accepted | Reuse color pairs within one live render pass. |
| [ADR-364](364-finalized-style-owner-retirement-rejected.md) — Finalized Style ownership | Accepted | Preserve Textual's native finalized Style ownership. |
| [ADR-365](365-console-transcript-viewport-ownership.md) — Console transcript viewport ownership | Accepted | Fence actions to their activation and retain one passive previous viewport. |
| [ADR-436](436-console-conversation-outputs-read-projection.md) — Conversation Outputs | Accepted | List outputs at read time from their existing owners, with no new store. |
| [ADR-437](437-inherited-tool-permission-markers.md) — Inherited tool permission markers | Accepted | Record definition changes on the owning grant and repair incomplete markers before workspace binding. |

## Dual-harness & 200-dev rollout decisions

| Decision | Status | Scope |
| --- | --- | --- |
| [ADR-425](425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md) | Proposed 2026-12-21 | First-class `tldw_server` LLM gateway for local Console agent loops, OpenAI Responses native tools, Anthropic signed thinking replay, native Claude/ChatGPT OAuth refresh + gateway failover, DeepSeek parity, and OS keyring default for provider keys. |
| [ADR-426](426-dual-posture-shell-and-cross-platform-sandboxing.md) | Proposed 2026-12-21 | Dual-posture shell execution amending ADR-094: host dev-env passthrough, reviewed command-prefix allowlists, PTY/ConPTY, background processes, plus Docker/Podman and native OS sandbox tiers across macOS, Linux, and Windows. |
| [ADR-427](427-windows-process-tree-containment-parity.md) | Proposed 2026-12-21 | Cross-platform process-tree containment amending ADR-163/285: wire Win32 Job Objects from `ExecutorProcessTree` into run hooks, hooks v2, phased workflows, and skill script runner with 3-OS CI qualification. |
| [ADR-428](428-multi-instance-headless-cli-and-antigravity-interop.md) | Proposed 2026-12-21 | Per-process run leases for multi-instance safety, `--cwd` + headless `-p`/`--mode json`/`--mode rpc` CLI modes, `.agents/skills/` + MCP OAuth 2.1, agentic MCP delegation + real ACP JSON-RPC server, and org-managed fleet config/packaging. |
