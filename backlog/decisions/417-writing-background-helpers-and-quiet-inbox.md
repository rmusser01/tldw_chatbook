# ADR-417: Writing Background Helpers, `writing.local` Schema v1, and Quiet Inbox

Status: Accepted
Date: 2026-12-14
Renumbering-Provenance: Originally drafted as ADR-383 (then renumbered to ADR-414); renumbered to ADR-417 under the 2026-10-25 oldest-Date ownership rule because ADR-383 belongs to 383-console-audio-notifications.md and ADR-414 belongs to 414-static-typecheck-gate.md.
Related ADRs: [ADR-376](376-writing-destination-and-two-mode-harness.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md)
Related Spec: [Writing Background Helpers & Quiet Inbox — Design Spec (Spec 2)](../../Docs/superpowers/specs/2026-12-14-writing-background-helpers-design.md)
Related Plan: [Writing Background Helpers & Quiet Inbox Implementation Plan](../../Docs/superpowers/plans/2026-12-14-writing-background-helpers.md)

## Context

`WritingScreen` (`ADR-376`) provides a distractionless Quiet drafting surface and a slim Workbench sidepanel (`WritingAgentPanel`) with a read-only streaming chat assistant behind `WritingAssistantBackend`. Authors drafting long-form scenes frequently need to offload supporting tasks — researching a topic across their project, Library RAG, and the web; sketching a character profile; drafting a world-info/lore entry; or running a quick custom background brief — without leaving Quiet mode or having an agent silently mutate their manuscript or Story Bible mid-sentence.

Supporting durable background helpers requires:
1. A persistent local inbox store so unreviewed briefs and drafted cards survive app restarts and interrupted runs can be retried cleanly, while supporting both `local` and `server`-backed Writing projects without cross-source collisions or breaking `Writing_Interop/recovery.py`'s Backup/Recovery schema validation.
2. A bounded, app-lived background execution runtime that keeps running across screen switches (`Writing` ↔ `Library` ↔ `Console`), stays isolated from Chat streaming cancellation, enforces zero boot-time import growth, and honors `WritingScopeService`'s off-loop `ProducerLifetime` maintenance-drain contract.

## Decision

1. **Persist background helper jobs in `writing.local` (`PRAGMA user_version` `0 → 1`) with Backup/Recovery migration contract:**
   - Add `writing_helper_jobs` and `idx_writing_helper_jobs_scope` in `tldw_chatbook/Writing_Interop/local_writing_service.py` via an idempotent `0 → 1` schema upgrade setting `PRAGMA user_version = 1`.
   - Scope every job explicitly by `(source, project_id)` (`source` in `{"local", "server"}`) with **no** `FOREIGN KEY(project_id)` constraint so server-backed Writing projects store review-first inbox items in the same local SQLite database without colliding with local project IDs.
   - Update `tldw_chatbook/Writing_Interop/recovery.py` to declare `_VERSIONS = (0, 1)`, preserve `(0, (...))` in `_SCHEMA` for existing backups, add `(1, (...))` capturing the exact `_catalog(connection)` SQL tuple (tables and explicit index), and register the `(0, 1, ...)` SQL migration tuple matching `Research_Interop/recovery.py`.
   - Aligned with `DB/recovery_sqlite.py`: restored backups containing historical `queued`/`running` rows never auto-execute; startup recovery (`recover_interrupted_helper_jobs`) marks them `interrupted` so they remain inert evidence until the writer explicitly clicks Retry.

2. **Off-loop `@producer_call` routing and source-pinned Save:**
   - Expose local-inbox CRUD on `WritingScopeService` decorated with `@producer_call` and executed exclusively via `_OffThreadWritingBackend` (`writing-backend` single-worker executor) against `self.local_service`, regardless of whether the UI is viewing `local` or `server` projects.
   - Every review-first Save action (`create_character`, `link_scene_character`, `create_world_info`, `link_scene_world_info`, `create_citation`) explicitly passes `mode=job.source`, normalizes payloads against the strict Pydantic contracts shared with `ServerWritingService` (`CharacterRole`, `WorldInfoKind`, `ManuscriptCitationCreate`), and targets the captured `origin_scene_id` (falling back safely if deleted — never silently linking to a newly opened unrelated scene).

3. **App-lived, bounded, read-only `WritingHelperRuntime`:**
   - Attach `app._writing_helper_runtime` lazily on first `WritingScreen` mount and read it directly via `try/except AttributeError` in `app_services.py` (zero boot-time imports; zero `getattr(app, ...)` lookups; zero line growth in `app.py`).
   - Run at most 2 concurrent background jobs (`asyncio.Semaphore(2)`), using isolated per-job `ConsoleProviderGateway` instances and per-job `asyncio.Event` cancellation completely decoupled from `WritingAgentPanel` Chat's `_generation` counter and `WritingScreen.on_unmount()`.
   - Hook graceful teardown into `tldw_chatbook/app_lifecycle.py` shutdown so running tasks cancel cleanly with `cancel_reason = "shutdown"` and persist `status = "interrupted"` (distinct from user-initiated `cancel_reason = "user"` → `status = "cancelled"`).
   - Keep all 4 helper pipelines (`research`, `character`, `world_info`, `custom`) strictly read-only until explicit Save in the Inbox, with deterministic `[S1]` citation grounding for Research (via `research_scene`, `run_library_rag_search`, and a shared structured `Tools.web_tool_impls.web_search_items` helper) and zero prose mutation.

## Alternatives Considered

- **Full `AgentService` / `ToolCatalogRegistry` multi-turn sub-agent runs per helper:** Rejected — pulls interactive tool-permission stores, hooks, approval modals, higher latency/cost variance, and heavy import footprints into a quiet writing harness; deep multi-step investigations already escalate via **Open in Console**.
- **Reuse Console's `AgentRuns` database for Writing inbox items:** Rejected — couples Writing's review-first Story Bible draft/citation payloads and project/scene linkage to Console's generic run lifecycle and mixes Console run history with Writing drafts.
- **Keep helper inbox ephemeral in memory:** Rejected — loses completed research briefs and drafted character/lore cards on app restart or crash, undermining trust in background delegation.
- **Create a separate SQLite database file (`writing_helpers.db`):** Rejected — introduces a new private-SQLite owner, backup-discovery entry, and recovery adapter when `writing.local` already owns local Writing state and supports clean `v0 → v1` migrations.

## Consequences

- **Positive:** Quiet, review-first background research and Story Bible drafting that survives screen switches and restarts; zero boot-time CSS (`+0` bytes to `_variables.tcss`) or Python import overhead; full Backup/Recovery compatibility across `v0` and `v1` `writing.local` databases; zero cross-source writes between Local and Server Writing projects.
- **Trade-offs:** Research helpers perform bounded single-pass retrieval + synthesis rather than open-ended multi-hop crawling; adding `v1` to `writing.local` requires keeping `Writing_Interop/recovery.py`'s exact `_SCHEMA` tuple in lockstep with `LocalWritingService._init_schema()`.

## Links

- [ADR-376: Top-level Writing destination (`f10`) and two-mode harness](376-writing-destination-and-two-mode-harness.md)
- [ADR-150: Design token system and design language](150-design-token-system-and-design-language.md)
- [ADR-299: TUI keybinding and footer hint conventions](299-tui-keybinding-and-footer-hint-conventions.md)
- [Spec: Writing Background Helpers & Quiet Inbox (Spec 2)](../../Docs/superpowers/specs/2026-12-14-writing-background-helpers-design.md)
- [Plan: Writing Background Helpers & Quiet Inbox](../../Docs/superpowers/plans/2026-12-14-writing-background-helpers.md)
