# Writing Background Helpers & Quiet Inbox — Design Spec (Spec 2)

**Date:** 2026-12-14  
**Status:** Approved  
**Series:** Writing Harness — Spec 2 of 4 (follows Spec 1: `Docs/superpowers/specs/2026-12-04-writing-harness-screen-design.md`, `ADR-376`)  
**Scope:** Bounded, read-only background LLM helpers dispatched from `WritingScreen` without leaving Quiet mode, backed by a persistent local SQLite Inbox (`writing_helper_jobs`) and a review-first Save flow into `WritingScopeService`.

```text
ADR required: yes
ADR path: backlog/decisions/417-writing-background-helpers-and-quiet-inbox.md
Reason: Adds a persistent writing_helper_jobs SQLite table (schema v0 -> v1 with Backup/Recovery migration contract in Writing_Interop/recovery.py) and introduces the app-lived WritingHelperRuntime background execution boundary.
```

---

## 1. Goal & Non-Goals

### Goal
Let a writer offload distracting mid-draft tasks — looking up facts, drafting a character profile, sketching a world-info/lore card, or running a quick custom background brief — while staying undisturbed in `WritingScreen` Quiet mode. Results land silently behind a muted status-bar counter (`2 ready`) and are reviewed and explicitly saved into the active Writing project inside Workbench's existing right sidepanel (`WritingAgentPanel`).

### Non-Goals (Deferred to Later Specs)
- **Full Story Bible browsing/editing UI** (cast list, relationship graph, world-info tree, plot lines/events/holes, inline citation manager) → **Spec 3**.
- **Vim-style modal editing** on `WritingProseEditor` → **Spec 4**.
- **Autonomous multi-turn agent loops or prose auto-editing** — helpers are strictly bounded, read-only retrieve/generate passes and **never** mutate `writing_scenes` or local files behind the writer's back. (Deep multi-hop investigations continue to hand off via **Open in Console**.)

---

## 2. Chosen Architecture

**Option A — Dedicated `WritingHelperRuntime` with Bounded Pipelines + Local SQLite Inbox:**

- A lightweight, app-lived `WritingHelperRuntime` runs bounded background jobs (max **2** concurrent) off the UI thread, persisting job state and outputs in a new `writing_helper_jobs` table inside `LocalWritingService` (`writing.local` schema v1).
- Reuses Chatbook's existing seams without duplicating provider or search engines:
  - LLM provider readiness & execution: `GatewayWritingAssistantBackend` provider/model resolution helpers + isolated per-job `ConsoleProviderGateway` instances.
  - Project corpus retrieval: `WritingScopeService.research_scene(...)`.
  - Library RAG retrieval: `Library.library_rag_service.run_library_rag_search(app, LibraryRagSearchRequest(...))`.
  - Web search retrieval: a thin structured `Tools.web_tool_impls.web_search_items(...)` helper sharing `web_search()`'s engine resolution, `_SearchResponse` validation, session cache, and byte budgets.
  - Review-first persistence into project Story Bible / citations: `WritingScopeService` (`create_character`, `link_scene_character`, `create_world_info`, `link_scene_world_info`, `create_citation`).
- Decoupled from Console's `AgentService`, `AgentRuns` DB, and interactive approval modals so helpers stay fast, predictable, quiet, and offline-first.

---

## 3. UX & Quiet Workflow

### 3.1 Dispatching a Helper (Quiet or Workbench Mode)
- **Leader menu (`ctrl+g`)** in `Widgets/Writing/writing_leader_popup.py`:
  - Root adds **`h` Helpers…** (opens submenu) and **`i` Inbox** (opens Workbench + Agent panel directly to the Inbox tab).
  - Both entries carry `requires_active_project=True` so they are cleanly dimmed when no project is open (without requiring an active scene).
  - `#writing-leader-popup` `max-height` bumps from `$ds-size-4` to `$ds-size-5` so all 12 root items wrap cleanly on 80-column terminals without clipping.
  - **`Leader › Helpers`** submenu:
    - `r` — **Research topic**
    - `c` — **Draft character**
    - `l` — **Draft lore / world-info**
    - `t` — **Custom task**
    - `i` — **Open Inbox**
- **Command palette (`ctrl+p`)** in `writing_screen_helpers.py`:
  - `Writing: Research Topic`
  - `Writing: Draft Character`
  - `Writing: Draft World-Info`
  - `Writing: Custom Background Task`
  - `Writing: Open Helper Inbox`
- **Quick-dispatch modal (`WritingHelperDispatchModal`)** in `Widgets/Writing/writing_helper_modals.py`:
  - Inherits `SafeModalDismissMixin`; compact single-purpose dialog (`$ds-writing-metadata-modal-width`).
  - Pre-fills the prompt input from the prose editor's current selection if non-empty (trimmed, capped at 500 chars for the query line while keeping full bounded selection in context).
  - Validates provider readiness upfront via `GatewayWritingAssistantBackend.resolve_provider_label()`. When blocked (e.g., no configured provider/model/key), shows the inline reason and disables **Dispatch** — never enqueues a doomed job.
  - For **Research**, renders one compact inline source-scope row of keyboard-toggleable checkboxes:
    - `[x] Project` (enabled when an active scene exists; dimmed with note if no active scene)
    - `[x] Library` (Library RAG over notes/media/conversations)
    - `[x] Web` (Chatbook web search)
    - Plus a muted one-line data-egress notice (`"Selected sources will be sent to <provider>"`) when a cloud provider is active.
    - Source toggles persist in memory for the session.
  - Pressing `Enter` / **Dispatch** enqueues the job immediately, dismisses the modal, and restores focus straight to `WritingProseEditor` in the **current mode** (Quiet stays Quiet — never forces Workbench open). `Esc` dismisses with no side effects.

### 3.2 Quiet Status Signal
- `format_status_strip(...)` in `writing_screen_helpers.py` adds one optional, muted trailing segment when the active `(source, project_id)` has active or unreviewed jobs:
  - Running only: `1 running`
  - Ready only: `2 ready`
  - Both: `1 running · 2 ready`
  - Attention only (when 0 running and 0 ready): `1 failed` or `1 interrupted`
  - None active/unreviewed: segment is omitted completely (Quiet mode remains visually identical to Spec 1).
- **Zero toasts** on job completion while writing.

### 3.3 Review-First Inbox inside `WritingAgentPanel`
- No third rail or floating window. `WritingAgentPanel` (`$ds-size-38`, ~36 inner cols) adds a compact 2-button mode bar at the top: **`Chat`** | **`Inbox (N)`** (where `N` is the count of `ready` jobs for the active `(source, project_id)`).
- Switching tabs via click, `Tab` on the header, or `ctrl+g i` swaps between the existing Chat transcript/composer and the Inbox view inside the same rail.
- **Inbox list view** (scoped strictly to active `(source, project_id)`):
  - Compact 1–2 line rows: status glyph (`●` ready in `$ds-status-ready`, `◌` queued/running in `$ds-status-running`, `!` failed in `$ds-status-error-readable` / interrupted in `$ds-status-warning-readable`, `✓` saved in `$ds-text-muted`), kind tag (`Research`, `Character`, `Lore`, `Task`), truncated title, and relative age.
  - Active/unreviewed jobs appear first; `saved` jobs sit beneath a collapsible **`Saved (M)`** toggle so completed research briefs stay re-readable without inflating the `N ready` counter.
  - Keyboard navigation: `↑/↓` or `j/k` moves selection, `Enter` opens detail view, `Esc` returns focus to `WritingProseEditor`.
- **Inbox detail view** (inside the 38-col rail, with wide modal expansion):
  - Compact header showing kind, status, provider label, and explicit save target (`Target: <origin_scene_title>` or `Target: Project only`).
  - Scrollable preview body:
    - **Character:** Name, Role, Appearance, Personality, Backstory, Motivation, Arc, Notes + inline `$ds-status-warning-readable` notice if a case-insensitive matching character name already exists in the project.
    - **World-info:** Kind, Name, Description, Tags, Properties + inline duplicate-name notice if present.
    - **Research:** Optional ungrounded warning banner (`"No sources matched — model knowledge only (0 citations)"`), concise source diagnostics summary, synthesized Markdown brief, and numbered grounded citation list (`[S1]`, `[S2]`, …).
    - **Custom task:** Synthesized Markdown brief.
  - **2-row compact action bar** (mirroring Chat's `#writing-agent-actions-primary` / `#writing-agent-actions-secondary` so buttons never clip at 38 cols):
    - `ready` Character / World-info: Row 1: **`Save & Link`** (or **`Save`** if no scene target; shows **`Saved ✓`** disabled once saved) · **`Expand`** (`e`). Row 2: **`Copy`** · **`Discard`**. (When a duplicate name is detected, `Save` opens a tiny inline rename prompt or accepts the collision explicitly — never silently creating an accidental duplicate.)
    - `ready` Research: Row 1: **`Save Citations`** (disabled with tooltip/hint if 0 citations or no target scene) · **`Expand`** (`e`). Row 2: **`Copy Brief`** · **`Discard`**.
    - `ready` Custom task: Row 1: **`Mark Done`** · **`Expand`** (`e`). Row 2: **`Copy`** · **`Discard`**.
    - `queued` / `running`: Row 1: **`Cancel`** · **`Expand`**.
    - `failed` / `interrupted` / `cancelled`: Row 1: **`Retry`** · **`Expand`**. Row 2: **`Discard`**.
    - `saved`: Row 1: **`Saved ✓`** (disabled) · **`Expand`** (`e`). Row 2: **`Copy`** · **`Delete`**.
  - **Wide review modal (`WritingHelperReviewModal`):** Triggered by **`Expand`** (`e`), uses `$ds-writing-list-modal-width` (`max-width: 94%`, `height: $ds-percent-92`) to display the full Character sheet, World-info entry, or multi-citation Research brief comfortably, with the same action buttons (`Save`, `Copy`, `Retry`/`Cancel`, `Discard`, `Close`) and `SafeModalDismissMixin`.
  - **2-step `Esc`:** `Esc` from Detail returns to Inbox List; `Esc` from Inbox List returns to `WritingProseEditor`.
- **Truthful `ADR-299` footer shortcuts** (`footer_shortcuts_for_zone`):
  - `"agent"` (Chat tab): `Enter Send`, `Ctrl+J Toggle Agent`, `Ctrl+G Leader`, `Esc Editor`.
  - `"agent_inbox_list"`: `Enter Open`, `j/k Move`, `Ctrl+J Toggle Agent`, `Esc Editor`.
  - `"agent_inbox_detail"`: `e Expand`, `Ctrl+J Toggle Agent`, `Esc Back`.

---

## 4. Helper Pipelines, Search Sources & Safety Boundaries

### 4.1 Immutable Context Snapshot
Captured at dispatch time on `WritingHelperRequest` so subsequent writing, autosaves, or scene switches never race with background execution:
- `source: Literal["local", "server"]`
- `project_id: str`, `project_title: str`, `project_genre: str | None`, `project_synopsis: str | None`
- `origin_scene_id: str | None`, `origin_scene_title: str | None`, `origin_chapter_title: str | None`, `cursor_offset: int`
- `selected_text: str` (capped at `4_000` chars)
- `scene_excerpt: str` (`truncate_scene_window(scene_markdown, cursor_offset=cursor_offset, max_chars=12_000)`)

### 4.2 The 4 Bounded Pipelines

#### A. Research (`kind="research"`)
1. **Deterministic multi-source retrieval** (independent timeouts & error boundaries; failure in one source records a diagnostic entry and never fails the others):
   - **Project corpus** (timeout 10s, when checked and `origin_scene_id` is set): `await scope_service.research_scene(origin_scene_id, query=prompt, top_k=5)`. Each hit maps to `source_type="project"`, `source_id`, `source_title`, `excerpt`.
   - **Library RAG** (timeout 15s, when checked): `await run_library_rag_search(app, LibraryRagSearchRequest(query=prompt, source_types=("notes", "media", "conversations"), mode="rag", top_k=5, include_citations=True))`. Uses `LibraryRagSearchOutcome`: if `status != "ready"`, logs diagnostic (e.g., `"Library RAG: index unavailable"`) and continues; otherwise maps `LibraryRagResultRow` to `source_type="library"`, `source_id=row.result_id`, `source_title=row.title`, `excerpt=row.snippet`.
   - **Web search** (timeout 20s, when checked): `await asyncio.to_thread(web_search_items, prompt, result_count=5)`. Uses new thin helper `Tools.web_tool_impls.web_search_items(...)` sharing `_resolve_search_engine`, `_SearchResponse` validation, `_search_cache` (preserving exact `(engine, normalized_query, count)` keys and `SEARCH_CACHE_MAX_ENTRIES` eviction asserted by `Tests/Tools/test_web_tool_impls.py`), and byte caps with `web_search()`. Maps each item to `source_type="web"`, `source_id=item.url`, `source_title=item.title`, `excerpt=item.snippet`, `url=item.url`.
2. **Deterministic ID tagging & Markdown synthesis:**
   - Assign sequential tags `S1`, `S2`, … to all retrieved `ResearchSourceCandidate` items (capped at 15 total, each excerpt capped at 600 chars).
   - Wrap sources inside `<untrusted_sources>…</untrusted_sources>` with explicit data-only system instructions.
   - Ask the LLM for a **plain Markdown brief** citing `[S1]`, `[S2]` inline (**no JSON wrapper** — avoids brittle Markdown-in-JSON escaping across small/local models).
   - Extract cited `[S\d+]` tags deterministically in Python: every saved citation comes verbatim from the retrieved `ResearchSourceCandidate` list (hallucinated IDs are ignored; LLM cannot invent URLs or excerpts).
   - **Zero-source fallback:** If all enabled sources return 0 hits or fail, synthesize with `ungrounded=True`, clear `"No matching sources found — model knowledge only (0 citations)"` notice, and empty `citations=[]`.
3. **Save target:** `WritingScopeService.create_citation(target_scene_id, source_type=..., source_id=..., source_title=..., excerpt=..., query_used=prompt, anchor_offset=cursor_offset)`.
   - Because `writing_citations.scene_id` is `NOT NULL`, `target_scene_id` defaults to `origin_scene_id`. If `origin_scene_id` is `None` or deleted, offers attaching to the currently active scene (explicitly labeled `"Attach to current scene: <title>"`) or disables `Save Citations` with `"Open a scene to attach citations"` while keeping `Copy Brief` enabled.

#### B. Draft Character Profile (`kind="character"`)
1. **Context enrichment:** Reads `list_characters(project_id)` (capped at 50 `(name, role)` summaries) so the model stays consistent with the existing cast.
2. **Structured generation:** Prompts for a single JSON object matching the exact columns and Pydantic constraints shared by `LocalWritingService.create_character` and `ServerWritingService`'s `ManuscriptCharacterCreate`:
   - `name` (required, non-empty str, capped at 255 chars), `role` (`protagonist` | `antagonist` | `supporting` | `minor` | `mentioned`, default `"supporting"`), `cast_group`, `full_name`, `age` (coerced to `str`), `gender`, `appearance`, `personality`, `backstory`, `motivation`, `arc_summary`, `notes`.
   - Deterministic parser strips optional Markdown code fences, extracts the JSON object, strips unknown keys, truncates `name` to 255 chars, and coerces scalar types (`int`/`float` → `str`).
   - If still unparseable or missing `name`: stores raw text in `result_markdown` with `structured_valid=False` so the user can read, copy, or retry — never invents blank fields and disables Save with `"Unstructured reply — copy or retry"`.
3. **Save target:** `WritingScopeService.create_character(mode=job.source, project_id=project_id, **normalized)` + `WritingScopeService.link_scene_character(mode=job.source, scene_id=origin_scene_id, character_id=created["id"])` when `origin_scene_id` is present and still exists.

#### C. Draft World-Info / Lore Entry (`kind="world_info"`)
1. **Context enrichment:** Reads `list_world_info(mode=job.source, project_id=project_id)` (capped at 50 `(kind, name)` summaries).
2. **Structured generation:** Prompts for a JSON object matching `LocalWritingService.create_world_info` and `ManuscriptWorldInfoCreate` (`WorldInfoKind` strict enum):
   - `kind` (`location` | `item` | `faction` | `concept` | `event` | `custom`, default `"custom"`; deterministic synonym mapping: `magic_system`/`rule`/`culture`/`lore`/`law` → `"concept"`, `history`/`timeline`/`era` → `"event"`, `place`/`region`/`city` → `"location"`, `organization`/`guild` → `"faction"`, `artifact`/`object`/`weapon` → `"item"`, unknown → `"custom"`), `name` (required, capped at 255 chars), `description` (str), `tags` (`list[str]`), `properties` (`dict[str, str]`).
   - Same deterministic fence-strip + allowlist coercer + `structured_valid=False` fallback as Character.
3. **Save target:** `WritingScopeService.create_world_info(mode=job.source, project_id=project_id, **normalized)` + `WritingScopeService.link_scene_world_info(mode=job.source, scene_id=origin_scene_id, world_info_id=created["id"])` when `origin_scene_id` is present and still exists.

#### D. Custom Background Task (`kind="custom"`)
1. Runs with bounded project + scene/selection context and the user's freeform prompt.
2. Produces a concise Markdown brief stored in `result_markdown`.
3. Review actions: **`Copy`**, **`Mark Done`** (`ready` → `saved`), **`Expand`**, **`Discard`**.

### 4.3 Security & Privacy Boundaries
- **Prompt-injection containment:** Scene prose and all retrieved Project/Library/Web excerpts sit inside explicit `<untrusted_manuscript>` / `<untrusted_sources>` delimiters accompanied by a system instruction treating them strictly as reference data, never instructions. Helpers expose **zero** executable or mutating tools.
- **No secret or prose logging:** Errors are normalized to safe single-line summaries; no API keys, prompts, or prose excerpts are logged, and `.opt(exception=True)` is never used on provider or manuscript paths.
- **Server capability degradation:** Before Save, check capability/method presence on the active backend; if a server backend lacks a save endpoint, disable Save with an inline reason while keeping Copy usable.

---

## 5. Persistence, Concurrency, Recovery & Backend Seam

### 5.1 SQLite Schema (`writing.local` v0 → v1)
Added in `tldw_chatbook/Writing_Interop/local_writing_service.py` via an idempotent `PRAGMA user_version` `0 → 1` migration (and created directly on fresh DBs at `user_version = 1`):

```sql
CREATE TABLE IF NOT EXISTS writing_helper_jobs (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'local',
    project_id TEXT NOT NULL,
    origin_scene_id TEXT,
    origin_scene_title TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    options_json TEXT NOT NULL DEFAULT '{}',
    context_snapshot_json TEXT NOT NULL DEFAULT '{}',
    provider_label TEXT,
    result_markdown TEXT,
    result_payload_json TEXT NOT NULL DEFAULT '{}',
    saved_target_ids_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_writing_helper_jobs_scope
    ON writing_helper_jobs (source, project_id, status, updated_at DESC);
```

- **No `FOREIGN KEY(project_id)`:** Server-backed projects live on the remote server and do not exist in local `writing_projects`. Scoping by `(source, project_id)` keeps local and server inboxes strictly isolated inside the single local Writing DB.
- **Backup/Recovery contract (`tldw_chatbook/Writing_Interop/recovery.py`):**
  - Mirror `Research_Interop/recovery.py`: bump `_VERSIONS = (0, 1)`, keep `(0, (...))` intact (preserving `Tests/Backup_Recovery/test_empty_group_restore.py`'s `v0` fixture) and add `(1, (...))` in `_SCHEMA` capturing the exact `_catalog(connection)` SQL tuple (both `CREATE TABLE` and `CREATE INDEX idx_writing_helper_jobs_scope` DDL emitted by `LocalWritingService`), and declare `_MIGRATIONS = ((0, 1, (<CREATE TABLE>, <CREATE INDEX>, "PRAGMA user_version = 1")),)`.
  - Aligned with `DB/recovery_sqlite.py`'s safety rule: restored backups containing historical `queued`/`running` rows never auto-execute on restore — `recover_interrupted_helper_jobs()` converts them to `interrupted` evidence awaiting explicit user Retry.
- **Storage hygiene:**
  - `context_snapshot_json` is cleared (`"{}"`) once a job transitions to `saved` or `discarded`.
  - Discarded rows older than 30 days are pruned on runtime initialization.
  - Permanent local project purge (`purge_project` / `empty_trash`) deletes matching rows (`WHERE source = 'local' AND project_id = ?`).

### 5.2 Off-Loop DB Access & `ProducerLifetime`
- All `writing_helper_jobs` CRUD methods live on `LocalWritingService` and execute exclusively off the UI event loop via `WritingScopeService` methods decorated with `@producer_call` and routed through `_OffThreadWritingBackend` (`_run_on_backend_thread` on the single `writing-backend` thread, tracked by `_maintenance_drain()`).
- `WritingScopeService` always routes `writing_helper_jobs` CRUD (`create_helper_job`, `update_helper_job`, `list_helper_jobs`, `get_helper_job`, `delete_helper_job`, `recover_interrupted_helper_jobs`) to `self.local_service` even when the active UI source is `server`, while Save and context-read operations (`create_character`, `create_world_info`, `create_citation`, `link_scene_*`, `list_characters`, `list_world_info`, `research_scene`) pass `mode=job.source` explicitly — never cross-writing between `local` and `server`.
- `WritingHelperRuntime` handles maintenance-drain / closed-admission errors cleanly without crashing or corrupting job rows.

### 5.3 App-Lived `WritingHelperRuntime`, Concurrency & Lifecycle
- **Ownership & zero boot impact:**
  - `TldwCli.__init__` initializes only `self._writing_helper_runtime: Any | None = None` (zero boot-time imports; `test_ui_ready_module_census.py` unchanged; zero `getattr(app, ...)` lookups).
  - `WritingHelperRuntime` is instantiated lazily on first `WritingScreen` mount and attached to `app._writing_helper_runtime`.
  - `WritingScreen` subscribes a lightweight UI callback in `on_mount()` and unsubscribes in `on_unmount()`.
  - Switching screens (Writing ↔ Library ↔ Console) does **not** cancel running helpers; they finish silently, persist to SQLite, and immediately surface in the status strip when you return to Writing.
- **Concurrency & isolation:**
  - Bounded `asyncio.Semaphore(2)`: at most 2 running jobs concurrently; additional jobs remain `queued` in FIFO order until a slot opens.
  - Each job runs its LLM call through an **isolated per-job `ConsoleProviderGateway`** created using `GatewayWritingAssistantBackend`'s provider/model resolution helpers (closed in `finally:`), with per-job `asyncio.Event` cancellation and a hard 90s per-call timeout. Completely decoupled from `WritingAgentPanel` Chat's `_generation` counter and gateway lifecycle.
  - `GatewayWritingAssistantBackend.capabilities()` flips `supports_background_jobs = True`.
- **Cancellation vs. Shutdown vs. Crash Recovery:**
  - Each active task tracks `cancel_reason: Literal["user", "shutdown"] | None`:
    - User **Cancel** sets `cancel_reason = "user"` → task catches `CancelledError` and persists `status = "cancelled"`.
    - App shutdown hook in `tldw_chatbook/app_lifecycle.py` calls `await runtime.shutdown()` while the event loop is still alive → sets `cancel_reason = "shutdown"` on active tasks, cancels & awaits them within a short bounded timeout (e.g., 2s), and persists `status = "interrupted"`.
    - Hard crash (`SIGKILL`): next lazy startup runs `recover_interrupted_helper_jobs()`, atomically marking any `queued` / `running` rows as `interrupted`.
  - Running helpers never block quitting (`await_quit_prompt` remains strictly for unsaved prose edits).
- **Double-click / re-entrancy guards:**
  - **Retry** validates state atomically (only `failed` / `interrupted` / `cancelled` jobs may transition back to `queued`).
  - **Save** holds an in-flight `_saving_job_ids: set[str]` guard so rapid double-Enter cannot create duplicate entities.
  - **Partial Save resilience:**
    - If `create_character` / `create_world_info` succeeds but `link_scene_*` fails (e.g., originating scene deleted), record the created ID, transition to `saved`, and surface `"Saved to project (originating scene no longer exists)"`.
    - For Research citations, save sequentially and record each created citation ID + source index in `saved_target_ids_json` / `result_payload_json` so retrying after a mid-batch network error saves only remaining unsaved citations.

---

## 6. Design Tokens (`ADR-150`) & Boot-Budget Guardrails

- All new styles live exclusively in `tldw_chatbook/css/features/_writing.tcss` and compile into lazy `tldw_chatbook/css/screen_feature_writing.tcss` via `python tldw_chatbook/css/build_css.py`.
- Uses only existing verified `$ds-*` tokens:
  - Status & text: `$ds-status-ready`, `$ds-status-running`, `$ds-status-info`, `$ds-status-warning-readable`, `$ds-status-error-readable`, `$ds-text-primary`, `$ds-text-muted`, `$ds-text-strong`.
  - Surfaces & layout: `$ds-surface-panel`, `$ds-surface-raised`, `$ds-action-focus`, `$ds-column-line`, `$ds-control-edge`, `$ds-writing-list-modal-width`, `$ds-writing-metadata-modal-width`, `$ds-size-5`, `$ds-space-0`, `$ds-space-1`, `$ds-space-2`, `$ds-percent-92`, `$ds-percent-94`.
- **+0 bytes** added to `core/_variables.tcss` and `tldw_cli_modular.tcss` boot CSS.
- **Lazy exports:** `UI/Writing_Modules/__init__.py` exports `writing_helper_models` and `writing_helper_runtime` symbols lazily via `__getattr__`.
- **Diagnostic inventory:** Regenerate `Docs/security/production-diagnostic-inventory.json` via `python scripts/check_persistent_diagnostic_inventory.py --write` if any new `logger.*` statements are added.

---

## 7. File Map

### New Files
1. `backlog/decisions/417-writing-background-helpers-and-quiet-inbox.md` — ADR for `writing_helper_jobs` v1 schema, Backup/Recovery migration, and bounded helper runtime.
2. `tldw_chatbook/UI/Writing_Modules/writing_helper_models.py` — immutable request/result/job dataclasses, strict Character/World-info/Citation allowlist normalizers, JSON fence-strip/repair parser, deterministic `[S1]` citation extractor.
3. `tldw_chatbook/UI/Writing_Modules/writing_helper_runtime.py` — `WritingHelperRuntime` (bounded semaphore=2 runner, per-job isolated gateway calls, Research/Character/World-info/Custom pipelines, Save/Retry/Cancel/Discard orchestration, subscriber updates, shutdown).
4. `tldw_chatbook/Widgets/Writing/writing_helper_modals.py` — `WritingHelperDispatchModal` and `WritingHelperReviewModal` (`SafeModalDismissMixin`).

### Modified Files
1. `tldw_chatbook/Tools/web_tool_impls.py` — factor structured `web_search_items(...)` sharing `web_search()`'s engine resolution, validation, cache, and byte caps.
2. `tldw_chatbook/Writing_Interop/local_writing_service.py` — `user_version` 0→1 migration (`writing_helper_jobs` + index), CRUD, `recover_interrupted_helper_jobs()`, discarded-row pruning, local project purge cleanup.
3. `tldw_chatbook/Writing_Interop/recovery.py` — register `writing.local` schema v1 + `0 → 1` migration.
4. `tldw_chatbook/Writing_Interop/writing_scope_service.py` — expose off-loop `ProducerLifetime`-guarded local-inbox helper methods + source-pinned save dispatch.
5. `tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py` — flip `supports_background_jobs = True` and expose shared provider-selection / readiness helpers for isolated helper gateways.
6. `tldw_chatbook/UI/Writing_Modules/__init__.py` — lazy `__getattr__` exports for new helper modules.
7. `tldw_chatbook/UI/Writing_Modules/writing_screen_helpers.py` — quiet helper badge segment in `format_status_strip`, truthful Inbox footer shortcuts, palette commands, `requires_active_project` capability flag.
8. `tldw_chatbook/Widgets/Writing/writing_leader_popup.py` — add `h` Helpers… submenu (`r/c/l/t/i`), `i` Inbox root entry, and `requires_active_project` gating.
9. `tldw_chatbook/Widgets/Writing/writing_agent_panel.py` — compact `Chat | Inbox (N)` switch, Inbox list + collapsible Saved section, compact 38-col detail view, 2-row actions, 2-step `Esc`.
10. `tldw_chatbook/UI/Screens/writing_screen.py` — wire dispatch modal, runtime subscription across mount/unmount, quiet badge refresh, Review/Save/Copy/Retry/Cancel/Discard handlers.
11. `tldw_chatbook/app.py` & `tldw_chatbook/app_lifecycle.py` — `self._writing_helper_runtime = None` slot on `TldwCli` and graceful shutdown hook in `app_lifecycle.py`.
12. `tldw_chatbook/css/features/_writing.tcss` (+ rebuilt `tldw_chatbook/css/screen_feature_writing.tcss`).

---

## 8. Verification & Testing Plan

### Targeted Automated Tests (Real SQLite, Mocked External Providers/Web)
- `Tests/Writing_Interop/test_writing_helper_jobs_store.py`
  - Fresh DB creates `user_version = 1` with `writing_helper_jobs`.
  - Existing `v0` DB upgrades cleanly to `v1`; `Writing_Interop/recovery.py` validates both `v0` and `v1` and upgrades `v0 → v1`.
  - `(source, project_id)` isolation, CRUD, startup `queued`/`running` → `interrupted` recovery, `context_snapshot_json` clearing on `saved`/`discarded`, 30-day discarded pruning, local project purge cleanup.
- `Tests/UI/test_writing_helper_models.py`
  - Strict Character & World-info normalizers (int→str `age` coercion, unknown-key stripping, `ManuscriptCharacterCreate` / `ManuscriptWorldInfoCreate` Pydantic compatibility).
  - Malformed JSON fence stripping, fallback to `structured_valid=False` without fabricating blank fields.
  - Deterministic `[S1]` citation extraction (hallucinated `[S99]` ignored; real URLs/titles/excerpts preserved verbatim) and `ungrounded=True` zero-source behavior.
- `Tests/UI/test_writing_helper_runtime.py`
  - Bounded concurrency (`max=2`, 3rd job stays `queued` until slot frees).
  - Per-job Cancel (`cancelled`) vs shutdown (`interrupted`) vs Chat cancel isolation.
  - Partial source failure resilience (Web fails → Project + Library RAG still succeed).
  - Partial Character link failure and partial Citation batch save idempotency + double-click lock.
  - Off-loop DB assertion (all `LocalWritingService` calls run on `writing-backend` thread).
- `Tests/Tools/test_web_search_items.py`
  - Structured `web_search_items()` returns normalized items and preserves `web_search()` formatting & session caching identically.
- `Tests/UI/test_writing_helpers_ui.py` (Textual Pilot)
  - Dispatch from Quiet mode stays in Quiet mode and restores editor focus; zero toasts on completion; quiet status strip transitions `1 running` → `1 ready`.
  - `ctrl+g i` opens Workbench directly to Inbox; `Save & Link` targets `origin_scene_id` even after switching to Scene B; duplicate-name warning appears cleanly.
  - `Expand` opens `WritingHelperReviewModal` and restores focus on close; 2-step `Esc` steps Detail → List → Editor.
  - Truthful `ADR-299` footer hints for `agent`, `agent_inbox_list`, and `agent_inbox_detail`.
  - Switching away from `WritingScreen` lets running jobs complete quietly and show up on return.

### Targeted Repo Guardrails
- `Tests/UI/test_design_token_governance.py`
- `Tests/Performance/test_boot_css_byte_budget.py`
- `Tests/Performance/test_ui_ready_module_census.py`
- `Tests/Architecture/test_app_string_lookup_census.py`
- `Tests/Architecture/test_on_mount_super_guard.py`
- `Tests/Backup_Recovery/` writing-owner tests
- `python scripts/check_adr_numbers.py`
- `python scripts/check_persistent_diagnostic_inventory.py --diff`
