# Writing Harness Screen — Distractionless Two-Mode Authoring Design

**Date:** 2026-12-04  
**Status:** Draft (Pending Spec Review)  
**Scope:** Spec 1 of the Writing Harness series — two-mode writing surface (`Quiet` ↔ `Workbench`), leader-key command system, `WritingScopeService` controller repair (`TASK-21295`), and minimal streaming agent sidepanel.  
**Related ADRs:** [ADR-043](../../../backlog/decisions/043-console-rail-compact-collapse-yields-to-explicit-toggle.md), [ADR-071](../../../backlog/decisions/071-focus-mode-chrome-free-console.md), [ADR-150](../../../backlog/decisions/150-design-token-system-and-design-language.md) / `backlog/docs/design-language.md`, [ADR-152](../../../backlog/decisions/152-roleplay-mode-keys-single-letters-nav-layer-reserved.md), [ADR-299](../../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md)  
**New ADR Required:** Yes — `backlog/decisions/360-writing-destination-and-two-mode-harness.md` (exact next free number assigned before implementation; required because promoting `writing` to a top-level shell destination mutates `SHELL_DESTINATION_ORDER` / `SHELL_DESTINATION_SHORTCUTS` and amends ADR-071 for screen-local `ctrl+shift+f` behavior on `WritingScreen`).  
**Related Tasks:** `TASK-21295` (broken `WritingController` wiring), `TASK-21125` (off-loop Writing SQLite), `TASK-34908` (retire `Window`-in-`Screen` double generation).

---

## 1. Goal & Product Positioning

Give Chatbook a distractionless, keyboard-first writing harness backed by the existing Writing Suite storage (`Project -> Manuscript -> Chapter -> Scene`, autosaved working drafts, manual immutable versions, soft-delete trash, explicit `Local` / `Server` source separation).

The experience has two instant CSS-switched modes on one mounted screen:

- **Quiet mode (nvim / Hermes aesthetic):** Zero borders, hidden shell chrome, hidden rails, hidden toolbars, centered comfortable prose measure, Markdown highlighting, and a single 1-row bottom status line.
- **Workbench mode (Zed-like writing IDE):** Reveals a slim left Outline rail and a slim right minimal Agent sidepanel around the exact same prose editor widget, preserving cursor position, selection, undo stack, and scroll offset across toggles.

Most controls stay hidden by default and are summoned on demand via a compact bottom-docked **which-key Leader Popup** or direct chords.

### Roadmap Boundary (Decomposition)

| Spec | Scope | Status |
|---|---|---|
| **Spec 1 (this document)** | Top-level `writing` destination (`f10`), Quiet ↔ Workbench modes, prose editor, leader-key menu, `WritingController` repair (`TASK-21295`), minimal read-only streaming Agent panel + Console handoff | Current |
| **Spec 2 (follow-up)** | Background agent delegation from the editor (research topics, draft character profiles / world info quietly while writing) plugging into `WritingAssistantBackend` | Planned |
| **Spec 3 (follow-up)** | Story bible UI (characters, relationships, world info, plot lines, citations — leveraging existing `WritingScopeService` methods) | Planned |
| **Spec 4 (optional)** | Optional vim-style modal editing layer (`normal`/`insert`/`visual`) on `WritingProseEditor` | Planned |

---

## 2. Shell Navigation & Mode Architecture

### 2.1 Top-level Destination Promotion (New ADR)

1. Remove `"writing"` from `library`'s `legacy_routes` in `tldw_chatbook/UI/Navigation/shell_destinations.py`.
2. Add a dedicated `ShellDestination` entry for `"writing"` (`label="Writing"`, `primary_route="writing"`) to `SHELL_DESTINATION_ORDER` and assign **`f10`** in `SHELL_DESTINATION_SHORTCUTS` in lockstep, continuing the left-to-right F-row walk (`f7` Meetings, `f8` Plugins, `f9` Kanban, `f10` Writing) per `ADR-299` / `ADR-152`.
3. Retain `TAB_WRITING = "writing"` and `ScreenRoute("writing", ...)` in `screen_registry.py` so existing links and palette aliases continue working.
4. Retire `WritingWindow` hosting inside `WritingScreen` (`TASK-34908`): `WritingScreen(BaseAppScreen)` composes the writing surface directly without an intermediate `WritingWindow` container.

### 2.2 Single Mounted Screen, Two CSS Modes

Following `ADR-071`, mode switching never recomposes or swaps screens:

- `WritingScreen` toggles CSS classes `-writing-quiet` and `-writing-workbench` on itself.
- **Quiet mode (`-writing-quiet`):**
  - `MainNavigationBar`, `DestinationHeader`, `#writing-outline-rail`, and `#writing-agent-panel` are suppressed with `display: none`.
  - `#writing-editor-column` centers `WritingProseEditor` horizontally using the active prose measure class (`-measure-focused` = `max-width: 82`, `-measure-wide` = `max-width: 108`, `-measure-full` = `1fr`).
  - A subtle 1-row `#writing-scene-title` sits above the text; `AppFooterStatus` (1 row) stays visible at the bottom.
- **Workbench mode (`-writing-workbench`):**
  - Shows `MainNavigationBar`, `#writing-outline-rail` (collapsible), `#writing-editor-column`, and `#writing-agent-panel` (collapsible). `DestinationHeader` stays suppressed to avoid redundant vertical chrome; scene breadcrumb and source badge live in the compact status strip.
  - Each side rail can be toggled independently (`-outline-hidden`, `-agent-hidden`).
  - On narrow terminals, side rails auto-collapse unless explicitly toggled open by the user (`ADR-043` precedent).

### 2.3 Landing & Cross-Screen Chrome Behavior

- **Landing rule:** When `WritingScreen` mounts or restores state with a valid last-opened scene ID (and that scene loads cleanly), it enters **Quiet** mode with focus inside `WritingProseEditor`. When no project or scene exists yet (or the saved scene no longer exists), it enters **Workbench** mode with a concise empty state prompting to create or open a project.
- **Session persistence:** `WritingSessionState` remembers active mode (`quiet`/`workbench`), active source (`local`/`server`), project ID, scene ID, prose measure, and per-rail visibility across route switches within the session (`save_state` / `restore_state`).
- **Focus-mode interaction (amending ADR-071):**
  - Navigating away from `Writing` to any other destination restores normal shell chrome (`MainNavigationBar`), because `-writing-quiet` is scoped strictly to `WritingScreen`.
  - Pressing `ctrl+shift+f` while `WritingScreen` is the active screen toggles Writing's **Quiet ↔ Workbench** mode locally rather than jumping to the Console. On all other screens, `ctrl+shift+f` retains ADR-071's Console focus-mode behavior unchanged.

---

## 3. Editor Experience, Leader-Key Menu, and Hotkeys (`ADR-299`)

### 3.1 Prose Editor (`WritingProseEditor(DetachSafeTextArea)`)

- Borderless subclass of **`DetachSafeTextArea`** (`tldw_chatbook/Widgets/detach_safe_text_area.py`, `TASK-34789` — never stock `TextArea`, which raises `KeyError: text-area--gutter` on detach/destination switches).
- Soft wrapping enabled, line numbers off by default. Markdown highlighting is initialized **best-effort**: try `language="markdown"` and catch `LanguageDoesNotExist` (e.g. when `tree-sitter-markdown` is not bundled), falling back cleanly to `language=None` plain text rather than crashing on mount.
- Retires the old permanent action button bar (`Save`, `Delete`, `Create New Version`, `Restore To Working Draft`) from `WritingDetailPanel`.
- Preserves standard typing and native `TextArea` editing shortcuts (arrows, word navigation, `ctrl+a/e/k/u/w/d/z/y`, cut/copy/paste).
- **Critical `TextArea` override:** Stock Textual `TextArea.BINDINGS` binds `f6` (`select_line`) and `f7` (`select_all`), which would shadow app-global `f6` (Next Pane) and destination `f7` (Meetings). `WritingProseEditor` explicitly clears/unbinds `f6` and `f7` (matching `NoteEditorTextArea` in `library_notes_canvas.py`) so app navigation always works truthfully while typing (`ADR-299`).
- **Hydration guard:** Programmatic loads (`load_text(...)` when opening or reloading a scene) run inside a `_hydrating_buffer` guard so Textual's `TextArea.Changed` event refreshes word count without marking `dirty = True` or scheduling a spurious autosave.

### 3.2 Compact Status Strip (Bottom Row)

The single visible status row shows:
- Mode pill (`Quiet` or `Workbench`) + Source pill (`Local` or `Server` — shown only when `Server` is active or in Workbench to keep Quiet minimal)
- Active breadcrumb (`Chapter · Scene`, or `Project · Scene` for direct manuscript scenes)
- Live word count (updated immediately in memory on text change; includes target progress if project `target_word_count` is set)
- Save state (`Saved`, `Unsaved`, `Saving…`, or concise readable error/warning)
- Context-truthful key hints for the currently focused zone (`ADR-299` Rule 4)

### 3.3 Which-Key Leader Popup (`WritingLeaderPopup`)

Because typing works normally, `Space` inserts a space inside the editor. Two conflict-free entry paths open the bottom-docked 2–3 row Leader Popup (mounted directly above the status strip; never dims or leaves the prose):

1. **`ctrl+g`** directly while typing in the editor, or
2. **`Esc`** (moves focus out of the editor into the announced `Command` state) → **`Space`**. Pressing `Esc` or `Enter` from `Command` state returns focus directly to the editor at the preserved cursor.

Leader menu actions (one key executes or opens a 1-level sub-strip, then dismisses and returns focus to the editor unless an overlay/rail was explicitly focused):

| Key | Action | Direct Shortcut | Capability Gate |
|---|---|---|---|
| `w` | Toggle **Quiet ↔ Workbench** | `ctrl+b`, `ctrl+shift+f` | Always |
| `o` | Toggle **Outline** rail (enters Workbench if Quiet) | — | Always |
| `a` | Toggle / focus **Agent** panel (enters Workbench if Quiet) | `ctrl+j` | Always |
| `p` | **Project & Scene** quick-jump modal | `ctrl+o` | Always |
| `n` | **New…** (`s` scene, `c` chapter, `m` manuscript, `p` project) | — | Direct manuscript scene gated by source capability |
| `v` | **Versions…** (`c` create snapshot, `h` history & restore modal) | — | Gated by source capability |
| `t` | **Trash** & restore modal | — | Restore gated by source capability |
| `m` | Cycle **Prose measure** (Focused 82 / Wide 108 / Full) | — | Always |
| `r` | **Reload** open scene from source (discard prompt if dirty) | — | Active scene |
| `s` | Switch **Source** (`Local` / `Server`) | — | Always |
| `Esc` | Dismiss popup back to editor | — | Always |

Every leader command is also exposed through the global `ctrl+p` command palette. Any action unsupported by the active source is omitted or explicitly shown unavailable in the popup and never advertised as working (`ADR-299`), using an extended capability check across `WritingScopeService.get_capability(...)` and `list_unsupported_capabilities(...)` (covering `trash`, `restore_trash`, `versions`, `direct_manuscript_scene`, and `reparent_scene` up front rather than waiting for `_require_method` to raise).

### 3.4 Focus Zones, `Esc` Ladder & `ADR-299` Compliance

- **App globals untouched:** `ctrl+q` (`priority=True`), `ctrl+p`, `f1`, `f6`, and all `SHELL_DESTINATION_SHORTCUTS` stay owned by `TldwCli`.
- **Forbidden terminal keys untouched:** No screen/widget bindings on `ctrl+c/v/x/d/z/a/r/w` (outside `TextArea`'s native editing) and no collision with `TextArea`'s `ctrl+e/k/u/y`.
- **3-rung `Esc` ladder (mirrors `ADR-299` 2026-10-27 refinement):**
  1. If `WritingLeaderPopup` is open → `Esc` closes the popup and returns focus to `WritingProseEditor`.
  2. If focus is in `WritingOutlineRail` or `WritingAgentPanel` → `Esc` returns focus to `WritingProseEditor`.
  3. If focus is in `WritingProseEditor`: if a text selection is active, `Esc` clears the selection and stays in the editor; otherwise `Esc` steps to the announced `Command` state (`Space` opens `WritingLeaderPopup`; `Esc`/`Enter`/`i` returns directly to the editor at the preserved cursor).
- **Editor Save (`ctrl+s`):** Follows the `ADR-299` 2026-10-03 ruling — flushes pending autosave immediately while `WritingProseEditor` holds focus and reports result in the status strip; unbound outside the editor.
- **Outline rail (`WritingOutlineRail` — announced list mode):**
  - Footer announces outline keys when focused: `j`/`k` move, `Enter` open scene (or toggle expand/collapse on a project/manuscript/chapter **without replacing the open scene in the editor**), `e` edit selected container title/synopsis in a compact modal, `n` new child, `r` rename, `d` soft-delete (guarded by confirmation dialog), `shift+up`/`shift+down` reorder siblings, `Esc` return to editor.
- **Agent panel (`WritingAgentPanel`):**
  - Typing in the composer sends on `Enter` (or `ctrl+enter` for multi-line if configured; single-line `Input` sends on `Enter`), `Esc` returns focus to the prose editor.
  - Reply actions (`Copy reply`, `Clear`, `Open in Console`) are keyboard-accessible without mouse dependence.

---

## 4. Architecture, Module Boundaries & Data Flow

### 4.1 Component Decomposition

Keep modules small, single-purpose, and independently testable:

| Module | Responsibility | Depends On |
|---|---|---|
| `tldw_chatbook/UI/Screens/writing_screen.py` | Thin `BaseAppScreen` host: composes layout, manages CSS mode classes, routes focus/keybindings, hooks `confirm_quit`/`prepare_for_quit`, registers truthful footer hints | `UI/Writing_Modules/*`, `Widgets/Writing/*` |
| `tldw_chatbook/UI/Writing_Modules/writing_controller.py` | Async CRUD/autosave/version/trash/reorder adapter over `WritingScopeService`'s real keyword-only contract (`TASK-21295` fix); single-flight coalescing save queue | `Writing_Interop.writing_scope_service` |
| `tldw_chatbook/UI/Writing_Modules/writing_session_state.py` | Pure dataclass/state holder for mode, source, active project/scene, `expected_version`, dirty flag, prose measure, rail toggles, `save_state`/`restore_state` | stdlib only |
| `tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py` | `WritingAssistantBackend` protocol, `GatewayWritingAssistantBackend` implementation (`ConsoleProviderGateway.stream_chat`), bounded scene/selection context builder, per-scene ephemeral thread store, Console handoff payload builder | `Chat.console_provider_gateway`, `Chat.console_chat_controller` |
| `tldw_chatbook/Widgets/Writing/writing_prose_editor.py` | `WritingProseEditor(DetachSafeTextArea)` subclass (best-effort Markdown highlighting, clears `f6`/`f7`, `_hydrating_buffer` guard, emits dirty/selection/word-count events) | `Widgets.detach_safe_text_area` |
| `tldw_chatbook/Widgets/Writing/writing_outline_rail.py` | Slim Zed-style outline tree with keyboard list-mode actions (`j/k/Enter/e/n/r/d/shift+up/down/Esc`) | Textual `Tree` |
| `tldw_chatbook/Widgets/Writing/writing_agent_panel.py` | Slim streaming chat panel (provider header, scrollable transcript, `Copy reply`, `Clear`, `Open in Console`, composer) | `WritingAssistantBackend` protocol |
| `tldw_chatbook/Widgets/Writing/writing_leader_popup.py` | Bottom-docked which-key popup strip with 1-level sub-menus and capability filtering | Textual `Widget` |
| `tldw_chatbook/Widgets/Writing/writing_modals.py` | Compact `SafeModalDismissMixin` modals: Project/Scene quick-jump, Container/Metadata editor (`e`), Version history & restore (`v h`), Trash & restore (`t`), Create/Rename input | `SafeModalDismissMixin`, `confirmation_dialog` |
| `tldw_chatbook/css/features/_writing.tcss` | Source token-only stylesheet compiled via `ScreenOwnedSplit` in `css/build_css.py` into lazy `tldw_chatbook/css/screen_feature_writing.tcss` | `css/core/_variables.tcss` |

Legacy widgets superseded by this redesign (`UI/Writing_Window.py`, `Widgets/Writing/writing_detail_panel.py`, `writing_source_panel.py`, `writing_outline_tree.py`) have zero external callers outside Writing + `Tests/UI/test_writing_screen.py` and are retired once tests migrate, keeping zero dead parallel surfaces.

### 4.2 Repairing `WritingController` (`TASK-21295`)

`WritingController` is re-aligned directly onto `WritingScopeService`'s real keyword-only async API (preserving `TASK-21125`'s off-loop SQLite execution):

| Controller Operation | Real `WritingScopeService` Call |
|---|---|
| `load_projects(source)` | `list_projects(mode=source)` |
| `load_project_structure(source, project_id)` | `get_structure(mode=source, project_id=project_id)` |
| `load_entity(source, kind, entity_id)` | `get_project` / `get_manuscript` / `get_chapter` / `get_scene` (`mode=source, <kind>_id=entity_id`) |
| `save_scene(source, scene_id, content_markdown, expected_version)` | `update_scene(mode=source, scene_id=scene_id, expected_version=expected_version, content_markdown=content_markdown)` |
| `update_metadata(source, kind, entity_id, fields, expected_version)` | `update_project` / `update_manuscript` / `update_chapter` / `update_scene` (`mode=source, <kind>_id=entity_id, expected_version=expected_version, **fields`) |
| `reorder_items(source, project_id, entity_type, items)` | `reorder_entities(mode=source, project_id=project_id, entity_type=entity_type, items=items)` |
| `create_version(source, kind, entity_id, label)` | `create_version(mode=source, entity_type=kind, entity_id=entity_id, label=label)` |
| `list_versions(source, kind, entity_id)` | `list_versions(mode=source, entity_type=kind, entity_id=entity_id)` |
| `restore_version(source, kind, entity_id, version_number, expected_version)` | `restore_version(mode=source, entity_type=kind, entity_id=entity_id, version_number=version_number, expected_version=expected_version)` |
| `list_trash(source, entity_type)` | `list_trash(mode=source, entity_type=entity_type)` |
| `restore_deleted(source, kind, entity_id, expected_version)` | `restore_trash(mode=source, entity_type=kind, entity_id=entity_id, expected_version=expected_version)` |

Quick-jump search filters the in-memory project list and loaded structure tree directly (zero extra SQLite round-trips).

**Field allowlist & capability extension:**
- Because `LocalWritingService._update_row` interpolates `fields.keys()` into SQL `SET {key} = ?`, `WritingController` enforces an explicit per-entity allowed-fields allowlist (`project`: `title`, `subtitle`, `author`, `genre`, `status`, `synopsis`, `target_word_count`; `manuscript`: `title`, `synopsis`, `status`, `sort_order`; `chapter`: `title`, `synopsis`, `status`, `sort_order`, `manuscript_id`; `scene`: `title`, `synopsis`, `status`, `sort_order`, `content_markdown`, `chapter_id`, `manuscript_id`) and rejects unknown keys before calling `WritingScopeService`.
- Extend `WritingScopeService.get_capability(...)` (or pair it with `list_unsupported_capabilities(...)`) so Server-mode capability checks cover `trash` (`list`/`restore`), `versions` (`create`/`list`/`restore`), `reparent_scene`, and `direct_manuscript_scene` before invocation.

### 4.3 Single-Flight Coalescing Autosave & Stale-Load Guard

Because `LocalWritingService._update_row` increments optimistic-lock `version` on every `update_scene` (while manual snapshots live in `writing_versions`), overlapping saves would self-conflict.

- **Single-flight save loop:** `WritingController` tracks one active save task per open scene.
  1. Typing marks `dirty = True`, updates word count immediately, and resets a 1.5s debounce timer.
  2. When the timer fires (or `ctrl+s` / scene switch / version snapshot / quit triggers `flush()`), if no save is in flight it snapshots the current editor text and calls `update_scene(..., expected_version=state.expected_version)`.
  3. If more edits arrive while that save is in flight, `resave_needed = True` is set without launching a concurrent write.
  4. On completion, `state.expected_version` updates to the returned `version`. If `resave_needed` is set, one coalesced follow-up save runs immediately with the fresh `version`. Otherwise `dirty = False` and status updates to `Saved`.
- **Stale-load token:** Every `open_scene()` call increments a monotonic `_load_seq` counter; any response returning with an older token is discarded so fast tree navigation never paints stale text.
- **Scene-switch flush:** Opening another scene awaits `flush()` first. If the flush fails, the scene switch aborts cleanly and keeps the user's dirty prose untouched.

### 4.4 Minimal Agent Sidepanel & `WritingAssistantBackend` Seam

- **Protocol (`WritingAssistantBackend`):**
  - `resolve_provider_label() -> tuple[str, str | None]` (display label and optional block reason)
  - `stream_reply(request: WritingAssistantRequest) -> AsyncIterator[str]`
  - `cancel() -> None`
  - `capabilities() -> WritingAssistantCapabilities` (`supports_tools=False`, `supports_background_jobs=False` in v1)
- **V1 implementation (`GatewayWritingAssistantBackend`):**
  - Resolves provider/model from Console settings via `build_console_provider_selection_from_settings`, mirroring `PersonasPreviewController`.
  - Streams via `ConsoleProviderGateway.stream_chat`, with one automatic non-streaming retry if the stream fails before completion.
- **Context assembly (read-only in v1):**
  - System message: concise editorial-assistant framing + project title/genre/synopsis + chapter title/synopsis + scene title.
  - Current scene Markdown (capped at 16,000 characters, preserving a window centered around the active selection or cursor when longer so context stays lean).
  - If the editor has a non-empty text selection when the user submits a prompt, that selection is wrapped explicitly in `<selected_passage>...</selected_passage>` so prompts like "tighten this paragraph" work without copy-pasting.
- **Per-scene ephemeral thread:** Messages live in memory keyed by `(source, scene_id)` for the session so toggling Quiet ↔ Workbench or briefly checking another scene doesn't lose the conversation. `Clear` resets the current scene's thread.
- **Reply actions:** Each completed assistant reply exposes a `Copy reply` action (copies text via the app's clipboard helper; never mutates the scene automatically).
- **Open in Console handoff:** Invokes `app.open_chat_with_handoff(ChatHandoffPayload(...), action_label="Open in Console")` with `source="writing"`, `item_type="writing-scene"`, `title=scene_title`, `source_id=scene_id`, `source_owner=active_source`, `runtime_backend=active_source`, `display_summary="Scene and writing assistant thread staged."`, `suggested_prompt="Continue helping with this scene."`, and `body` combining the active scene Markdown + formatted sidepanel thread, so the user can escalate to full Console tools, web search, file writes, or approvals in one action.

---

## 5. Error Handling, Edge Cases & Design Tokens

### 5.1 Failure Modes

- **Save error / `version conflict`:** Keep the editor buffer untouched and dirty; show readable error/warning status (`$ds-status-error-readable` / `$ds-status-warning-readable`) explaining the failure; allow retry via `ctrl+s` or explicit reload via leader menu.
- **Server Markdown fidelity:** If a loaded server scene reports lossy `content_markdown_fidelity`, surface a non-blocking warning in the status strip so the user knows before saving back.
- **Quit safety (`ADR-299`):** `WritingScreen.confirm_quit` / `prepare_for_quit` attempts a bounded flush if dirty; if still dirty or the flush fails, it prompts through `await_quit_prompt` (`Widgets/confirmation_dialog.py`) — never bare `push_screen_wait`.
- **Agent unavailable / unconfigured provider:** Display a single inline notice in `WritingAgentPanel` ("No ready provider configured — open Settings (`f4`)") rather than raising or showing tracebacks.
- **Unopenable / corrupt writing DB:** Degrade cleanly to an inline status message and empty state without crashing `compose`/`on_mount`.
- **Modal safety (`ADR-299`):** Every modal in `writing_modals.py` uses `SafeModalDismissMixin`, supports `Esc` + backdrop cancel returning an explicit negative result, and restores focus to the opener (or prose editor).

### 5.2 Design Tokens & Lazy Stylesheet (`ADR-150`)

- Source rules live in `tldw_chatbook/css/features/_writing.tcss` and are registered via a `ScreenOwnedSplit` entry in `tldw_chatbook/css/build_css.py` that emits the lazy per-screen `tldw_chatbook/css/screen_feature_writing.tcss` (zero growth to the boot-parsed `tldw_cli_modular.tcss` budget, `TASK-24459`).
- Rebuild via `python tldw_chatbook/css/build_css.py` (never hand-edit generated `tldw_cli_modular.tcss` or `screen_feature_writing.tcss`).
- Uses `$ds-*` tokens exclusively (`$ds-surface-panel`, `$ds-surface-sunken`, `$ds-text-primary`, `$ds-text-muted`, `$ds-focus-bg`, `$ds-control-edge`, `$ds-status-unsaved`, `$ds-status-error-readable`, `$ds-status-warning-readable`, `$ds-space-*`, `$ds-control-height-compact`). Zero raw hex literals.

---

## 6. Testing & Verification Plan

1. **Real-backend UI integration (`Tests/UI/test_writing_screen.py`):**
   - Retire `FakeWritingScopeService` (`TASK-21295`); run mounted `WritingScreen` tests against a real temporary `LocalWritingService` + `WritingScopeService`.
   - Assert zero SQLite calls execute on the Textual event loop (`TASK-21125`).
   - Verify create/select/edit/autosave/coalesced-concurrent-save/version-snapshot/version-restore/soft-delete/trash-restore/reorder end-to-end.
2. **Mode & state preservation tests:**
   - Toggle Quiet ↔ Workbench (`ctrl+b`, `ctrl+shift+f`, leader `w`) and assert the prose `TextArea` instance, cursor location, selection, undo stack, and scroll position are unchanged.
   - Verify landing behavior (Quiet with existing last scene; Workbench empty-state when none) and narrow-terminal rail collapse (`ADR-043`).
3. **Keybinding, Leader Popup & `ADR-299` tests:**
   - Verify `ctrl+g` and `Esc → Space` open the Leader Popup and single keys execute + return focus to editor.
   - Verify `WritingProseEditor` does not swallow `f6` / `f7`.
   - Verify `ctrl+s` flushes autosave only when editor has focus.
   - Verify Server mode capability gating hides/blocks unsupported leader actions.
   - Verify 1:1 footer-hint truthfulness across Editor, Command, Outline, and Agent focus zones.
   - Verify `confirm_quit` flushes or uses `await_quit_prompt` (`Tests/Architecture/test_quit_flow_prompt_choke_point.py`).
4. **Agent sidepanel tests:**
   - Context prompt includes project/chapter synopsis, scene Markdown, and `<selected_passage>` when text is selected.
   - Streaming happy path, non-streaming fallback on stream error, cancellation on scene switch/clear, `Copy reply`, and `open_chat_with_handoff` payload check.
5. **Shell, token & live verification:**
   - Update and pass `test_master_shell_navigation.py`, `test_screen_navigation.py`, `test_user_guide_contract.py`, `test_design_token_governance.py`, and `test_css_bundle_sync_guard.py`.
   - Live visual verification per `backlog/docs/lessons-live-verification.md` across default + 2 additional themes, checking Quiet centered measure, Workbench 3-pane layout, Leader Popup readability, and `MainNavigationBar` fit with the 16th (`f10 Writing`) destination.
