# ADR-418: Multi-source Kanban board architecture, in-tree Backlog.md adapter, and Home column widget

Date: 2026-12-08
Renumbered: From ADR-383 to ADR-386 on 2026-12-16 (PR #4012 landed ADR-383, PR #4120 landed ADR-385), then from ADR-386 to ADR-414 on 2026-12-20 during latest-dev integration (PR #4193 landed 386-calendar-local-server-interop-and-screen.md; next free ADR number is 414), then from ADR-414 to ADR-415 on 2026-12-21 after PR #4209 landed 414-static-typecheck-gate.md, then from ADR-415 to ADR-418 on 2026-12-21 after PR #4315 landed 415-calendar-local-caldav-import.md (leaving 416-417 free for earlier queued PRs).
Status: Accepted (amends ADR-237)
Amends: [ADR-237](237-kanban-board-port-and-data-ownership.md)

## Context

ADR-237 introduced the v1 `KanbanBoardScreen` (`F9`), ported from `backlog-md-py`'s TUI and wired exclusively to `LocalKanbanService` (`tldw_chatbook_kanban.db`). It intentionally shipped a minimal v1 surface (single board, title-only card creation, left/right column move, text filter, read-only inspector) and kept the adapter seam thin so future sources could plug in without rewriting the UI.

Users now want three closely connected capabilities:

1. **Daily-driver Kanban board UI** — multi-board switching and CRUD, local column management, rich card creation/editing (description, priority, due date, labels), move-to-any-column, in-column reordering, archive/delete, checklist/AC toggling, and priority/label filtering.
2. **Direct `backlog-md-py` / Backlog.md project support** — reviewing and mutating `backlog/config.yml` + `backlog/tasks/*.md` boards directly inside Chatbook from both explicitly configured project folders and auto-discovered Workspace folder bindings, without introducing a required external package dependency or sync drift.
3. **Home screen Kanban column widget** — surfacing a user-selected board's column (e.g., `To Do` or `Upcoming`) directly on `HomeScreen` with deep-link navigation to that board/card in `F9` Kanban, without breaking boot import budgets (ADR-097 / TASK-21107), lazy DB creation (TASK-21105), or Home idle reflow budgets (TASK-34991).

## Decision

### 1. Unified `KanbanBoardSource` Protocol and `KanbanBoardCatalog`

Introduce a store-agnostic board-source seam in `tldw_chatbook/Kanban_Interop/`:

- **`BoardRef`**: identifies any board via `board_key` (`local:<id>` or `backlog_md:<canonical_path>`), `source_kind` (`"local"` | `"backlog_md"`), display `name`, `read_only` flag, and `origin` (`"local_db"` | `"config"` | `"workspace"`).
- **`KanbanBoardSource`**: async protocol supporting snapshot loading, card detail loading, card create/update/move/reorder/archive/delete, checklist/AC item toggle & add, and (where supported) board & column CRUD.
- **`KanbanBoardCatalog`** (lazily constructed on `TldwCli.kanban_board_catalog`, staying out of the boot import census): merges local SQLite boards, explicit `[kanban] backlog_projects` paths from `config.toml`, and auto-discovered `local-filesystem` Workspace folder bindings containing `backlog/config.yml` (deduplicated by resolved path).
- **Card identity widens to `str`**: `CardView.id` becomes `str` (`"42"` for local SQLite cards with `display_id="#42"`, `"TASK-38697"` for Backlog.md tasks with `display_id="TASK-38697"`).

### 2. In-Tree `BacklogMdBoardAdapter` (Zero External Dependency)

Keep ADR-237's "no required `backlog-md-py` dependency" rule (ADR-225 hygiene). Implement `BacklogMdBoardAdapter` in-tree using Chatbook's existing base dependencies (`PyYAML`, `portalocker`, `path_validation`):

- **Read/Write directly against Markdown files**: no shadow SQLite sync copy.
- **Scale-safe scanning**: an in-memory `(mtime_ns, size)` cache per adapter runs off the UI thread (`asyncio.to_thread`), parses YAML frontmatter only for board listing, and lazy-loads full Markdown body/AC/DoD on card inspection/editing. Real repos with 6,000+ tasks stay responsive.
- **Surgical, git-friendly writes**:
  - Cross-process `portalocker` locks live under Chatbook's user data dir (`<user_data_dir>/kanban_locks/project-<sha256>.lock`), **never** inside the user's git repository.
  - Writes preserve untouched frontmatter keys/order, preserve existing file permission bits (`stat().st_mode & 0o777`, `0o644` for new files), use `backlog-md-py` date formatting (`YYYY-MM-DD HH:MM` or `YYYY-MM-DD` per `include_datetime_in_dates`), and commit atomically via temp file + `os.replace`.
  - Single-field mutations (move, reorder, toggle AC/DoD) re-read the latest file inside the lock and patch only the target field/line. Full modal edits perform an optimistic `(mtime_ns, size)` check to refuse silent overwrites after concurrent external edits.
- **Authority & security boundaries**:
  - Every path is validated via `path_validation.py` + Chatbook's sensitive-path denylist; task file reads/writes enforce strict containment under `<project_root>/backlog/`.
  - Workspace-discovered `backlog.md` bindings honor both `read_only` (marking `BoardRef.read_only = True`) and per-binding exclusions (ADR-174; excluding `backlog/` hides the board).
  - Backlog.md columns come from `backlog/config.yml` `statuses` (case-insensitive matching; unknown statuses append as trailing columns) and are read-only in-app; task archival moves files to `backlog/archive/tasks/`.

### 3. Home Screen Kanban Column Widget

Add `HomeKanbanColumnWidget` (`Widgets/Home/home_kanban_widget.py`) paired with pure state (`Home/home_kanban_state.py`), mounted beside `HomeCanvas` inside a responsive right-hand `#home-main-region` container (horizontal on `≥ 110` cols, stacked cleanly below `HomeCanvas` on `< 110` cols so `HomeRail` + `HomeCanvas` preserve `80×24` geometry):

- Consumes the shared `app.kanban_board_catalog` lazily in its own exclusive async worker group (`home-kanban-widget`) on `on_screen_resume` — never importing `tldw_api.kanban_schemas` at boot and never opening/creating `tldw_chatbook_kanban.db` on a fresh profile where the DB file does not yet exist (preserving TASK-21105).
- Persists user selection (`board_key`, `column_name`, `max_items`) under `[home.kanban_widget]` in `config.toml`.
- Deep-links clicked cards directly to `KanbanBoardScreen` via `NavigateToScreen(TAB_KANBAN, screen_context=...)` and `apply_navigation_context`.

## Alternatives Considered

- **Depend on `backlog-md-py` as an optional package or CLI subprocess**: rejected. Breaks base installs unless separately installed (ADR-225), couples Chatbook to unpinned internal Python APIs, and adds subprocess latency per interaction.
- **Hybrid in-tree reader + optional `backlog-md-py` writer**: rejected. Splits UX into read-only vs read-write depending on environment state and doubles maintenance/testing surface.
- **Import/sync `backlog/` Markdown tasks into `LocalKanbanService` SQLite**: rejected. Introduces two-way conflict resolution and stale-copy drift when `backlog-py` CLI or AI agents edit Markdown files concurrently.
- **Place Home Kanban column as a third direct child of `Horizontal(#home-triage-grid)`**: rejected. Cannot stack only Canvas + Kanban vertically on narrow (`80×24`) terminals without breaking the `HomeRail` + `HomeCanvas` side-by-side layout.

## Consequences

- `ADR-237` remains in force for the ported TUI foundation and ADR-299 keybinding discipline; this ADR widens data ownership from `LocalKanbanService`-only to `KanbanBoardCatalog` (`LocalKanbanBoardAdapter` + `BacklogMdBoardAdapter`).
- Both `KanbanBoardScreen` and `HomeKanbanColumnWidget` share one view-model, catalog, and scan cache.
- In-tree Markdown/YAML compatibility with `backlog-md-py` is verified directly by automated round-trip tests (including cross-parsing written files against `backlog_py.markdown.task_parser` when available).
