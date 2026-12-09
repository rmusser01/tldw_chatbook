# Kanban Board Parity, Backlog.md Integration, and Home Column Widget — Design Spec

Date: 2026-12-08
Status: Proposed (pending user review)
Governance:
- ADR required: yes
- ADR path: `backlog/decisions/362-kanban-multi-source-and-backlog-md-adapter.md` (amends `backlog/decisions/237-kanban-board-port-and-data-ownership.md`)
- Reason: Widens Kanban data ownership beyond `LocalKanbanService` to include direct read/write filesystem access for `backlog-md-py` projects, defines the multi-source adapter contract, and adds a persistent Home screen dashboard panel with boot-budget/lazy-DB invariants.

---

## 1. Overview & Goals

This design delivers three tightly coupled capabilities over one unified board-source architecture:

1. **Flesh out the Kanban destination (`F9`) to daily-driver parity** over `LocalKanbanService` and `BacklogMdBoardAdapter`: multi-board switching & CRUD, local column management, rich card create/edit (description, priority, due date/assignees/milestone, labels), move-to-any-column, in-column reordering, archive/delete, checklist/AC toggling, and text + priority + label filtering.
2. **First-class `backlog-md-py` / Backlog.md support** with zero new external dependencies: read and write `backlog/config.yml` + `backlog/tasks/*.md` (+ `backlog/archive/tasks/`) directly from both explicitly registered project folders and auto-discovered Workspace folder bindings, with clean surgical git diffs and scale support for repositories with 6,000+ task files.
3. **Home screen Kanban column widget**: a dedicated panel on `HomeScreen` showing a user-selected board and column (e.g., `To Do` or `Upcoming`), configurable inline, persisted to `config.toml`, responsive across wide (`≥ 110` cols) and narrow (`80×24`) terminals, and deep-linking straight to the selected board/card in `F9` Kanban.
4. **Full targeted test coverage and live UAT** confirming the real running application renders, persists, and mutates both local SQLite boards and real `backlog.md` Markdown repos cleanly.

---

## 2. Architecture & Component Boundaries

### 2.1 Shared View-Models (`tldw_chatbook/UI/Kanban/board_models.py`)

Pure dataclasses and pure functions (no Textual, no SQLite, no filesystem I/O):

- **`BoardRef`**:
  - `board_key: str` — canonical stable identifier: `"local:<board_id>"` or `"backlog_md:<resolved_project_root>"`.
  - `source_kind: Literal["local", "backlog_md"]`
  - `name: str`
  - `read_only: bool = False`
  - `origin: Literal["local_db", "config", "workspace"] = "local_db"`
  - `project_root: str | None = None` (resolved path for `backlog_md` boards)
- **`BoardCapabilities`**:
  - `can_manage_columns: bool` (`True` for writable local boards; `False` for `backlog_md` and read-only boards)
  - `can_edit_due_date: bool` (`True` for local; `False` for `backlog_md`)
  - `can_edit_assignees: bool` (`True` for `backlog_md`; `False` for local)
  - `can_edit_milestone: bool` (`True` for `backlog_md`; `False` for local)
  - `can_reorder_cards: bool` (`not read_only`)
  - `can_delete_cards: bool` (`True` for writable local; `False` for `backlog_md` which archives via `a`)
  - `can_add_checklist_items: bool` (`not read_only`)
  - `read_only: bool`
- **`ChecklistItemView`**:
  - `checklist_id: str` (local checklist id or `"AC"` / `"DOD"` for `backlog_md`)
  - `checklist_name: str` (e.g., `"Checklist"`, `"Acceptance Criteria"`, `"Definition of Done"`)
  - `item_id: str` (local item id or `"#1"` / line index for `backlog_md`)
  - `text: str`
  - `checked: bool`
- **`CardView`**:
  - `id: str` (normalized string: `"42"` for local cards, `"TASK-38697"` for `backlog_md` tasks; constructor accepts `int | str` for backward compatibility with existing tests)
  - `list_id: int | str` (store list id or canonical column key)
  - `title: str`
  - `status: str`
  - `description: str = ""`
  - `priority: str | None = None`
  - `due_date: str | None = None`
  - `labels: tuple[str, ...] = ()`
  - `assignees: tuple[str, ...] = ()`
  - `milestone: str | None = None`
  - `checklists: tuple[ChecklistItemView, ...] = ()`
  - `checklist_done: int = 0`
  - `checklist_total: int = 0`
  - `position: float = 0.0`
  - `updated_at: str | None = None`
  - `source_path: str | None = None`
  - `details_loaded: bool = True` (`False` on lightweight `backlog_md` listing cards until inspected/edited)
  - `display_id` property: returns `f"#{self.id}"` when `self.id.isdigit()`, else `self.id`.
- **`BoardSnapshot`**:
  - `board_id: int | None` (kept for backward compatibility; `None` for `backlog_md` or empty store)
  - `board_name: str`
  - `statuses: tuple[str, ...]`
  - `columns: Mapping[str, tuple[CardView, ...]]`
  - `list_ids: Mapping[str, int]` (populated for local boards)
  - `board_ref: BoardRef | None = None`
  - `column_ids: Mapping[str, str] = field(default_factory=dict)`
  - `available_labels: tuple[str, ...] = ()`
  - `available_priorities: tuple[str, ...] = ("low", "medium", "high", "urgent")`
  - `capabilities: BoardCapabilities = field(default_factory=BoardCapabilities.local_default)`
  - `parse_warnings: tuple[str, ...] = ()` (non-fatal malformed task file count/summary for `backlog_md`)
- **`FilterState`**:
  - `text: str = ""`
  - `priority: str = ""`
  - `label: str = ""`
- **Pure helpers**:
  - `filter_snapshot(snapshot, filters)` matches text across `id`, `display_id`, `title`, `description`, `labels`, `assignees`, `milestone`; plus exact case-insensitive match on `priority` and `label` when set.
  - `select_after_refresh(previous, current, old_selection)` preserves card ID, else same row/column, else nearest non-empty column.
  - `CardView.id` comparisons stay strictly `str`-normalized.

### 2.2 Board Source Protocol & Catalog (`tldw_chatbook/Kanban_Interop/`)

New focused modules (keeping `LocalKanbanService` intact and avoiding eager `tldw_api.kanban_schemas` imports at boot):

1. **`tldw_chatbook/Kanban_Interop/board_source.py`**:
   - Defines `KanbanBoardSource` protocol + typed input payloads (`CardCreatePayload`, `CardUpdatePayload`, `BoardSummary`, `ColumnPreview`).
   - Defines `StaleCardConflictError` (raised when optimistic `(mtime_ns, size)` check fails on `backlog_md` full edits) and `ReadOnlyBoardError`.

2. **`tldw_chatbook/Kanban_Interop/local_board_adapter.py`** (`LocalKanbanBoardAdapter`):
   - Wraps `LocalKanbanService` (injected lazily).
   - **Batched snapshot loading (no N+1 DB opens)**: loads lists, cards, board labels, card-label assignments, and checklist progress (`checklist_done`, `checklist_total`) in a minimal set of queries (using a single read connection for the board's label/checklist aggregates rather than opening 2 SQLite connections per card). Full checklist items for a card load on demand via `load_card_detail(board_ref, card_id)` (or `list_checklists` + `list_checklist_items`).
   - Preserves duplicate list-name disambiguation (`"Done"`, `"Done (2)"`, etc.).
   - Supports full CRUD:
     - Boards: `create_board`, `rename_board`, `archive_board`, `bootstrap_default_board` (`Personal` with `To Do`, `Doing`, `Done`).
     - Columns: `create_column`, `rename_column`, `reorder_columns`, `archive_column` / `delete_column`.
     - Cards: `create_card` (with description, priority, due_date, labels — creating missing board labels automatically with default valid `KanbanLabelColor` `"blue"`), `update_card` (syncing label adds/removes), `move_card`, `reorder_cards`, `archive_card`, `delete_card`.
     - Checklists: `load_card_detail`, `toggle_checklist_item`, `add_checklist_item` (auto-creating a default `"Checklist"` on the card if none exists yet).
   - **Lazy-DB check helper** (`local_db_exists()`): returns `True` if `is_memory_db` or `Path(db_path).exists()`, letting `HomeScreen` avoid creating `tldw_chatbook_kanban.db` on fresh profiles (TASK-21105).

3. **`tldw_chatbook/Kanban_Interop/backlog_md_adapter.py`** (`BacklogMdBoardAdapter`):
   - Pure-Python in-tree reader/writer using `PyYAML`, `portalocker`, and `tldw_chatbook.Utils.path_validation`.
   - **Project discovery & config (`backlog/config.yml`)**:
     - Parses `project_name`, `statuses` (default `("To Do", "In Progress", "Done")`), `default_status` (default `statuses[0]`), `task_prefix` (default `"task"`), `zero_padded_ids` (optional int), `include_datetime_in_dates` (default `True`), `priorities` (default `("high", "medium", "low")`).
     - Supports both snake_case and camelCase key aliases matching `backlog-md-py`'s `storage/config.py`.
   - **Fast `(mtime_ns, size)` scan cache (6,000+ task scale)**:
     - Runs off the UI thread (`asyncio.to_thread`).
     - Scans `backlog/tasks/*.md`; for unchanged `(path, mtime_ns, size)`, reuses the cached lightweight `CardView` (frontmatter metadata only: `id`, `title`, `status`, `priority`, `labels`, `assignee`, `milestone`, `ordinal`, `updated_date`, `created_date`; coerces scalar or list `assignee`/`labels` to `tuple[str, ...]`, writes lists on mutation).
     - Full body (`<!-- SECTION:DESCRIPTION:BEGIN/END -->` or legacy body) and checklists (`<!-- AC:BEGIN/END -->`, `<!-- DOD:BEGIN/END -->`) are parsed on demand by `load_card_detail(board_ref, card_id)` and cached by `(path, mtime_ns, size)`.
     - Case-insensitive status matching against `config.statuses`; empty status maps to `default_status`; unrecognized statuses append as trailing columns so no task is silently dropped.
     - Column sort order: `(ordinal if finite else inf, updated_date desc, numeric_id desc)`.
     - Malformed task files are skipped and counted in `BoardSnapshot.parse_warnings` without failing the board load.
   - **Surgical, git-clean, atomic writes**:
     - Cross-process lock: `portalocker.Lock` on `<user_data_dir>/kanban_locks/project-<sha256(resolved_root)>.lock` (NEVER writes lock files into the git repo).
     - Strict path containment: verifies `<project_root>/backlog` and every target `.md` file resolve inside `<project_root>/backlog` with no symlink escapes.
     - Permission preservation: copies `target.stat().st_mode & 0o777` onto the temp file before `os.replace` (`0o644` for new files) so git never reports `100644 => 100600` mode diffs.
     - Date formatting: formats `created_date` / `updated_date` as `YYYY-MM-DD HH:MM` (UTC) when `include_datetime_in_dates` is true, else `YYYY-MM-DD`.
     - Frontmatter updates: parses existing YAML frontmatter, updates only modified keys while preserving untouched keys and key order (`sort_keys=False`, `allow_unicode=True`), and keeps the body byte-for-byte intact when only frontmatter changes.
     - Body/checklist updates: splices only the owned `<!-- SECTION:DESCRIPTION:BEGIN/END -->` or `<!-- AC:BEGIN/END -->` / `<!-- DOD:BEGIN/END -->` block; toggling one checklist item rewrites only that single `- [ ]` ↔ `- [x]` line plus `updated_date`.
     - Concurrent-edit protection:
       - Single-field mutations (`move_card`, `reorder_cards`, `toggle_checklist_item`, `add_checklist_item`) re-read the latest file inside the write lock and apply only that single mutation.
       - Full card edits (`update_card`) check `expected_fingerprint = (mtime_ns, size)` inside the lock and raise `StaleCardConflictError` if the file changed on disk since the editor opened.
     - New task creation: computes `next_num = max(top_level_int) + 1` across `backlog/tasks/`, `backlog/drafts/`, and `backlog/archive/tasks/`, formats ID using `task_prefix.upper()` + optional `zero_padded_ids`, and writes `backlog/tasks/<prefix>-<num> - <slug>.md` with standard Backlog.md frontmatter and `## Description` / `## Acceptance Criteria` marker blocks.
     - Archive: moves the task file into `backlog/archive/tasks/` (creating the directory if needed, validating containment).
     - Read-only enforcement: any write attempt on a `BoardRef(read_only=True)` raises `ReadOnlyBoardError`.

4. **`tldw_chatbook/Kanban_Interop/board_catalog.py`** (`KanbanBoardCatalog`):
   - Exposed lazily via `app_service_wiring.py::kanban_board_catalog` (with slot `self._kanban_board_catalog = None` in `app.py` under `self._kanban_services_lock`, zero boot-time import of `tldw_api.kanban_schemas`).
   - Merges boards in stable order:
     1. Local SQLite boards (`origin="local_db"`) — skipped without creating DB when `allow_lazy_local_skip=True` (used by Home) and DB file doesn't exist yet.
     2. Explicitly registered Backlog.md folders from `[kanban] backlog_projects` (`origin="config"`).
     3. Auto-discovered Workspace `local-filesystem` bindings (`WorkspaceRegistryService.list_workspaces()` + `list_folder_bindings(ws_id)`) where `<binding.locator>/backlog/config.yml` exists and `backlog/` is not excluded by per-binding exclusions (ADR-174); marks `read_only=bool(binding.read_only)` (`origin="workspace"`).
     - Deduplicates Backlog.md projects by canonical resolved path (if a path is both explicitly configured and in a Workspace binding, explicit config takes precedence unless the Workspace binding is the sole source).
   - Holds shared `BacklogMdBoardAdapter` instances keyed by canonical project root so `HomeScreen` and `KanbanBoardScreen` reuse the same `(mtime_ns, size)` scan cache!
   - Manages adding/removing explicit Backlog.md project paths (validating sensitive-path denylist + `backlog/config.yml` existence, persisting to `[kanban] backlog_projects`).

---

## 3. Fleshed-Out Kanban Board Screen (`F9`)

### 3.1 Screen Layout & Widgets (`tldw_chatbook/UI/Kanban/`)

Keep existing modules clean and well-factored:
- `board_models.py` — pure view-models, filters, selection math.
- `board_widgets.py` — `BoardHeader`, `BoardFilterBar`, `BoardColumn`, `CardWidget`, `CardInspector`.
- `board_modals.py` (new) — `BoardSwitcherModal`, `ColumnManagerModal`, `CardEditorModal`, `MoveCardModal`, `ChecklistModal` (all subclassing `SafeModalDismissMixin` + `ModalScreen` and reusing canonical component classes + `ConfirmationDialog`).
- `kanban_board_screen.py` — screen controller, keybindings, workers, deep-link `apply_navigation_context`.

Layout structure:
1. **`BoardHeader`**: board name, source/origin badge (`Local`, `Backlog.md`, `Backlog.md · Workspace`, `Read-Only`), card total, active filter summary, and non-fatal parse-warning badge if any.
2. **`BoardFilterBar`** (`ds-toolbar`):
   - `#kanban-filter-text` (`Input`, debounced 120ms)
   - `#kanban-filter-priority` (`Select`: `"All priorities"` + `snapshot.available_priorities`)
   - `#kanban-filter-label` (`Select`: `"All labels"` + `snapshot.available_labels`)
   - Compact action buttons: `Boards (b)`, `Columns (c)` (hidden/disabled when unsupported), `+ Card (n)` (disabled when read-only).
3. **`#kanban-board-columns` (`HorizontalScroll`) → `BoardColumn`s**:
   - Column header shows true total count: `f"{status} ({total_count})"` (or `f"{status} ({filtered}/{total})"` when filtered).
   - **DOM card windowing**: renders up to `column_limit` cards per column (default `50`, expandable in `+50` increments via a `"Show more (+50 of N remaining)"` button at the bottom of the column). Filtering always runs over *all* cards before windowing.
   - Each `CardWidget` (`markup=False`) renders:
     - Line 1: `{display_id}` + optional `[{priority}]`
     - Line 2: `{title}`
     - Line 3 (optional): compact metadata badges — `Due: {due}`, `[✓ {done}/{total}]`, `#label1 #label2` (capped cleanly).
4. **`CardInspector` (`VerticalScroll`, bottom pane)**:
   - Renders full selected card metadata (ID, title, column, priority, due date, assignees, milestone, labels, updated timestamp, source file basename for `backlog_md`), full description, and rendered checklist/AC/DoD items (`[x]` / `[ ]`).
   - For `backlog_md` cards with `details_loaded=False`, triggers a lightweight exclusive detail-load worker when selection settles and updates `CardInspector` in place without remounting columns.

### 3.2 Keyboard Map & ADR-299 Honesty

| Key | Action | Guard / Availability |
|---|---|---|
| `←/→` or `h/l` | Move between columns (skips empty) | Disabled in `Input`/`Select`/`TextArea`/`CardInspector` |
| `↑/↓` or `k/j` | Move between cards in column | Disabled in `Input`/`Select`/`TextArea`/`CardInspector` |
| `Enter` | Focus scrollable `CardInspector` | Disabled in `Input`/`Select`/`TextArea` |
| `Escape` | Return focus to board | Always available |
| `b` | Open `BoardSwitcherModal` | Disabled in `Input`/`Select`/`TextArea` |
| `c` | Open `ColumnManagerModal` | Only when `capabilities.can_manage_columns` |
| `n` | New card (`CardEditorModal` / bootstrap if empty local store) | Only when `not capabilities.read_only` |
| `e` | Edit selected card (`CardEditorModal`) | Only when card selected and `not read_only` |
| `m` | Move selected card (`MoveCardModal`) | Only when card selected and `not read_only` |
| `Shift+H` / `Shift+L` | Move selected card left / right | Only when card selected and `not read_only` |
| `Shift+K` / `Shift+J` | Reorder selected card up / down | Only when card selected and `capabilities.can_reorder_cards` |
| `x` | Open `ChecklistModal` (toggle / add items) | Only when card selected and `not read_only` |
| `a` | Archive selected card (`ConfirmationDialog`) | Only when card selected and `not read_only` |
| `d` | Delete selected card (`ConfirmationDialog`) | Only when card selected and `capabilities.can_delete_cards` |
| `/` | Focus filter input | Disabled in `Input`/`Select`/`TextArea` |
| `r` | Refresh board from source | Disabled in `Input`/`Select`/`TextArea` |

`check_action()` enforces every guard above so Textual's `Footer` only advertises currently legal actions (ADR-299).

### 3.3 Modals (`board_modals.py`)

- **`CardEditorModal`** (used for both `n` Create and `e` Edit):
  - Fields: Title (`Input`, initial focus — pressing `Enter` in Title submits immediately for fast 1-keystroke card creation), Column (`Select`), Priority (`Select` from `available_priorities`), Labels (`Input`, comma-separated), source-aware row (`Due date YYYY-MM-DD` on local; `Assignees` + `Milestone` on `backlog_md`), Description (`TextArea`).
  - `KanbanBoardScreen` uses `CardEditorModal` for both `n` (Create) and `e` (Edit); `NewCardModal` is replaced by `CardEditorModal` (keeping fast 1-keystroke Title + `Enter` creation and updating the modal tests in `test_kanban_board.py` accordingly).
  - On `backlog_md` edits, captures `(mtime_ns, size)` when opened and surfaces a clear toast if `StaleCardConflictError` occurs on save.
- **`BoardSwitcherModal`**:
  - Lists all boards from `KanbanBoardCatalog` with source badges (`Local`, `Backlog.md`, `Backlog.md · Workspace`, `RO`).
  - Actions: **Open**, **New local board**, **Rename local board**, **Archive local board**, **Add Backlog.md folder** (validates path + denylist + `backlog/config.yml`), **Remove Backlog.md folder**.
- **`ColumnManagerModal`** (local boards only):
  - Lists current columns in order with actions: **Add column**, **Rename**, **Move Up**, **Move Down**, **Archive column** (warns via `ConfirmationDialog` if cards exist).
- **`MoveCardModal`**:
  - Lets user pick any target column via keyboard arrows/Enter or click.
- **`ChecklistModal`**:
  - Lists checklist/AC/DoD items as toggleable rows (`Space`/`Enter`/click toggles immediately through the adapter), plus an inline `"Add item"` input (creates local checklist item or appends to `<!-- AC:BEGIN/END -->` on `backlog_md`).

### 3.4 Navigation Deep-Link Contract (`Constants.py`)

Add route context keys:
- `KANBAN_NAV_CONTEXT_BOARD_KEY = "kanban_board_key"`
- `KANBAN_NAV_CONTEXT_COLUMN = "kanban_column"`
- `KANBAN_NAV_CONTEXT_CARD_ID = "kanban_card_id"`

`KanbanBoardScreen.apply_navigation_context(context)` stores the target `board_key`, `column`, and `card_id` (handling both pre-mount calls before `on_mount` and already-mounted calls by triggering `refresh_board()` when mounted), switches the active board, expands column windowing if needed so the target card is visible, selects it, and reveals it in the viewport.

### 3.5 CSS & Design Tokens (ADR-150 / ADR-161)

- Keep Kanban screen & modal CSS tokenized in `BUNDLED_CSS` / `BUNDLED_SCREEN_CSS` (rebuilt via `python tldw_chatbook/css/build_css.py`).
- Zero raw hex values or numeric literals outside `core/_variables.tcss`.
- Define rest, hover, focus (`$ds-focus-bg` / `$ds-focus-fg` / `$ds-focus-accent`), and disabled states (`$ds-disabled-bg` + `$ds-text-disabled-readable`) for every interactive control.

---

## 4. Home Screen Kanban Column Widget

### 4.1 Pure State & Persistence (`tldw_chatbook/Home/home_kanban_state.py`)

- **`HomeKanbanPreferences`**:
  - `board_key: str = ""`
  - `column_name: str = ""`
  - `max_items: int = 8` (clamped `1..25`)
- Pure coercion/serialization (`coerce_home_kanban_preferences`, `serialize_home_kanban_preferences`) mirroring `Home/home_rail_state.py`.
- Persisted under `[home.kanban_widget]` (`selection` dict) in `config.toml` via off-thread `save_setting_to_cli_config("home.kanban_widget", "selection", serialized)`, with `app_config` → `get_cli_setting("home.kanban_widget")` fallback matching Home's restart-persistence contract (C4).
- **`HomeKanbanCardSummary`**: `card_id: str`, `display_id: str`, `title: str`, `priority: str | None`, `due_date: str | None`, `checklist_done: int`, `checklist_total: int`.
- **`HomeKanbanColumnState`**:
  - `status: Literal["loading", "ready", "empty", "unconfigured", "unavailable"]`
  - `board_key: str`, `board_name: str`, `source_kind: str`, `read_only: bool`
  - `column_name: str`
  - `total_count: int`
  - `cards: tuple[HomeKanbanCardSummary, ...]`
  - `message: str` (honest status/recovery copy)
- **Auto-default resolution** (when `board_key` is empty): selects the first available board from `KanbanBoardCatalog` (without creating `tldw_chatbook_kanban.db` if absent) and prefers a column matching `"to do"` or `"upcoming"` (case-insensitive), falling back to `statuses[0]`.

### 4.2 Widget & Responsive Placement (`tldw_chatbook/Widgets/Home/home_kanban_widget.py` + `UI/Screens/home_screen.py` + `css/features/_home.tcss`)

- **`HomeKanbanColumnWidget(RecomposeCaptureGuard, Vertical)`**:
  - Renders:
    - Compact header row: `{board_name} · {column_name} ({total_count})` + compact `Select` (`⚙`) button + `Open` (`↗`) button.
    - Scrollable list of card rows (`Button` with markup-escaped `rich.text.Text` label: `{display_id} {priority_badge} {truncated_title}` + subtle secondary metadata if present).
    - Footer hint if `total_count > len(cards)`: `"+{remaining} more in Kanban"`.
    - Honest empty/unconfigured/unavailable state copy with direct `Choose column` / `Open Kanban` buttons.
  - **Typed messages (clean button isolation)**: stops `Button.Pressed` internally and posts:
    - `HomeKanbanCardSelected(board_key, column_name, card_id)`
    - `HomeKanbanConfigureRequested()`
    - `HomeKanbanOpenBoardRequested(board_key, column_name)`
  - **Equality-gated `sync_state(state)`**: returns immediately without DOM churn when `state == self._state`.
- **`HomeKanbanPickerModal(SafeModalDismissMixin, ModalScreen[HomeKanbanPreferences | None])`**:
  - Board `Select` (all Local + Backlog.md boards from `KanbanBoardCatalog`), cascading Column `Select` (reloaded off-thread when board changes), Max items `Select` (`5`, `8`, `12`, `20`), Save / Cancel buttons.
- **Responsive layout in `HomeScreen.compose_content()`**:
  - Wrap `HomeCanvas` and `HomeKanbanColumnWidget` inside `Container(id="home-main-region")` beside `HomeRail` with `border: none; padding: $ds-space-0; margin: $ds-space-0;` so `#home-rail.region.y == #home-canvas.region.y` remains exact (preserving `test_home_dashboard_regions_fit_default_viewport`):
    - Wide (`size.width >= 110`): `#home-main-region` has horizontal layout (`HomeCanvas` + `HomeKanbanColumnWidget` side-by-side).
    - Narrow (`size.width < 110`): `#home-main-region` toggles CSS class `.home-main-stacked` (vertical layout) so `HomeRail` and `HomeCanvas` keep their exact `80×24` side-by-side layout and the Kanban panel sits cleanly below `HomeCanvas` with bounded height.
  - All rules live in `tldw_chatbook/css/features/_home.tcss` using `$ds-*` tokens (rebuilt with `build_css.py`).

### 4.3 Home Worker & Boot-Budget Invariants

- `HomeScreen.on_screen_resume()` schedules `_refresh_home_kanban_widget()` in its own exclusive async worker group (`home-kanban-widget`), **never** on the 3s active-work auto-refresh timer and **skipped** when `_home_dashboard_test_input` is set.
- `HomeScreen` does **not** import `Kanban_Interop` or `tldw_api.kanban_schemas` at module top level (ADR-097 / TASK-21107).
- `HomeScreen` calls `catalog.list_boards(allow_lazy_local_skip=True)` so a fresh profile with no `tldw_chatbook_kanban.db` never creates the DB file on Home mount (TASK-21105).

---

## 5. Error Handling, Security & Verification

### 5.1 Security & Resilience
- Explicit Backlog.md paths are checked via `tldw_chatbook.Utils.path_validation` and `tldw_chatbook.Utils.sensitive_paths` (`find_root_binding_conflict` / `is_sensitive_path`) before saving.
- All Backlog.md task reads/writes verify strict containment inside `<project_root>/backlog/`.
- Workspace read-only bindings and per-binding exclusions (ADR-174) are enforced at the catalog & adapter boundary.
- Runtime error notifications always render literally (`markup=False`), and card/column/board names always render markup-free (`markup=False` or `escape_markup`).
- Missing/deleted configured board or column on Home degrades gracefully to `"Unavailable — choose another board/column"` with no crash.

### 5.2 Targeted Automated Test Plan
1. `Tests/Kanban/test_backlog_md_adapter.py` — config parsing (snake/camelCase), status case-insensitivity & unknown statuses, hierarchical IDs (`TASK-10.0`), next-ID allocation across `tasks/`/`drafts/`/`archive/tasks/`, surgical frontmatter & AC/DoD writes preserving untouched lines and file mode (`0o644`), atomic archive, lock placement outside repo, concurrent-edit conflict detection, symlink/traversal rejection, mtime cache invalidation, and cross-parse verification against `backlog_py.markdown.task_parser`.
2. `Tests/Kanban/test_board_catalog.py` — local + config + Workspace discovery, deduplication, read-only & excluded Workspace bindings, lazy local DB non-creation guard.
3. `Tests/Kanban/test_kanban_board.py` — existing tests preserved + new tests for board switcher & CRUD, local column manager, `CardEditorModal` create/edit, `MoveCardModal`, in-column reorder, archive/delete confirmation, checklist/AC modal, priority/label filtering, `check_action` input/read-only guards, column windowing (`Show more`), and `apply_navigation_context` deep-linking.
4. `Tests/UI/test_home_kanban_widget.py` + regression run of `Tests/UI/test_home_screen.py`, `Tests/UI/test_home_triage_rail.py`, `Tests/UI/test_home_dashboard_seams.py`, `Tests/UI/test_timer_path_layout_cost.py`.
5. **CSS & Governance**: `python tldw_chatbook/css/build_css.py` followed by `Tests/UI/test_design_token_governance.py`, `Tests/UI/test_css_bundle_sync_guard.py`, `Tests/UI/test_widget_css_consolidation.py`, `Tests/UI/test_component_pattern_governance.py`.

### 5.3 Live UAT Checklist (Real App in tmux)
1. Fresh private `0700` profile outside `/tmp`; confirm `tldw_chatbook_kanban.db` is NOT created on initial Home load.
2. Verify Home renders cleanly at both `140×40` (side-by-side 3-pane) and `80×24` (stacked Kanban panel below Canvas, primary actions visible).
3. Navigate to `F9` Kanban: bootstrap `"Personal"` board, create second board, switch boards, add/rename/reorder columns, create rich card, edit card, toggle checklist items, reorder within column, move across columns, filter by text/priority/label, archive & delete cards, restart app and confirm full persistence.
4. Add a disposable git-tracked `backlog.md` project folder via Board Switcher: view columns, create task, move column, edit description, toggle AC checkbox, archive task — verify `git status` (no `.lock` files, no `100644 -> 100600` mode diffs) and `git diff` (surgical changes only).
5. Point at this repo's 6,711-task `backlog/` read-only to confirm fast load, windowing (`Show more`), and instant search/filter responsiveness.
6. Configure Home Kanban widget to a local column and then to a `backlog.md` `"To Do"` column; click a card on Home and confirm `F9` Kanban opens that exact board with that exact card selected and revealed.
