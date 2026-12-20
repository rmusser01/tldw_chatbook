# Kanban Board Parity, Backlog.md Integration & Home Column Widget Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver daily-driver Kanban board parity (`F9`), direct read/write `backlog-md-py` Markdown board support, a configurable Home screen Kanban column widget, and full live UAT verification.

**Architecture:** Introduce a store-agnostic `KanbanBoardSource` protocol and lazy `KanbanBoardCatalog` (`Kanban_Interop/`) unifying `LocalKanbanBoardAdapter` (wrapping `LocalKanbanService` with batched queries) and an in-tree `BacklogMdBoardAdapter` (using `PyYAML`, `portalocker`, `path_validation`, and an `(mtime_ns, size)` scan cache with surgical atomic writes). Both the upgraded `KanbanBoardScreen` (`F9`) and the new `HomeKanbanColumnWidget` consume this single catalog and shared view-models without violating boot-import budgets (ADR-097) or lazy DB creation (TASK-21105).

**Tech Stack:** Python ≥3.12, Textual 8.2.8, SQLite, PyYAML, portalocker, pytest, pytest-asyncio.

**Spec:** `Docs/superpowers/specs/2026-12-08-kanban-backlog-md-and-home-widget-design.md`
**ADR:**
- ADR required: yes
- ADR path: `backlog/decisions/414-kanban-multi-source-and-backlog-md-adapter.md`
- Reason: Amends ADR-237 to widen Kanban data ownership to multi-source (`local` + in-tree `backlog.md` read/write adapter) and adds a Home dashboard Kanban panel with lazy-DB and boot-budget invariants.

## Global Constraints

- Zero new external dependencies: `BacklogMdBoardAdapter` uses only stdlib + existing base deps (`PyYAML`, `portalocker`, `path_validation`, `sensitive_paths`).
- Boot import budget (ADR-097 / TASK-21107): `HomeScreen` never imports `Kanban_Interop` or `tldw_api.kanban_schemas` at module top level; `app.kanban_board_catalog` stays lazy and never triggers `_build_kanban_services()` on boot.
- Lazy DB creation (TASK-21105): opening Home on a fresh profile where `tldw_chatbook_kanban.db` does not exist MUST NOT create the DB file (`allow_lazy_local_skip=True`).
- Design tokens & CSS (ADR-150 / ADR-161): zero raw hex values or numeric padding/margin/width/height literals in TCSS; rebuild generated CSS with `python tldw_chatbook/css/build_css.py`; pass `test_design_token_governance.py`, `test_css_bundle_sync_guard.py`, `test_widget_css_consolidation.py`, `test_component_pattern_governance.py`.
- Keybindings & Footer honesty (ADR-299): single-letter htop-style keys only, no terminal-convention `ctrl+*` bindings, `check_action` hides/disables unsupported actions on read-only and Backlog.md boards, and blocks all board keys while `Input`/`Select`/`TextArea` has focus.
- Git hygiene for `backlog.md` writes: write locks live in `<user_data_dir>/kanban_locks/` (never inside git repos); atomic temp-file writes preserve file permission bits (`0o644` default); dates format as `YYYY-MM-DD HH:MM` (or `YYYY-MM-DD` when `include_datetime_in_dates: false`); untouched YAML/Markdown stays intact.
- Markup safety: every card/board/column label and runtime error toast renders with `markup=False` or `escape_markup` / `rich.text.Text`.
- Testing discipline (`AGENTS.md`): targeted test runs only; never run a full-repo sweep without asking the user.

---

## File Structure Map

| File | Responsibility |
|---|---|
| `tldw_chatbook/Constants.py` | Add `KANBAN_NAV_CONTEXT_BOARD_KEY`, `KANBAN_NAV_CONTEXT_COLUMN`, `KANBAN_NAV_CONTEXT_CARD_ID` |
| `tldw_chatbook/UI/Kanban/board_models.py` | Pure view-models (`BoardRef`, `BoardCapabilities`, `ChecklistItemView`, `CardView`, `BoardSnapshot`, `FilterState`, `SelectionState`) and pure filter/selection math |
| `tldw_chatbook/Kanban_Interop/board_source.py` | `KanbanBoardSource` protocol, mutation payload dataclasses, `StaleCardConflictError`, `ReadOnlyBoardError` |
| `tldw_chatbook/Kanban_Interop/local_board_adapter.py` | `LocalKanbanBoardAdapter` wrapping `LocalKanbanService` with batched label/checklist queries & full CRUD |
| `tldw_chatbook/Kanban_Interop/backlog_md_adapter.py` | In-tree `BacklogMdBoardAdapter`: `backlog/config.yml` + `backlog/tasks/*.md` `(mtime_ns, size)` cache, lazy details, surgical atomic writes, archive, containment |
| `tldw_chatbook/Kanban_Interop/board_catalog.py` | `KanbanBoardCatalog`: merges local DB, `[kanban] backlog_projects`, Workspace folder bindings (read-only & ADR-174 exclusions), shared scan cache |
| `tldw_chatbook/app.py` & `tldw_chatbook/app_service_wiring.py` | Lazy `_kanban_board_catalog` slot + `kanban_board_catalog` property |
| `tldw_chatbook/UI/Kanban/board_modals.py` | `BoardSwitcherModal`, `ColumnManagerModal`, `CardEditorModal`, `MoveCardModal`, `ChecklistModal` |
| `tldw_chatbook/UI/Kanban/board_widgets.py` | `BoardHeader`, `BoardFilterBar`, `BoardColumn` (50-card windowing), `CardWidget` (rich metadata badges), `CardInspector` |
| `tldw_chatbook/UI/Kanban/kanban_board_screen.py` | Upgraded `KanbanBoardScreen`: multi-source, all CRUD & checklist actions, debounced filter, `check_action` guards, `apply_navigation_context` |
| `tldw_chatbook/Home/home_kanban_state.py` | Pure Home Kanban preferences, coercion/serialization, card summary & column state models, auto-default column resolution |
| `tldw_chatbook/Widgets/Home/home_kanban_widget.py` | `HomeKanbanColumnWidget(RecomposeCaptureGuard, Vertical)`, typed messages, `HomeKanbanPickerModal` |
| `tldw_chatbook/UI/Screens/home_screen.py` & `tldw_chatbook/css/features/_home.tcss` | Responsive `#home-main-region` container, off-thread `home-kanban-widget` worker, deep-link handler, tokenized CSS |
| `Docs/User_Guide/kanban.md` | Updated user documentation covering new keys, Backlog.md boards, and Home column widget |
| `Tests/Kanban/test_backlog_md_adapter.py` | Unit + integration + `backlog_py` cross-parse tests for `BacklogMdBoardAdapter` |
| `Tests/Kanban/test_board_catalog.py` | Discovery, deduplication, Workspace RO/exclusion, denylist, and lazy-DB non-creation tests |
| `Tests/Kanban/test_kanban_board.py` | Expanded pure logic + Textual pilot tests for all Kanban modals, actions, guards, windowing, deep-link |
| `Tests/UI/test_home_kanban_widget.py` | Home widget state, picker persistence, responsive layout, lazy-DB guard, deep-link tests |

---

### Task 1: Shared Kanban View-Models (`board_models.py`) & Navigation Constants

**Files:**
- Modify: `tldw_chatbook/Constants.py` (near `TAB_KANBAN` / nav context keys)
- Modify: `tldw_chatbook/UI/Kanban/board_models.py`
- Test: `Tests/Kanban/test_kanban_board.py`

**Interfaces:**
- Consumes: none (pure leaf models)
- Produces:
  - `Constants`: `KANBAN_NAV_CONTEXT_BOARD_KEY`, `KANBAN_NAV_CONTEXT_COLUMN`, `KANBAN_NAV_CONTEXT_CARD_ID`
  - `board_models`: `BoardRef`, `BoardCapabilities`, `ChecklistItemView`, `CardView` (`id: str`, accepts `int | str`), `BoardSnapshot`, `FilterState(text, priority, label)`, `SelectionState(card_id: str | None, status: str | None, row: int)`, `filter_snapshot`, `select_after_refresh`

- [ ] **Step 1: Write failing unit tests for widened models, priority/label filters, and `str`/`int` ID normalization**

Add to `Tests/Kanban/test_kanban_board.py`:
```python
def test_card_view_normalizes_int_and_string_ids() -> None:
    local_card = CardView(id=42, list_id=1, title="Local", status="To Do")
    md_card = CardView(id="TASK-38697", list_id="To Do", title="MD", status="To Do")
    assert local_card.id == "42"
    assert local_card.display_id == "#42"
    assert md_card.id == "TASK-38697"
    assert md_card.display_id == "TASK-38697"


def test_filter_snapshot_narrows_by_priority_label_and_text() -> None:
    c1 = CardView(
        id="TASK-1", list_id="To Do", title="Auth fix", status="To Do",
        priority="high", labels=("security", "backend"), assignees=("@alice",),
    )
    c2 = CardView(
        id="TASK-2", list_id="To Do", title="Docs", status="To Do",
        priority="low", labels=("docs",),
    )
    snap = _snapshot({"To Do": (c1, c2)})
    by_prio = filter_snapshot(snap, FilterState(priority="high"))
    assert [c.id for c in by_prio.columns["To Do"]] == ["TASK-1"]
    by_label = filter_snapshot(snap, FilterState(label="docs"))
    assert [c.id for c in by_label.columns["To Do"]] == ["TASK-2"]
    by_assignee = filter_snapshot(snap, FilterState(text="@alice"))
    assert [c.id for c in by_assignee.columns["To Do"]] == ["TASK-1"]


def test_kanban_nav_context_constants_exist() -> None:
    from tldw_chatbook.Constants import (
        KANBAN_NAV_CONTEXT_BOARD_KEY,
        KANBAN_NAV_CONTEXT_CARD_ID,
        KANBAN_NAV_CONTEXT_COLUMN,
    )
    assert KANBAN_NAV_CONTEXT_BOARD_KEY == "kanban_board_key"
    assert KANBAN_NAV_CONTEXT_COLUMN == "kanban_column"
    assert KANBAN_NAV_CONTEXT_CARD_ID == "kanban_card_id"
```

- [ ] **Step 2: Run tests to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_kanban_board.py -k "normalizes_int or priority_label or nav_context" -v`
Expected: FAIL (`ImportError` / `TypeError` for missing fields/constants).

- [ ] **Step 3: Implement `Constants.py` nav keys and upgraded `board_models.py`**

Add to `tldw_chatbook/Constants.py` alongside other `*_NAV_CONTEXT_*` constants:
```python
KANBAN_NAV_CONTEXT_BOARD_KEY = "kanban_board_key"
KANBAN_NAV_CONTEXT_COLUMN = "kanban_column"
KANBAN_NAV_CONTEXT_CARD_ID = "kanban_card_id"
```

Update `tldw_chatbook/UI/Kanban/board_models.py`:
- Add `BoardRef`, `BoardCapabilities` (with `.local_default()` and `.backlog_md(read_only: bool)` constructors), and `ChecklistItemView`.
- Update `CardView` with `__post_init__` normalizing `object.__setattr__(self, "id", str(self.id))`, adding `labels`, `assignees`, `milestone`, `checklists`, `checklist_done`, `checklist_total`, `position`, `source_path`, `details_loaded`, and `display_id` returning `f"#{self.id}"` if `self.id.isdigit()` else `self.id`.
- Update `SelectionState` with `__post_init__` normalizing non-None `card_id` to `str(self.card_id)`.
- Update `BoardSnapshot` with optional `board_ref`, `column_ids`, `available_labels`, `available_priorities`, `capabilities`, `parse_warnings`.
- Update `FilterState(text="", priority="", label="")` and `filter_snapshot` to filter across text (`id`, `display_id`, `title`, `description`, `labels`, `assignees`, `milestone`), `priority`, and `label`.

- [ ] **Step 4: Run targeted tests to verify pass**

Run: `.venv/bin/pytest Tests/Kanban/test_kanban_board.py -v`
Expected: PASS (all existing + new model tests pass).

---

### Task 2: Unified `KanbanBoardSource` Protocol & `LocalKanbanBoardAdapter`

**Files:**
- Create: `tldw_chatbook/Kanban_Interop/board_source.py`
- Create: `tldw_chatbook/Kanban_Interop/local_board_adapter.py`
- Test: `Tests/Kanban/test_local_board_adapter.py`

**Interfaces:**
- Consumes: `tldw_chatbook.UI.Kanban.board_models.*`, `LocalKanbanService` (lazy, never importing `tldw_api.kanban_schemas` at module top level)
- Produces:
  - `board_source.py`: `CardCreatePayload`, `CardUpdatePayload`, `StaleCardConflictError`, `ReadOnlyBoardError`, `KanbanBoardSource` Protocol
  - `local_board_adapter.py`: `LocalKanbanBoardAdapter` implementing `list_boards`, `load_snapshot`, `load_card_detail`, `create_board`, `rename_board`, `archive_board`, `bootstrap_default_board`, `create_column`, `rename_column`, `reorder_columns`, `archive_column`, `create_card`, `update_card`, `move_card`, `reorder_cards`, `archive_card`, `delete_card`, `toggle_checklist_item`, `add_checklist_item`, `local_db_exists`

- [ ] **Step 1: Write failing tests in `Tests/Kanban/test_local_board_adapter.py`**

Test:
- `test_local_db_exists_does_not_create_file_on_disk(tmp_path)`: `LocalKanbanService(db_path=tmp_path / "kanban.db")` → `adapter.local_db_exists() is False` and `(tmp_path / "kanban.db").exists() is False`.
- `test_bootstrap_and_full_card_label_checklist_lifecycle(tmp_path)`: bootstrap board, create column, rename column, reorder columns, create card with description/priority/due_date/labels (auto-creating missing board labels with valid color), update card & sync labels, add & toggle checklist item, verify `load_snapshot` returns `checklist_done == 1`, `checklist_total == 1` and `labels`, reorder cards within column, move card across columns, archive & delete card.
- `test_duplicate_column_names_stay_disambiguated(tmp_path)`: preserves `"Done"`, `"Done (2)"` disambiguation contract.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_local_board_adapter.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `board_source.py` and `local_board_adapter.py`**

In `local_board_adapter.py`:
- `load_snapshot(board_ref)`: queries lists + cards, then uses ONE `with self.service.connection() as conn:` read block to fetch all board labels (`kanban_labels`), card-label mappings (`kanban_card_labels`), and checklist item counts (`SELECT cl.card_id, COUNT(ci.id) AS total, SUM(CASE WHEN ci.checked != 0 THEN 1 ELSE 0 END) AS done FROM kanban_checklists cl LEFT JOIN kanban_checklist_items ci ON ci.checklist_id = cl.id GROUP BY cl.card_id`), avoiding N+1 DB connections!
- `load_card_detail(board_ref, card_id)`: loads full `ChecklistItemView` tuple via `list_checklists` + `list_checklist_items` and returns updated `CardView(..., details_loaded=True)`.
- `create_card` / `update_card`: normalizes requested label names; creates any missing board label via `create_label(board_id, {"name": name, "color": "blue"})`, then diffs `assign_label_to_card` / `remove_label_from_card`.
- `add_checklist_item`: if card has no checklist yet, creates `"Checklist"` first, then adds item.
- `reorder_cards`: calls `service.reorder_cards(list_id, {"ids": [int(cid) for cid in ordered_card_ids]})`.
- `reorder_columns`: calls `service.reorder_lists(board_id, {"ids": [int(lid) for lid in ordered_list_ids]})`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Kanban/test_local_board_adapter.py -v`
Expected: PASS.

---

### Task 3: In-Tree `BacklogMdBoardAdapter`

**Files:**
- Create: `tldw_chatbook/Kanban_Interop/backlog_md_adapter.py`
- Test: `Tests/Kanban/test_backlog_md_adapter.py`

**Interfaces:**
- Consumes: `board_models.*`, `board_source.*`, `yaml`, `portalocker`, `tldw_chatbook.Utils.path_validation`
- Produces:
  - `BacklogProjectConfig`, `BacklogMdBoardAdapter` implementing `KanbanBoardSource` for a `backlog/` project root, plus `load_column_preview(column_name, limit)` and `parse_backlog_config(project_root)`.

- [ ] **Step 1: Write failing tests in `Tests/Kanban/test_backlog_md_adapter.py`**

Cover every critical contract:
1. `test_loads_config_statuses_case_insensitively_and_appends_unknown_statuses(tmp_path)`: camelCase & snake_case `config.yml`, `"to do"` → `"To Do"`, blank status → `default_status`, unexpected `"Blocked"` → trailing column.
2. `test_scan_cache_skips_unchanged_files_and_invalidates_on_mtime_change(tmp_path)`: loads snapshot, confirms second call reuses cached entries without re-reading unchanged files, edits one file and confirms only that card updates.
3. `test_create_task_allocates_next_top_level_id_across_tasks_drafts_and_archive(tmp_path)`: with `TASK-9.2` in `tasks/`, `TASK-12` in `drafts/`, `TASK-15` in `archive/tasks/`, new task gets `TASK-16` (and respects `zero_padded_ids`).
4. `test_surgical_move_and_ac_toggle_preserve_untouched_markdown_and_file_mode(tmp_path)`: creates `0o644` task with custom frontmatter key `references: [...]`, `## Description`, `## Acceptance Criteria`, `## Implementation Notes`; moves status and toggles AC `#1`; verifies:
   - untouched `references` and `## Implementation Notes` are preserved verbatim,
   - `updated_date` matches `YYYY-MM-DD HH:MM`,
   - file permissions remain `0o644` (not `0o600`),
   - NO `.lock` file exists anywhere inside `tmp_path`,
   - `backlog_py.markdown.task_parser.parse_task_markdown` parses the written file cleanly with zero errors!
5. `test_full_edit_detects_concurrent_external_modification(tmp_path)`: opens card fingerprint `(mtime_ns, size)`, modifies file externally on disk, calls `update_card` with stale fingerprint → raises `StaleCardConflictError`.
6. `test_archive_moves_task_file_into_archive_tasks(tmp_path)`: moves file to `backlog/archive/tasks/<name>.md` and removes from active columns.
7. `test_rejects_symlink_escape_and_read_only_mutations(tmp_path)`: symlink escaping project root is skipped/rejected; `BoardRef(read_only=True)` raises `ReadOnlyBoardError` on any mutation.
8. `test_malformed_task_file_records_parse_warning_without_failing_board(tmp_path)`: one corrupt YAML file + one valid task → valid task renders and `snapshot.parse_warnings` is non-empty.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_backlog_md_adapter.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `tldw_chatbook/Kanban_Interop/backlog_md_adapter.py`**

Key implementation details:
- Lock path: `lock_dir / f"project-{hashlib.sha256(str(self.project_root).encode()).hexdigest()[:16]}.lock"` (where `lock_dir` defaults to `get_user_data_dir() / "kanban_locks"` and is injectable for tests).
- Containment helper: verify resolved file path is inside `self.backlog_dir.resolve()` (rejecting symlinks outside `backlog_dir`).
- Frontmatter parser/updater: strip leading BOM (`\ufeff`), split `---` lines, parse with `yaml.safe_load`, coerce `assignee` / `labels` (`str | list` → `tuple[str, ...]`), format dates per `include_datetime_in_dates` (`%Y-%m-%d %H:%M` vs `%Y-%m-%d`). On write, only serialize modified frontmatter keys in original key order, keep body byte-for-byte untouched when only frontmatter changed.
- Marker splicing: parse and splice `<!-- SECTION:DESCRIPTION:BEGIN/END -->`, `<!-- AC:BEGIN/END -->`, `<!-- DOD:BEGIN/END -->` with exact regexes compatible with `backlog_py/markdown/task_parser.py`.
- Atomic write helper: write to `NamedTemporaryFile(dir=target.parent, delete=False)`, `fsync`, `os.chmod(tmp, mode)` (preserving existing mode or `0o644`), `os.replace(tmp, target)`.
- Sort key per column: `(ordinal if finite else float("inf"), -updated_timestamp_sort, -numeric_id_tuple)` so explicit ordinals win, then freshest/newest tasks surface first.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Kanban/test_backlog_md_adapter.py -v`
Expected: PASS.

---

### Task 4: `KanbanBoardCatalog` & Lazy App Wiring

**Files:**
- Create: `tldw_chatbook/Kanban_Interop/board_catalog.py`
- Modify: `tldw_chatbook/app.py:1634-1638`
- Modify: `tldw_chatbook/app_service_wiring.py:1040-1052`
- Test: `Tests/Kanban/test_board_catalog.py`

**Interfaces:**
- Consumes: `LocalKanbanBoardAdapter`, `BacklogMdBoardAdapter`, `sensitive_paths.find_root_binding_conflict`, `WorkspaceRegistryService` (optional), `config` (`get_cli_setting`, `save_setting_to_cli_config`)
- Produces:
  - `KanbanBoardCatalog`: `list_boards(allow_lazy_local_skip: bool = False)`, `resolve_board(board_key, allow_lazy_local_skip=False)`, `adapter_for(board_ref)`, `load_snapshot(board_ref)`, `load_card_detail(board_ref, card_id)`, `add_backlog_project(path)`, `remove_backlog_project(path)`, `get_last_board_key()`, `set_last_board_key(board_key)`
  - `TldwCli.kanban_board_catalog` lazy property in `app_service_wiring.py`

- [ ] **Step 1: Write failing tests in `Tests/Kanban/test_board_catalog.py`**

Cover:
1. `test_catalog_skips_absent_local_db_when_lazy_skip_enabled(tmp_path)`: local DB file does not exist; `list_boards(allow_lazy_local_skip=True)` returns only Backlog.md boards and NEVER creates `tldw_chatbook_kanban.db` or invokes `local_service_getter`!
2. `test_catalog_merges_local_config_and_workspace_bindings_deduplicated(tmp_path)`: local board + explicit config path + Workspace binding (same path deduplicated; distinct read-only workspace binding gets `read_only=True`; workspace binding excluding `backlog/` is skipped per ADR-174).
3. `test_add_backlog_project_validates_config_yml_and_sensitive_denylist(tmp_path)`: rejects folder missing `backlog/config.yml`, rejects sensitive path (`~/.ssh` or mocked conflict), accepts valid project root and persists normalized path.
4. `test_catalog_reuses_same_backlog_adapter_cache_across_calls(tmp_path)`: two `adapter_for(ref)` calls return the exact same `BacklogMdBoardAdapter` instance.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_board_catalog.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `board_catalog.py` and wire lazy property in `app.py` + `app_service_wiring.py`**

- In `app.py`: add `self._kanban_board_catalog: Any = None` right next to `self._kanban_scope_service: Any = None`.
- In `app_service_wiring.py`: add `@property def kanban_board_catalog(self) -> Any:` under `self._kanban_services_lock`, lazily importing `tldw_chatbook.Kanban_Interop.board_catalog.KanbanBoardCatalog` (NOT `Kanban_Interop.__init__`!) and passing:
  - `local_db_path=get_user_data_dir() / "tldw_chatbook_kanban.db"`
  - `local_service_getter=lambda: self.local_kanban_service`
  - `app_config_getter=lambda: getattr(self, "app_config", None)`
  - `workspace_registry_getter=lambda: getattr(self, "workspace_registry_service", None)`
  - `lock_dir=get_user_data_dir() / "kanban_locks"`

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Kanban/test_board_catalog.py -v`
Expected: PASS.

---

### Task 5: Kanban Board Modals (`board_modals.py`)

**Files:**
- Create: `tldw_chatbook/UI/Kanban/board_modals.py`
- Test: `Tests/Kanban/test_kanban_board.py`

**Interfaces:**
- Consumes: `SafeModalDismissMixin`, `ConfirmationDialog`, `board_models.*`, `board_source.*`
- Produces:
  - `CardEditorModal(ModalScreen[CardEditorResult | None])`
  - `BoardSwitcherModal(ModalScreen[BoardSwitcherAction | None])`
  - `ColumnManagerModal(ModalScreen[ColumnManagerAction | None])`
  - `MoveCardModal(ModalScreen[str | None])`
  - `ChecklistModal(ModalScreen[bool])` (mutates checklist live via callbacks and returns whether any change occurred)

- [ ] **Step 1: Write failing pilot tests for modals in `Tests/Kanban/test_kanban_board.py`**

Test:
- `CardEditorModal`: Create mode focuses Title input, renders literal column name (`[bold]Done[/bold]`), typing Title + pressing `Enter` submits immediately; Edit mode pre-populates title/status/priority/labels/due_date/description (or assignees/milestone on `backlog_md`).
- `BoardSwitcherModal`: renders Local + Backlog.md + RO badges, selects board, emits add/remove Backlog.md path or create/rename/archive local board action.
- `ColumnManagerModal`: emits add/rename/move_up/move_down/archive column action.
- `MoveCardModal`: selects target column via arrows + Enter.
- `ChecklistModal`: toggles item checkbox and adds new item via callback.

- [ ] **Step 2: Run new modal tests to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_kanban_board.py -k "modal" -v`
Expected: FAIL (`ImportError`).

- [ ] **Step 3: Implement `tldw_chatbook/UI/Kanban/board_modals.py`**

- Every modal inherits `SafeModalDismissMixin, ModalScreen[...]`, uses `BUNDLED_SCREEN_CSS` with `$ds-*` tokens ONLY (zero hex/numeric literals), composes canonical classes (`dialog-title`, `dialog-buttons`, `button-group`, `button-group-right`, `form-label`, `form-input`, `form-select`, `form-textarea`, `form-row`), and uses `markup=False` for all dynamic labels.

- [ ] **Step 4: Run modal tests to verify pass**

Run: `.venv/bin/pytest Tests/Kanban/test_kanban_board.py -k "modal" -v`
Expected: PASS.

---

### Task 6: Fleshed-Out `KanbanBoardScreen` (`F9`) & Widgets

**Files:**
- Modify: `tldw_chatbook/UI/Kanban/board_widgets.py`
- Modify: `tldw_chatbook/UI/Kanban/kanban_board_screen.py`
- Test: `Tests/Kanban/test_kanban_board.py`

**Interfaces:**
- Consumes: `board_models.*`, `board_catalog.KanbanBoardCatalog`, `board_modals.*`, `ConfirmationDialog`, `Constants.KANBAN_NAV_CONTEXT_*`
- Produces:
  - Upgraded `BoardHeader`, `BoardFilterBar`, `BoardColumn` (50-card windowing + "Show more"), `CardWidget`, `CardInspector`
  - Upgraded `KanbanBoardScreen` with full ADR-299 keybindings (`b`, `c`, `n`, `e`, `m`, `x`, `a`, `d`, `H`/`L`/`J`/`K`, `/`, `r`, `enter`, `escape`), `check_action` guards, debounced filtering, lazy card detail loading, and `apply_navigation_context`.

- [ ] **Step 1: Write failing tests in `Tests/Kanban/test_kanban_board.py`**

Add tests for:
- Switching between a Local board and a Backlog.md board via `b` + persisting `last_board_key`.
- Creating and editing a card via `n` and `e`, moving via `m`, reordering via `Shift+J`/`Shift+K`, toggling checklist via `x`, archiving via `a`, deleting via `d` (with confirmation).
- `check_action` disables all single-letter bindings when `#kanban-filter-text` (`Input`) or `Select` is focused; disables `c`/`d` on `backlog_md` boards; disables all mutations on `read_only` boards.
- Column DOM windowing: column with 75 cards mounts 50 `CardWidget`s + a "Show more" button (header reads `To Do (75)`); clicking "Show more" reveals all 75; searching finds card #75 even while windowed.
- `apply_navigation_context({KANBAN_NAV_CONTEXT_BOARD_KEY: ..., KANBAN_NAV_CONTEXT_CARD_ID: ...})` opens that board, expands windowing if needed, and selects that card (both pre-mount and while mounted).
- Update existing `test_new_card_flow_bootstraps_and_creates_through_the_store` and `test_new_card_modal_renders_the_column_name_literally` to verify `CardEditorModal` preserves the exact 1-keystroke quick-add flow.

- [ ] **Step 2: Run targeted tests to verify failure**

Run: `.venv/bin/pytest Tests/Kanban/test_kanban_board.py -v`
Expected: FAIL on new tests.

- [ ] **Step 3: Implement upgraded `board_widgets.py` and `kanban_board_screen.py`, then rebuild CSS**

- Keep `KanbanBoardScreen.snapshot_loader` injectable so unit tests work cleanly without a store; when `snapshot_loader` is None, route through `app.kanban_board_catalog` (falling back to wrapping `app.local_kanban_service` directly when a test fake only provides `local_kanban_service`).
- Debounce `#kanban-filter-text` changes by `0.12s` via a resettable `set_timer`.
- Rebuild CSS: `.venv/bin/python tldw_chatbook/css/build_css.py`.

- [ ] **Step 4: Run Kanban + CSS governance tests**

Run: `.venv/bin/pytest Tests/Kanban/ Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py Tests/UI/test_widget_css_consolidation.py Tests/UI/test_component_pattern_governance.py -v`
Expected: PASS.

---

### Task 7: Home Screen Kanban Column State & Widget (`home_kanban_state.py`, `home_kanban_widget.py`)

**Files:**
- Create: `tldw_chatbook/Home/home_kanban_state.py`
- Create: `tldw_chatbook/Widgets/Home/home_kanban_widget.py`
- Test: `Tests/UI/test_home_kanban_widget.py`

**Interfaces:**
- Consumes: `RecomposeCaptureGuard`, `SafeModalDismissMixin`, `escape_markup` / `rich.text.Text` (NO top-level `Kanban_Interop` import!)
- Produces:
  - `HomeKanbanPreferences`, `coerce_home_kanban_preferences`, `serialize_home_kanban_preferences`
  - `HomeKanbanCardSummary`, `HomeKanbanColumnState`, `pick_default_column_name`
  - `HomeKanbanColumnWidget` posting `HomeKanbanCardSelected`, `HomeKanbanConfigureRequested`, `HomeKanbanOpenBoardRequested`
  - `HomeKanbanPickerModal(ModalScreen[HomeKanbanPreferences | None])`

- [ ] **Step 1: Write failing tests in `Tests/UI/test_home_kanban_widget.py`**

Test:
- Pure preference coercion/serialization (invalid/out-of-range `max_items` clamped `1..25`).
- `pick_default_column_name`: prefers `"To Do"` or `"Upcoming"` (case-insensitive) over other statuses, falls back to first status.
- `HomeKanbanColumnWidget`: renders board+column header with count, renders markup-safe card buttons (titles containing `[WIP] [bold]`), equality-gated `sync_state` does zero recomposes when unchanged, stops `Button.Pressed` and posts `HomeKanbanCardSelected` / `HomeKanbanConfigureRequested` / `HomeKanbanOpenBoardRequested`, renders honest empty/unconfigured/unavailable states.
- `HomeKanbanPickerModal`: board selection populates column dropdown dynamically and returns `HomeKanbanPreferences` on Save.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv/bin/pytest Tests/UI/test_home_kanban_widget.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `home_kanban_state.py` and `home_kanban_widget.py`**

- Keep both modules lightweight and free of any `Kanban_Interop` or `tldw_api` imports.
- Style `HomeKanbanColumnWidget` via classes in `tldw_chatbook/css/features/_home.tcss` (next task) and `HomeKanbanPickerModal` via tokenized `BUNDLED_SCREEN_CSS`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/UI/test_home_kanban_widget.py -v`
Expected: PASS.

---

### Task 8: Integrate Kanban Widget into `HomeScreen` & Responsive CSS (`_home.tcss`)

**Files:**
- Modify: `tldw_chatbook/UI/Screens/home_screen.py`
- Modify: `tldw_chatbook/css/features/_home.tcss`
- Modify: `tldw_chatbook/css/core/_variables.tcss` (only if a new layout token is needed, e.g., `$ds-home-kanban-*`)
- Test: `Tests/UI/test_home_kanban_widget.py`, `Tests/UI/test_home_screen.py`, `Tests/UI/test_home_triage_rail.py`, `Tests/UI/test_home_dashboard_seams.py`, `Tests/UI/test_destination_visual_parity_correction.py`, `Tests/UI/test_timer_path_layout_cost.py`

**Interfaces:**
- Consumes: `HomeKanbanColumnWidget`, `HomeKanbanPickerModal`, `HomeKanbanPreferences`, lazy `app.kanban_board_catalog` inside worker, `Constants.KANBAN_NAV_CONTEXT_*`
- Produces: Home screen Kanban panel with persisted `[home.kanban_widget]` config, responsive wide/narrow layout, and deep-link navigation to `TAB_KANBAN`.

- [ ] **Step 1: Write failing integration tests in `Tests/UI/test_home_kanban_widget.py`**

Test:
- `HomeScreen` with a local Kanban board shows the selected column's cards on Home; clicking a card posts `NavigateToScreen(TAB_KANBAN, {KANBAN_NAV_CONTEXT_BOARD_KEY: ..., KANBAN_NAV_CONTEXT_COLUMN: ..., KANBAN_NAV_CONTEXT_CARD_ID: ...})`.
- `HomeScreen` with a `backlog.md` board shows its `"To Do"` column and persists picker selection to `[home.kanban_widget]`.
- `HomeScreen` on a fresh profile where `tldw_chatbook_kanban.db` does NOT exist does NOT create the DB file on mount/resume.
- `HomeScreen` at `140×42` lays out `#home-rail`, `#home-canvas`, and `#home-kanban-widget` horizontally with `#home-rail.region.y == #home-canvas.region.y`; at `80×24` stacks `#home-kanban-widget` below `#home-canvas` while keeping `#home-rail` and `#home-canvas` side-by-side and primary actions visible.

- [ ] **Step 2: Run test to verify failure**

Run: `.venv/bin/pytest Tests/UI/test_home_kanban_widget.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `HomeScreen` integration and `_home.tcss` rules, then rebuild CSS**

- In `home_screen.py`:
  - Wrap `HomeCanvas` and `HomeKanbanColumnWidget` inside `Container(id="home-main-region")` beside `HomeRail` inside `#home-triage-grid`.
  - In `on_resize` / `on_mount`, toggle `.home-main-stacked` on `#home-main-region` when `self.size.width < 110`.
  - In `on_screen_resume`, schedule `@work(exclusive=True, group="home-kanban-widget") async def _refresh_home_kanban_widget(self)` (skipped when `_home_dashboard_test_input` is set, and never invoked by the 3s active-work timer).
  - Inside `_refresh_home_kanban_widget`, lazily access `app.kanban_board_catalog`, call `list_boards(allow_lazy_local_skip=True)`, resolve configured/auto-default board + column, build `HomeKanbanColumnState`, and call `widget.sync_state(state)`.
  - Handle `HomeKanbanCardSelected`, `HomeKanbanOpenBoardRequested`, and `HomeKanbanConfigureRequested` (pushing `HomeKanbanPickerModal`, persisting via off-thread `save_setting_to_cli_config("home.kanban_widget", "selection", ...)`, and refreshing widget).
- In `tldw_chatbook/css/features/_home.tcss`:
  - Style `#home-main-region` with `layout: horizontal; border: none; padding: $ds-space-0; margin: $ds-space-0; height: $ds-height-full; width: $ds-width-fill;`.
  - Style `#home-main-region.home-main-stacked` with `layout: vertical;`.
  - Style `#home-kanban-widget`, `.home-kanban-header`, `.home-kanban-card-row` (rest/hover/focus/disabled states using `$ds-*` tokens).
- Rebuild CSS: `.venv/bin/python tldw_chatbook/css/build_css.py`.

- [ ] **Step 4: Run targeted Home + CSS governance tests**

Run:
```bash
.venv/bin/pytest \
  Tests/UI/test_home_kanban_widget.py \
  Tests/UI/test_home_screen.py \
  Tests/UI/test_home_triage_rail.py \
  Tests/UI/test_home_dashboard_seams.py \
  Tests/UI/test_destination_visual_parity_correction.py -k "home" \
  Tests/UI/test_timer_path_layout_cost.py \
  Tests/UI/test_design_token_governance.py \
  Tests/UI/test_css_bundle_sync_guard.py \
  Tests/UI/test_widget_css_consolidation.py \
  Tests/UI/test_component_pattern_governance.py -v
```
Expected: PASS.

---

### Task 9: User Guide Update & Live UAT Verification (Real App in tmux)

**Files:**
- Modify: `Docs/User_Guide/kanban.md`

**Interfaces:**
- Consumes: completed Kanban screen, Backlog.md adapter, and Home widget
- Produces: accurate User Guide + recorded live UAT evidence confirming all workflows work cleanly in the real TUI

- [ ] **Step 1: Update `Docs/User_Guide/kanban.md`**

Document:
- Full keyboard table (`b`, `c`, `n`, `e`, `m`, `x`, `a`, `d`, `Shift+H/L/J/K`, `/`, `r`, `Enter`, `Escape`).
- Adding & reviewing `backlog.md` / `backlog-md-py` projects (both explicit paths and automatic Workspace folder binding discovery, read-only behavior, git-clean surgical writes).
- Configuring the Home screen Kanban column widget and deep-linking to `F9`.
- Reference ADR-414 alongside ADR-237.

- [ ] **Step 2: Execute Live UAT in tmux against real `tldw_chatbook.app`**

1. Create a fresh `0700` isolated profile directory outside `/tmp` and a disposable git-initialized `backlog.md` repo with sample tasks (including `To Do`, `In Progress`, `Done`, AC checkboxes, and custom frontmatter fields).
2. Launch `.venv/bin/python -m tldw_chatbook.app` in tmux at `140×40`, dismiss any startup dialog, verify:
   - `tldw_chatbook_kanban.db` is NOT created on initial Home load.
   - Home renders cleanly at `140×40` (side-by-side) and `80×24` (stacked Kanban panel below Canvas).
3. Press `F9` to open Kanban:
   - Bootstrap `"Personal"` board with `n`, create second board via `b`, switch boards.
   - Manage columns (`c`): add `"Upcoming"`, rename, reorder.
   - Create rich card (`n`), edit card (`e`), add & toggle checklist item (`x`), reorder (`Shift+J`/`K`), move (`m` and `Shift+H`/`L`), filter by text/priority/label, archive (`a`), delete (`d`).
   - Quit (`Ctrl+Q`) and relaunch (`REUSE`) to verify full SQLite persistence.
4. Add the disposable git-tracked `backlog.md` repo via Board Switcher (`b`):
   - Verify tasks appear in columns, create a new task (`n`), move a task across columns (`Shift+L`), edit description (`e`), toggle AC checkbox (`x`), archive a task (`a`).
   - Inspect `git status` and `git diff` in the disposable repo: confirm zero `.lock` files, zero file-mode changes (`100644`), and clean surgical Markdown/YAML diffs.
5. Add this repo's 6,711-task `backlog/` folder (read-only verification): confirm fast load, 50-card column windowing (`Show more`), and instant search filtering.
6. Return to Home (`Ctrl+1`): configure Home Kanban widget to local `"Upcoming"`, verify live cards appear; reconfigure to the `backlog.md` repo's `"To Do"` column, verify tasks appear, activate a card and confirm `F9` opens directly on that board with that card selected.

- [ ] **Step 3: Report verification evidence and summarize results**

Verify every targeted test command ran cleanly and report exact test counts + live UAT results.
