# Kanban — a keyboard-first board for local and Backlog.md boards

The Kanban destination (nav strip: **Kanban**, or `f9`; command palette:
`"kanban"` / `"board"` / `"kanban board"`) is a keyboard-first work board
supporting both Chatbook's local SQLite boards and direct `backlog-md-py` /
Backlog.md project folders from one unified interface.

## Board sources

Press `b` (or click **Boards**) to switch between boards or manage sources.
The header and Board Switcher label each board with its source badge
(`Local`, `Backlog.md`, or `Backlog.md · Workspace`, plus `· Read-Only` /
`· RO` when write-locked). Your last opened board is remembered under
`[kanban] last_board_key` in `config.toml`.

### Local SQLite boards (`tldw_chatbook_kanban.db`)

- **Multi-board CRUD**: use the Board Switcher (`b`) to create (**New local**),
  **Rename**, or **Archive** local boards.
- **Column management**: press `c` (or click **Columns**) to **Add**,
  **Rename**, reorder (**Move Up** / **Move Down**), or **Archive** columns.
  Archiving a non-empty column prompts for confirmation. Duplicate column
  names are disambiguated on display (for example, `"Doing"` and `"Doing (2)"`).
- **Card fields & actions**: title, column, priority (`low`, `medium`,
  `high`, `urgent`), labels, due date (`YYYY-MM-DD`), description, checklists
  (`x`), column move, in-column reorder, archive (`a`), and permanent delete (`d`).
- **Lazy DB creation**: a fresh install ships without creating
  `tldw_chatbook_kanban.db` on disk. Pressing `n` on an empty store creates your
  first local board — **Personal**, with **To Do / Doing / Done** columns — and
  you can also create boards directly in `b`.

### Backlog.md projects (`backlog/config.yml` + `backlog/tasks/*.md`)

Chatbook reads and edits Backlog.md repositories directly via its in-tree
adapter — no external `backlog-md-py` dependency and no shadow SQLite copy.

- **Automatic discovery**: active `local-filesystem` Workspace folder bindings
  that contain a valid `backlog/config.yml` appear automatically as
  `Backlog.md · Workspace` boards. Read-only / `inspect-only` bindings open as
  read-only (`· RO`), and per-binding exclusions (ADR-174) that hide `backlog/`,
  `backlog/tasks/`, or `backlog/config.yml` omit the board.
- **Explicit folders**: add or remove project folders in the Board Switcher
  (`b` → **Backlog.md project folder** → **Add Backlog.md** / **Remove folder**),
  or configure `[kanban] backlog_projects` in `config.toml`:

  ```toml
  [kanban]
  backlog_projects = ["/path/to/project"]
  ```

  Explicitly configured paths are writable and take precedence if the same
  folder is also bound in a Workspace.
- **Clean surgical git diffs & zero repo lock files**: mutations preserve
  untouched YAML frontmatter keys/order, file permissions, and untouched
  Markdown sections, committing atomically via temp file + replace. Cross-process
  write locks live in Chatbook's user data directory (`<user_data_dir>/kanban_locks/`),
  never inside your repository. Full modal edits (`e`) check file modification
  state and warn rather than silently overwriting concurrent external edits.
- **Source-specific behavior**: columns come from `statuses` in
  `backlog/config.yml` (defaulting to `To Do`, `In Progress`, `Done`; unknown
  statuses append as trailing columns) and are not editable in-app (`c` is
  disabled). Cards support priority, labels, assignees, milestone, description,
  and Acceptance Criteria / Definition of Done checklists (`x`). Archiving (`a`)
  moves the task file to `backlog/archive/tasks/`; hard delete (`d`) is disabled.

## The board, scale windowing, and filtering

Columns render in order, each showing up to **50 cards** initially. When a
column contains more than 50 cards, a **Show more (+N of M remaining)** button
at the bottom of the column loads the next 50; moving keyboard selection past
the visible window expands it automatically.

```
┌─ To Do (2) ───────┐  ┌─ Doing (0) ─┐  ┌─ Done (1) ────────┐
│ #1 [high] first   │  │ No cards    │  │ TASK-3  Done card │
│ #2 second         │  │             │  │ [✓ 2/2] #docs     │
└───────────────────┘  └─────────────┘  └───────────────────┘
```

The filter bar above the columns searches across the **entire board** (not just
the 50-card visible window):

- `/` focuses **Filter cards…**, matching id, display id, title, description,
  milestone, labels, and assignees.
- **All priorities** and **All labels** dropdowns narrow cards by exact
  priority or label.
- The board header displays visible/total counts, active filters, and any
  malformed-file parse warnings (`! N parse warning(s)`).

The inspector strip below the board displays the selected card's full details,
description, source filename, and checklists/AC. Press `Enter` to focus it;
arrows, `PageUp`/`PageDown`, and `Home`/`End` scroll long details, and `Escape`
returns to board navigation.

## Keys

All board actions use single-letter or Shift+letter bindings (ADR-299); clicking
a card also selects it.

| Key | Action | Notes / availability |
|---|---|---|
| `←` / `→` (or `h` / `l`) | Move between columns | Empty columns are skipped |
| `↑` / `↓` (or `k` / `j`) | Move between cards in the current column | Auto-expands 50-card column windows |
| `Enter` | Focus the selected card's detail inspector | Scrollable; `Escape` returns to the board |
| `Escape` | Return from the inspector or filter bar to board navigation | — |
| `b` | Open **Switch or manage boards** (`Boards` button) | Local board CRUD + Backlog.md folder add/remove |
| `c` | Open **Manage columns** (`Columns` button) | **Local SQLite boards only** (disabled on Backlog.md & read-only boards) |
| `n` | Create a new card in the focused column (`+ Card` button) | On an empty store, creates **Personal** (`To Do / Doing / Done`); disabled on read-only boards |
| `e` | Edit the selected card | Due date on local boards; assignees & milestone on Backlog.md; disabled on read-only boards |
| `m` | Move the selected card to any column via picker | Disabled on read-only boards |
| `Shift+H` / `Shift+L` | Move the selected card to the previous / next column | Disabled on read-only boards |
| `Shift+K` / `Shift+J` | Reorder the selected card up / down within its column | Updates `ordinal` on Backlog.md; disabled on read-only boards |
| `x` | Open **Checklist** / AC / DoD modal (`Space`/`Enter` toggles, input adds items) | Disabled on read-only boards (checklists still display in the inspector) |
| `a` | Archive the selected card (with confirmation) | Soft-archives in SQLite on local boards; moves file to `backlog/archive/tasks/` on Backlog.md; disabled on read-only boards |
| `d` | Permanently delete the selected card (with confirmation) | **Local SQLite boards only** (disabled on Backlog.md & read-only boards) |
| `/` | Focus the filter box (`Filter cards…`) | Searches the full board across all columns |
| `r` | Refresh the board from the store / disk | — |

## Home screen Kanban column widget

The **Home** screen (`F1`) includes a compact Kanban column panel showing cards
from a chosen board and column (defaulting to `To Do` or `Upcoming` when no
column is pinned):

- **Responsive layout**: sits beside the Home focus canvas on terminals `>= 110`
  columns wide, and stacks cleanly below the canvas on narrower terminals
  (`< 110` columns) while keeping the left rail and canvas side-by-side.
- **Inline configuration**: click **Select** in the widget header to pick the
  **Board**, **Column**, and **Max items** (`5`, `8`, `12`, or `20`; default
  `8`). Settings persist under `[home.kanban_widget]` in `config.toml`:

  ```toml
  [home.kanban_widget.selection]
  board_key = "local:1"
  column_name = "To Do"
  max_items = 8
  ```

- **Deep-link navigation**: click any card row to jump straight to that board,
  column, and card in `F9` Kanban (clearing active filters so the target card
  is visible), or click **Open** to open the pinned board and column.
- **Fresh-profile safe**: loading the widget skips uninitialized local DB
  creation, preserving lazy `tldw_chatbook_kanban.db` initialization until you
  explicitly create a local board.

## Governance

- [ADR-237](../../backlog/decisions/237-kanban-board-port-and-data-ownership.md) —
  original keyboard-first board UI port and local service data ownership.
- [ADR-362](../../backlog/decisions/362-kanban-multi-source-and-backlog-md-adapter.md) —
  multi-source `KanbanBoardSource` / `KanbanBoardCatalog`, in-tree
  `BacklogMdBoardAdapter`, and Home Kanban column widget.
