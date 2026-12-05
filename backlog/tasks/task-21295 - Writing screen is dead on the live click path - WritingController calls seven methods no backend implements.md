---
id: TASK-21295
title: >-
  Writing screen is dead on the live click path - WritingController calls seven
  methods no backend implements
status: Done
assignee: []
created_date: '2026-08-23'
labels:
  - bug
  - writing
  - ui
dependencies: []
priority: high
---

## Description

Source: TASK-21125 review (perf work on the same screen). `WritingController`
was written against an interface that neither writing backend provides. Seven of
the methods it calls exist on **none** of `WritingScopeService`,
`LocalWritingService`, or `ServerWritingService`, and none of the three defines
`__getattr__`, so each call raises `AttributeError` at runtime rather than a
handled "unsupported" result.

The missing names, with the `UI/Writing_Modules/writing_controller.py` line that
calls each:

| controller line | method called |
| --- | --- |
| 64 | `get_project_structure` |
| 107 | `autosave_scene` |
| 215 | `assign_chapter` |
| 232 | `reorder_items` |
| 247 | `move_scene` |
| 266 | `search_project` |
| 313 | `restore_version_to_working_state` |

The first one is on the **live click path and is unguarded**: selecting a
project in the sidebar list runs
`Writing_Window._handle_project_selected` (`UI/Writing_Window.py:295-299`) →
`WritingWindow.load_project_structure` (`UI/Writing_Window.py:85-93`) →
`WritingController.load_project_structure`. Neither the handler nor the window
method has a `try/except`, so the `AttributeError` escapes a Textual message
handler. Every screen path that depends on the outline — which is the screen's
whole purpose — is therefore unreachable in the shipped app; only
`load_projects` (which calls `list_projects`, a method that does exist) works.

The reason this is not visible in CI: `Tests/UI/test_writing_screen.py` drives
the controller through `FakeWritingScopeService`, a test double that implements
all seven. The mounted-app tests are green over an API the app does not wire.

Scope note: TASK-21125 (held connection + thread offload) deliberately left this
unchanged. Its `_ThreadOffloadedBackend` proxy forwards attribute lookups with
`getattr(self._backend, name)`, so a missing method still raises `AttributeError`
exactly as before — the proxy neither hides nor worsens this.

## Acceptance Criteria

- [x] Selecting a project in the Writing sidebar loads its outline in the shipped app (no `AttributeError` escapes a Textual handler)
- [x] Each of the seven controller-called methods either exists on the wired backend(s) or is removed from the controller, with the affected UI affordance disabled through the existing `get_capability` / unsupported-reason seam rather than failing at call time
- [x] A test drives at least the project-select → outline path against the REAL `WritingScopeService` + `LocalWritingService` (not `FakeWritingScopeService`), so the wiring gap cannot reopen silently
- [x] `WritingWindow.load_project_structure` and its handler degrade to a status message on backend failure, as `_handle_outline_node_selected` already does

## Implementation Notes

- **Root fix (`bb685e18fc`):** Re-aligned `tldw_chatbook/UI/Writing_Modules/writing_controller.py` onto the real `WritingScopeService` / `LocalWritingService` / `ServerWritingService` contract (`get_project_tree`, `update_scene`, `update_chapter`, `reorder_chapters` / `reorder_scenes`, `restore_version`), added field allowlists and single-flight coalescing autosave (`SingleFlightSceneSaver`), and extended `WritingScopeService.get_capability(...)` to report Server `trash` and `versions` capabilities cleanly.
- **Screen replacement & ADR-360 (`cae15450f4`, `12354757fa`):** Retired legacy `WritingWindow` (`TASK-34908`) and shipped the two-mode `WritingScreen(BaseAppScreen)` (`Quiet` ↔ `Workbench`, `f10` top-level destination per `backlog/decisions/360-writing-destination-and-two-mode-harness.md`). All project/structure/detail/save handlers degrade gracefully to visible status notices on backend failures without letting exceptions escape Textual handlers.
- **Real-backend test coverage (retired `FakeWritingScopeService`):**
  - `Tests/Writing_Interop/test_writing_controller_live_wiring.py` (8 passed): real `WritingScopeService` + `LocalWritingService` CRUD, outline loading, coalescing autosave, off-event-loop SQLite execution, capability reporting.
  - `Tests/UI/test_writing_screen.py` (20 passed): real temporary SQLite mounted `WritingScreen` tests covering project/outline/scene flows, error degradation (`test_unopenable_writing_database_degrades_to_a_status_message`, `test_target_word_count_server_empty_state_gate_load_detail_error_and_none_scope`), Quiet/Workbench toggles, leader popup, and unmount safety.
- **Verification sweep (Task 8):**
  - Writing & governance suites: `test_writing_controller_live_wiring.py` (8/8), `test_local_writing_service.py` (19/19), `test_writing_session_state.py` (7/7), `test_writing_assistant_controller.py` (16/16), `test_writing_widgets.py` (18/18), `test_writing_screen.py` (20/20), `test_design_token_governance.py` (8/8), `test_css_bundle_sync_guard.py` (5/5), `test_quit_flow_prompt_choke_point.py` (all passed), `test_user_guide_contract.py` (all passed).
  - `ruff check` on all Writing modules, navigation changes, and tests: 0 violations.
  - Live visual verification (Textual Pilot 4-theme × 2-size matrix + real `tmux` captures at `120×40` and `211×44`): caught and fixed three real CSS issues in `css/features/_writing.tcss` (status strip contrast on `paper_light` improved 3.67:1 → 5.64:1; `#writing-leader-popup:focus` perimeter outline replaced with top accent rule; `#writing-prose-editor:focus` border/outline suppressed for borderless Quiet drafting) and confirmed SQLite persistence across real process restart.
