# Writing Harness Screen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

```text
ADR required: yes
ADR path: backlog/decisions/360-writing-destination-and-two-mode-harness.md
Reason: Promotes `writing` to a top-level shell destination (`f10`) in lockstep with `SHELL_DESTINATION_ORDER`/`SHELL_DESTINATION_SHORTCUTS` (ADR-299/152) and amends ADR-071 so `ctrl+shift+f` toggles Writing Quiet ↔ Workbench locally when `WritingScreen` is active.
```

**Goal:** Replace the legacy browse-only `WritingWindow` with a distractionless, keyboard-first two-mode `WritingScreen` (`Quiet` ↔ `Workbench`), repair `WritingController` (`TASK-21295`), add a which-key leader menu, and wire a minimal streaming agent sidepanel backed by `ConsoleProviderGateway` with one-action Console handoff.

**Architecture:** One mounted `WritingScreen(BaseAppScreen)` toggles CSS classes (`-writing-quiet` / `-writing-workbench`) so the prose editor (`WritingProseEditor(DetachSafeTextArea)`) never recomposes and preserves cursor, selection, undo stack, and scroll offset. Screen orchestration splits into three focused controllers under `UI/Writing_Modules/` (`writing_controller.py`, `writing_session_state.py`, `writing_assistant_controller.py`), styling compiles lazily from `css/features/_writing.tcss` via `ScreenOwnedSplit` into `screen_feature_writing.tcss` (zero boot-CSS growth), and `WritingAgentPanel` talks only to a narrow `WritingAssistantBackend` protocol so Spec 2's background research/character jobs plug in later without changing UI widgets.

**Tech Stack:** Python ≥3.12, Textual 8.x, SQLite (`LocalWritingService` + `WritingScopeService` off the event loop), `ConsoleProviderGateway`, `$ds-*` TCSS design tokens, pytest + Textual Pilot.

**Spec:** [Docs/superpowers/specs/2026-12-04-writing-harness-screen-design.md](../specs/2026-12-04-writing-harness-screen-design.md)

## Global Constraints

- Promote `writing` to a top-level destination in `SHELL_DESTINATION_ORDER` and `SHELL_DESTINATION_SHORTCUTS` in lockstep with hotkey `f10` (`ADR-299` / `ADR-152`).
- Create `backlog/decisions/360-writing-destination-and-two-mode-harness.md` BEFORE implementing code (`AGENTS.md`).
- Never block the Textual event loop with SQLite (`TASK-21125`); retire `FakeWritingScopeService` in favor of real temporary `LocalWritingService` + `WritingScopeService` (`TASK-21295`).
- `WritingProseEditor` MUST subclass `DetachSafeTextArea` (`TASK-34789`), initialize Markdown highlighting best-effort (catching `LanguageDoesNotExist`), unbind/pass-through `f6` and `f7`, and guard programmatic loads with `_hydrating_buffer`.
- Strict `ADR-299` compliance: never shadow `ctrl+q`, `ctrl+p`, `f1`, `f6`, or `SHELL_DESTINATION_SHORTCUTS`; never bind forbidden terminal keys (`ctrl+c/v/x/d/z/a/r/w`) or collide with `TextArea` (`ctrl+e/k/u/y`); `ctrl+s` flushes autosave only when the prose editor holds focus; footer hints stay 1:1 with active working bindings; quit guards go through `await_quit_prompt`.
- Strict `ADR-150` compliance: zero raw hex literals in TCSS; author in `css/features/_writing.tcss`, wire `ScreenOwnedSplit` in `css/build_css.py`, rebuild with `python tldw_chatbook/css/build_css.py`; never hand-edit generated `.tcss` bundles.
- All modals inherit `SafeModalDismissMixin` and restore focus safely on `Esc`/Cancel/backdrop.
- Ask before running the full test suite; verify with targeted pytest runs unless the user explicitly asks for a full sweep.

---

## File Map

- **Create:**
  - `backlog/decisions/360-writing-destination-and-two-mode-harness.md` — ADR for `f10` Writing destination + ADR-071 amendment.
  - `tldw_chatbook/UI/Writing_Modules/writing_session_state.py` — Pure session state holder (`WritingMode`, `ProseMeasure`, `WritingSessionState`).
  - `tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py` — `WritingAssistantBackend` protocol, `GatewayWritingAssistantBackend`, bounded 16,000-char context assembly, per-scene ephemeral thread store, `ChatHandoffPayload` builder.
  - `tldw_chatbook/Widgets/Writing/writing_prose_editor.py` — `WritingProseEditor(DetachSafeTextArea)`.
  - `tldw_chatbook/Widgets/Writing/writing_outline_rail.py` — `WritingOutlineRail(Tree)` with announced list-mode keys.
  - `tldw_chatbook/Widgets/Writing/writing_leader_popup.py` — `WritingLeaderPopup` bottom-docked which-key strip.
  - `tldw_chatbook/Widgets/Writing/writing_agent_panel.py` — `WritingAgentPanel` slim streaming chat panel.
  - `tldw_chatbook/Widgets/Writing/writing_modals.py` — `SafeModalDismissMixin` modals (quick-jump, metadata edit, versions, trash, name prompt).
  - `tldw_chatbook/css/features/_writing.tcss` — Token-only source stylesheet.
  - `tldw_chatbook/css/screen_feature_writing.tcss` — Generated lazy per-screen stylesheet (via `build_css.py`).
  - `Tests/Writing_Interop/test_writing_controller_live_wiring.py` — Real-backend unit/integration tests for `WritingController` + coalescing autosave + field allowlist + capabilities.
  - `Tests/UI/test_writing_assistant_controller.py` — Context assembly, streaming/fallback, cancellation, and handoff payload tests.
- **Modify:**
  - `tldw_chatbook/UI/Navigation/shell_destinations.py` — Promote `writing` (`f10`) out of `library.legacy_routes`.
  - `tldw_chatbook/UI/Navigation/screen_registry.py` — Add `TAB_WRITING: ("screen_feature_writing.tcss",)` to `_SCREEN_OWNED_ROUTE_CSS`.
  - `tldw_chatbook/app.py` — Delegate `action_toggle_focus_mode` to `content_screen.handle_focus_toggle()` when present.
  - `tldw_chatbook/Writing_Interop/writing_scope_service.py` — Extend `get_capability(...)` to report Server `trash` and `versions` support cleanly.
  - `tldw_chatbook/UI/Writing_Modules/writing_controller.py` — Re-align onto `WritingScopeService` real methods, add field allowlists and single-flight coalescing save queue.
  - `tldw_chatbook/UI/Writing_Modules/__init__.py` — Export `WritingController`, `WritingSessionState`, `WritingAssistantController`.
  - `tldw_chatbook/Widgets/Writing/__init__.py` — Export new widgets.
  - `tldw_chatbook/UI/Screens/writing_screen.py` — Direct `BaseAppScreen` composition replacing `WritingWindow`.
  - `tldw_chatbook/css/build_css.py` — Register `ScreenOwnedSplit` for `writing` -> `screen_feature_writing.tcss`.
  - `Tests/UI/test_writing_screen.py` — Real-SQLite mounted screen tests (retiring `FakeWritingScopeService`).
  - `Tests/UI/test_master_shell_navigation.py`, `Tests/UI/test_screen_navigation.py`, `Tests/Docs/test_user_guide_contract.py` — Update expected destination set for `writing` (`f10`).
- **Delete (Task 7, after test migration):**
  - `tldw_chatbook/UI/Writing_Window.py`
  - `tldw_chatbook/Widgets/Writing/writing_detail_panel.py`
  - `tldw_chatbook/Widgets/Writing/writing_source_panel.py`
  - `tldw_chatbook/Widgets/Writing/writing_outline_tree.py`

---

### Task 1: ADR-360, Top-Level `writing` Destination (`f10`), and Local `ctrl+shift+f` Hook

**Files:**
- Create: `backlog/decisions/360-writing-destination-and-two-mode-harness.md`
- Modify: `tldw_chatbook/UI/Navigation/shell_destinations.py:60-78,175-260`
- Modify: `tldw_chatbook/app.py:2863-2872`
- Test: `Tests/UI/test_master_shell_navigation.py`, `Tests/UI/test_screen_navigation.py`

**Interfaces:**
- Consumes: `SHELL_DESTINATION_ORDER`, `SHELL_DESTINATION_SHORTCUTS`, `TldwCli.action_toggle_focus_mode`.
- Produces: Top-level destination id `"writing"` mapped to `"f10"` (`primary_route="writing"`); duck-typed screen hook `handle_focus_toggle() -> bool` consulted by `TldwCli.action_toggle_focus_mode()`.

- [ ] **Step 1: Write ADR-360 (`backlog/decisions/360-writing-destination-and-two-mode-harness.md`)**

Create `backlog/decisions/360-writing-destination-and-two-mode-harness.md` recording:
1. Promoting `writing` out of `library.legacy_routes` into `SHELL_DESTINATION_ORDER` + `SHELL_DESTINATION_SHORTCUTS["writing"] = "f10"` in lockstep (ADR-299/152 F-row walk).
2. Two CSS-switched modes (`-writing-quiet` / `-writing-workbench`) on one mounted `WritingScreen` (preserving editor cursor/undo/scroll, mirroring ADR-071) and retiring `WritingWindow` hosting (`TASK-34908`).
3. Amending ADR-071 so `TldwCli.action_toggle_focus_mode` (`ctrl+shift+f`) checks a duck-typed `handle_focus_toggle()` hook on the active screen first: `WritingScreen` handles it locally by toggling Quiet ↔ Workbench without setting `app.focus_mode` or navigating to Console; all other screens keep ADR-071 unchanged.
4. Alternatives considered (keeping under Library, two swapped screens, embedding full Console rails) and consequences.

- [ ] **Step 2: Write failing tests for `writing` destination (`f10`) and `handle_focus_toggle()` hook**

Add assertions to `Tests/UI/test_master_shell_navigation.py`:
```python
def test_writing_is_top_level_destination_with_f10_shortcut() -> None:
    from tldw_chatbook.UI.Navigation.shell_destinations import (
        SHELL_DESTINATION_ORDER,
        SHELL_DESTINATION_SHORTCUTS,
        resolve_shell_route,
    )

    ids = [d.destination_id for d in SHELL_DESTINATION_ORDER]
    assert "writing" in ids
    assert SHELL_DESTINATION_SHORTCUTS["writing"] == "f10"
    resolved = resolve_shell_route("writing")
    assert resolved.destination_id == "writing"
    assert resolved.canonical_route == "writing"
```

And a unit test for `action_toggle_focus_mode` delegation in `Tests/UI/test_screen_navigation.py`:
```python
def test_action_toggle_focus_mode_delegates_to_screen_local_hook() -> None:
    from types import SimpleNamespace
    from tldw_chatbook.app import TldwCli

    called: list[str] = []

    class _FakeWritingScreen:
        def handle_focus_toggle(self) -> bool:
            called.append("local")
            return True

    fake_app = SimpleNamespace(
        focus_mode=False,
        _navigation_outgoing_screen=lambda: _FakeWritingScreen(),
        _set_focus_mode=lambda enabled: called.append(f"console:{enabled}"),
    )
    TldwCli.action_toggle_focus_mode(fake_app)
    assert called == ["local"]
    assert fake_app.focus_mode is False
```

- [ ] **Step 3: Run the targeted tests to verify they fail**

Run: `pytest Tests/UI/test_master_shell_navigation.py::test_writing_is_top_level_destination_with_f10_shortcut Tests/UI/test_screen_navigation.py::test_action_toggle_focus_mode_delegates_to_screen_local_hook -v`
Expected: FAIL (`"writing"` not in `ids` / `called == ["console:True"]`).

- [ ] **Step 4: Implement destination promotion in `shell_destinations.py` and hook in `app.py`**

In `tldw_chatbook/UI/Navigation/shell_destinations.py`:
1. Remove `"writing"` from the `library` `ShellDestination.legacy_routes` tuple and from `_ROUTABLE_LEGACY_ROUTES`.
2. Append to `SHELL_DESTINATION_ORDER` right after `"kanban"`:
```python
    ShellDestination(
        "writing",
        "Writing",
        "writing",
        "Distractionless two-mode prose editor with outline and minimal assistant.",
        "Open the Writing harness.",
        palette_aliases=("manuscript", "chapters", "scenes", "prose"),
        navigation_priority=45,
    ),
```
3. Add `"writing": "f10",` to `SHELL_DESTINATION_SHORTCUTS`.

In `tldw_chatbook/app.py` (`action_toggle_focus_mode`):
```python
    def action_toggle_focus_mode(self) -> None:
        """Ctrl+Shift+F: delegate to screen-local focus toggle if supported (ADR-360), else toggle Console focus mode (ADR-071)."""
        content_screen = self._navigation_outgoing_screen()
        local_toggle = getattr(content_screen, "handle_focus_toggle", None)
        if callable(local_toggle) and local_toggle():
            return
        self._set_focus_mode(not self.focus_mode)
```

- [ ] **Step 5: Run navigation & docs contract tests and update any hardcoded destination lists**

Run: `pytest Tests/UI/test_master_shell_navigation.py Tests/UI/test_screen_navigation.py Tests/Docs/test_user_guide_contract.py -v`
If any existing contract assertion enumerates exact destination IDs or shortcut maps, update those expectations (and any user-guide table checked by `test_user_guide_contract.py`) to include `writing` (`f10`) and re-run until green.

- [ ] **Step 6: Commit Task 1**

```bash
git add backlog/decisions/360-writing-destination-and-two-mode-harness.md \
        tldw_chatbook/UI/Navigation/shell_destinations.py \
        tldw_chatbook/app.py \
        Tests/UI/test_master_shell_navigation.py \
        Tests/UI/test_screen_navigation.py
git commit -m "feat(writing): promote writing to f10 destination and add ADR-360"
```

---

### Task 2: Repair `WritingController` (`TASK-21295`), Extend Capabilities, and Add Coalescing Autosave

**Files:**
- Modify: `tldw_chatbook/Writing_Interop/writing_scope_service.py:278-315`
- Modify: `tldw_chatbook/UI/Writing_Modules/writing_controller.py`
- Create: `Tests/Writing_Interop/test_writing_controller_live_wiring.py`

**Interfaces:**
- Consumes: `WritingScopeService` real methods (`list_projects`, `get_structure`, `get_{project,manuscript,chapter,scene}`, `create_{project,manuscript,chapter,scene}`, `update_{project,manuscript,chapter,scene}`, `delete_{project,manuscript,chapter,scene}`, `reorder_entities`, `create_version`, `list_versions`, `restore_version`, `list_trash`, `restore_trash`, `get_capability`).
- Produces:
  - `WritingController` async methods:
    - `load_projects(source: str) -> list[dict[str, Any]]`
    - `load_project_structure(source: str, project_id: str) -> dict[str, Any]`
    - `load_entity_detail(source: str, entity_kind: str, entity_id: str) -> dict[str, Any] | None`
    - `save_scene(source: str, scene_id: str, content_markdown: str, *, expected_version: int | None) -> dict[str, Any]`
    - `save_metadata(source: str, entity_kind: str, entity_id: str, fields: Mapping[str, Any], *, expected_version: int | None) -> dict[str, Any]`
    - `create_project(source: str, *, title: str, **fields: Any) -> dict[str, Any]`
    - `create_child(source: str, parent_context: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]`
    - `delete_entity(source: str, entity_kind: str, entity_id: str, *, expected_version: int | None) -> bool`
    - `reorder_items(source: str, project_id: str, entity_type: str, items: list[dict[str, Any]]) -> bool`
    - `create_version(source: str, entity_kind: str, entity_id: str, *, label: str | None = None) -> dict[str, Any]`
    - `list_versions(source: str, entity_kind: str, entity_id: str) -> list[dict[str, Any]]`
    - `restore_version(source: str, entity_kind: str, entity_id: str, version_number: int, *, expected_version: int | None = None) -> dict[str, Any]`
    - `list_trash(source: str, entity_type: str | None = None) -> list[dict[str, Any]]`
    - `restore_deleted(source: str, entity_kind: str, entity_id: str, *, expected_version: int | None = None) -> dict[str, Any]`
    - `get_capability(source: str, *, action: str, entity_kind: str, parent_kind: str | None = None) -> Any`
    - `filter_structure_nodes(structure: Mapping[str, Any] | None, query: str) -> list[dict[str, Any]]`
  - `SingleFlightSceneSaver`:
    - `mark_dirty(scene_id: str) -> None`
    - `flush(source: str, scene_id: str, content_provider: Callable[[], str], *, expected_version: int | None) -> dict[str, Any] | None`

- [ ] **Step 1: Write failing tests against real `LocalWritingService` + `WritingScopeService`**

Create `Tests/Writing_Interop/test_writing_controller_live_wiring.py`:
```python
from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from tldw_chatbook.UI.Writing_Modules.writing_controller import (
    SingleFlightSceneSaver,
    WritingController,
)
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService


@pytest.mark.asyncio
async def test_controller_end_to_end_on_real_local_scope_service(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Harbor Novel")
        projects = await ctrl.load_projects("local")
        assert [p["id"] for p in projects] == [proj["id"]]

        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book I"})
        ch = await ctrl.create_child(
            "local",
            {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]},
            {"title": "Chapter 1"},
        )
        sc = await ctrl.create_child(
            "local",
            {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]},
            {"title": "Opening", "content_markdown": "First line."},
        )

        structure = await ctrl.load_project_structure("local", proj["id"])
        assert structure["manuscripts"][0]["chapters"][0]["scenes"][0]["id"] == sc["id"]

        saved = await ctrl.save_scene(
            "local", sc["id"], "Updated prose here.", expected_version=sc["version"]
        )
        assert saved["content_markdown"] == "Updated prose here."
        assert saved["version"] == sc["version"] + 1

        ver = await ctrl.create_version("local", "scene", sc["id"], label="v1")
        assert ver["version_number"] == 1
        versions = await ctrl.list_versions("local", "scene", sc["id"])
        assert len(versions) == 1

        saved2 = await ctrl.save_scene(
            "local", sc["id"], "Second draft.", expected_version=saved["version"]
        )
        restored = await ctrl.restore_version(
            "local", "scene", sc["id"], ver["version_number"], expected_version=saved2["version"]
        )
        assert restored["content_markdown"] == "Updated prose here."

        assert await ctrl.delete_entity("local", "scene", sc["id"], expected_version=restored["version"])
        trash = await ctrl.list_trash("local", entity_type="scene")
        assert any(item["id"] == sc["id"] for item in trash)
        undeleted = await ctrl.restore_deleted("local", "scene", sc["id"])
        assert undeleted["deleted"] is False
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_rejects_unknown_metadata_fields(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Test")
        with pytest.raises(ValueError, match="Unsupported field"):
            await ctrl.save_metadata(
                "local", "project", proj["id"], {"id; DROP TABLE writing_projects": "x"}, expected_version=proj["version"]
            )
    finally:
        local.close()


@pytest.mark.asyncio
async def test_single_flight_saver_coalesces_concurrent_edits_without_version_conflict(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    try:
        proj = await ctrl.create_project("local", title="Novel")
        ms = await ctrl.create_child("local", {"kind": "project", "id": proj["id"]}, {"title": "Book"})
        ch = await ctrl.create_child("local", {"kind": "manuscript", "id": ms["id"], "project_id": proj["id"]}, {"title": "Ch1"})
        sc = await ctrl.create_child("local", {"kind": "chapter", "id": ch["id"], "project_id": proj["id"]}, {"title": "S1", "content_markdown": "v0"})

        buffer = {"text": "draft 1"}
        saver = SingleFlightSceneSaver(ctrl)
        started = asyncio.Event()
        release = asyncio.Event()
        orig_save = ctrl.save_scene

        async def slow_first_save(source, scene_id, content_markdown, *, expected_version=None):
            if content_markdown == "draft 1":
                started.set()
                await release.wait()
            return await orig_save(source, scene_id, content_markdown, expected_version=expected_version)

        ctrl.save_scene = slow_first_save  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            saver.flush("local", sc["id"], lambda: buffer["text"], expected_version=sc["version"])
        )
        await started.wait()
        # Edit arrives mid-flight while save #1 is running
        buffer["text"] = "draft 2 final"
        saver.mark_dirty(sc["id"])
        release.set()
        final_record = await t1
        assert final_record is not None
        assert final_record["content_markdown"] == "draft 2 final"
        assert final_record["version"] == sc["version"] + 2
    finally:
        local.close()


@pytest.mark.asyncio
async def test_controller_runs_local_sqlite_off_event_loop_thread(tmp_path: Path) -> None:
    local = LocalWritingService(tmp_path / "writing.sqlite")
    scope = WritingScopeService(local_service=local, server_service=None)
    ctrl = WritingController(scope)
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    orig_list = local.list_projects

    def spy_list():
        seen_tids.append(threading.get_ident())
        return orig_list()

    local.list_projects = spy_list  # type: ignore[method-assign]
    try:
        await ctrl.load_projects("local")
        assert seen_tids and seen_tids[0] != loop_tid
    finally:
        local.close()
```

- [ ] **Step 2: Run the new test file to verify it fails**

Run: `pytest Tests/Writing_Interop/test_writing_controller_live_wiring.py -v`
Expected: FAIL (`ImportError: SingleFlightSceneSaver` and `AttributeError: get_project_structure`).

- [ ] **Step 3: Extend `WritingScopeService.get_capability(...)` for trash/versions on Server**

In `tldw_chatbook/Writing_Interop/writing_scope_service.py` inside `get_capability(...)`:
Check `self._service_for_mode(normalized_mode)` (without raising if `server_service` is None — report unsupported with `"Server writing service is not configured."`), and when `normalized_mode == WritingBackend.SERVER`:
- `action == "restore" and entity_kind == "trash"` → unsupported if `not callable(getattr(service, "restore_trash", None))`
- `action == "list" and entity_kind == "trash"` → unsupported if `not callable(getattr(service, "list_trash", None))`
- `action in {"create", "list", "restore"} and entity_kind == "version"` → unsupported if the corresponding method is missing on `service`.

- [ ] **Step 4: Rewrite `WritingController` and add `SingleFlightSceneSaver`**

In `tldw_chatbook/UI/Writing_Modules/writing_controller.py`:
1. Define `_ALLOWED_UPDATE_FIELDS: dict[str, frozenset[str]]`:
   - `"project"`: `frozenset({"title", "subtitle", "author", "genre", "status", "synopsis", "target_word_count"})`
   - `"manuscript"`: `frozenset({"title", "synopsis", "status", "sort_order"})`
   - `"chapter"`: `frozenset({"title", "synopsis", "status", "sort_order", "manuscript_id"})`
   - `"scene"`: `frozenset({"title", "synopsis", "status", "sort_order", "content_markdown", "chapter_id", "manuscript_id"})`
2. Validate every key in `save_metadata` against `_ALLOWED_UPDATE_FIELDS[entity_kind]` (raise `ValueError(f"Unsupported field for {entity_kind}: {bad_key}")`).
3. Call `WritingScopeService`'s exact keyword-only async signatures (`get_structure(mode=..., project_id=...)`, `update_scene(mode=..., scene_id=..., expected_version=..., content_markdown=...)`, `restore_version(mode=..., entity_type=..., entity_id=..., version_number=..., expected_version=...)`, `list_trash(mode=..., entity_type=...)`, `restore_trash(mode=..., entity_type=..., entity_id=..., expected_version=...)`, `reorder_entities(mode=..., project_id=..., entity_type=..., items=...)`), preserving `_call(...)` thread offload for any non-coroutine service double.
4. Implement `SingleFlightSceneSaver`:
   - Tracks `_in_flight_task: asyncio.Task[dict[str, Any] | None] | None`, `_active_scene_id`, `_resave_needed`, `_tracked_version`.
   - `mark_dirty(scene_id)`: if a save is already running for `scene_id`, sets `_resave_needed = True`.
   - `flush(source, scene_id, content_provider, *, expected_version)`: if a save is already running for `scene_id`, sets `_resave_needed = True` and awaits the existing loop; otherwise runs a `while True` loop that reads `content_provider()`, resets `_resave_needed = False`, calls `controller.save_scene(source, scene_id, snapshot, expected_version=current_version)`, updates `current_version = saved["version"]`, and repeats once if `_resave_needed` flipped true while saving.
5. Add `filter_structure_nodes(structure, query)` returning flat list of matching projects/manuscripts/chapters/scenes for instant quick-jump search.

- [ ] **Step 5: Run tests to verify pass**

Run: `pytest Tests/Writing_Interop/test_writing_controller_live_wiring.py Tests/Writing_Interop/test_local_writing_service.py -v`
Expected: PASS.

- [ ] **Step 6: Commit Task 2**

```bash
git add tldw_chatbook/Writing_Interop/writing_scope_service.py \
        tldw_chatbook/UI/Writing_Modules/writing_controller.py \
        Tests/Writing_Interop/test_writing_controller_live_wiring.py
git commit -m "fix(writing): align WritingController with WritingScopeService and add coalescing autosave (TASK-21295)"
```

---

### Task 3: Pure `WritingSessionState` Module

**Files:**
- Create: `tldw_chatbook/UI/Writing_Modules/writing_session_state.py`
- Modify: `tldw_chatbook/UI/Writing_Modules/__init__.py`
- Create: `Tests/UI/test_writing_session_state.py`

**Interfaces:**
- Produces:
  - `WritingMode = Literal["quiet", "workbench"]`
  - `ProseMeasure = Literal["focused", "wide", "full"]`
  - `WritingSessionState` dataclass with fields: `mode`, `source`, `project_id`, `scene_id`, `scene_title`, `chapter_title`, `expected_version`, `dirty`, `save_status`, `prose_measure`, `outline_visible`, `agent_visible`, `explicit_rail_override`, `word_count`, `target_word_count`, `fidelity_warning`.
  - Methods: `toggle_mode() -> WritingMode`, `cycle_measure() -> ProseMeasure`, `effective_rails(terminal_width: int) -> tuple[bool, bool]`, `landing_mode(has_restorable_scene: bool) -> WritingMode`, `to_dict() -> dict[str, Any]`, `restore_from_dict(data: Mapping[str, Any] | None) -> None`.

- [ ] **Step 1: Write failing tests in `Tests/UI/test_writing_session_state.py`**

```python
from tldw_chatbook.UI.Writing_Modules.writing_session_state import WritingSessionState


def test_state_round_trip_and_toggles() -> None:
    state = WritingSessionState()
    assert state.landing_mode(has_restorable_scene=True) == "quiet"
    assert state.landing_mode(has_restorable_scene=False) == "workbench"

    assert state.toggle_mode() == "workbench"
    assert state.cycle_measure() == "wide"
    assert state.cycle_measure() == "full"
    assert state.cycle_measure() == "focused"

    state.source = "server"
    state.project_id = "p1"
    state.scene_id = "s1"
    restored = WritingSessionState()
    restored.restore_from_dict(state.to_dict())
    assert restored.source == "server"
    assert restored.project_id == "p1"
    assert restored.scene_id == "s1"
    assert restored.mode == "workbench"


def test_narrow_terminal_auto_collapses_unless_explicitly_overridden() -> None:
    state = WritingSessionState(mode="workbench", outline_visible=True, agent_visible=True)
    assert state.effective_rails(terminal_width=120) == (True, True)
    assert state.effective_rails(terminal_width=88) == (False, False)
    state.explicit_rail_override = True
    assert state.effective_rails(terminal_width=88) == (True, True)
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest Tests/UI/test_writing_session_state.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `writing_session_state.py` and export from `UI/Writing_Modules/__init__.py`**

Write `tldw_chatbook/UI/Writing_Modules/writing_session_state.py` with clean dataclass, validation of `source` (`"local"` / `"server"`), `mode` (`"quiet"` / `"workbench"`), `prose_measure` (`"focused"` / `"wide"` / `"full"`), narrow width threshold `NARROW_WORKBENCH_WIDTH = 100`, and `count_words(text: str) -> int` helper.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest Tests/UI/test_writing_session_state.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 3**

```bash
git add tldw_chatbook/UI/Writing_Modules/writing_session_state.py \
        tldw_chatbook/UI/Writing_Modules/__init__.py \
        Tests/UI/test_writing_session_state.py
git commit -m "feat(writing): add WritingSessionState for two-mode layout and persistence"
```

---

### Task 4: `WritingAssistantController` & `GatewayWritingAssistantBackend`

**Files:**
- Create: `tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py`
- Modify: `tldw_chatbook/UI/Writing_Modules/__init__.py`
- Create: `Tests/UI/test_writing_assistant_controller.py`

**Interfaces:**
- Consumes: `build_console_provider_selection_from_settings`, `ConsoleProviderGateway`, `ChatHandoffPayload`.
- Produces:
  - `WritingAssistantCapabilities(supports_tools: bool = False, supports_background_jobs: bool = False)`
  - `WritingSceneContext(source: str, project_id: str | None, project_title: str, project_genre: str | None, project_synopsis: str | None, chapter_title: str | None, chapter_synopsis: str | None, scene_id: str | None, scene_title: str, scene_markdown: str, selected_text: str = "", cursor_offset: int = 0)`
  - `WritingChatTurn(role: Literal["user", "assistant"], content: str)`
  - `WritingAssistantRequest(prompt: str, context: WritingSceneContext, history: tuple[WritingChatTurn, ...])`
  - `WritingAssistantBackend` `Protocol`:
    - `resolve_provider_label() -> tuple[str, str | None]`
    - `stream_reply(request: WritingAssistantRequest) -> AsyncIterator[str]`
    - `cancel() -> None`
    - `capabilities() -> WritingAssistantCapabilities`
  - `GatewayWritingAssistantBackend(WritingAssistantBackend)`
  - `WritingAssistantController`:
    - `build_messages(request: WritingAssistantRequest, *, max_scene_chars: int = 16000) -> list[dict[str, str]]`
    - `get_thread(source: str, scene_id: str | None) -> list[WritingChatTurn]`
    - `clear_thread(source: str, scene_id: str | None) -> None`
    - `stream_turn(context: WritingSceneContext, prompt: str) -> AsyncIterator[str]`
    - `cancel() -> None`
    - `build_console_handoff_payload(context: WritingSceneContext) -> ChatHandoffPayload`

- [ ] **Step 1: Write failing tests in `Tests/UI/test_writing_assistant_controller.py`**

```python
from __future__ import annotations

import pytest

from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
    WritingAssistantCapabilities,
    WritingAssistantController,
    WritingAssistantRequest,
    WritingSceneContext,
)


class _FakeBackend:
    def __init__(self, chunks: list[str], *, fail_first: bool = False) -> None:
        self.chunks = chunks
        self.cancelled = False
        self.requests: list[WritingAssistantRequest] = []

    def resolve_provider_label(self) -> tuple[str, str | None]:
        return ("TestProvider · test-model", None)

    async def stream_reply(self, request: WritingAssistantRequest):
        self.requests.append(request)
        for chunk in self.chunks:
            yield chunk

    def cancel(self) -> None:
        self.cancelled = True

    def capabilities(self) -> WritingAssistantCapabilities:
        return WritingAssistantCapabilities()


def test_context_builder_wraps_selection_and_caps_scene_markdown() -> None:
    long_body = ("A" * 10000) + "TARGET_PASSAGE" + ("B" * 10000)
    ctx = WritingSceneContext(
        source="local",
        project_id="p1",
        project_title="Glass Harbor",
        project_genre="Mystery",
        project_synopsis="A harbor conspiracy.",
        chapter_title="Chapter 3",
        chapter_synopsis="Arrival by night.",
        scene_id="s1",
        scene_title="Opening",
        scene_markdown=long_body,
        selected_text="TARGET_PASSAGE",
        cursor_offset=10000,
    )
    ctrl = WritingAssistantController(_FakeBackend([]))
    messages = ctrl.build_messages(WritingAssistantRequest("Tighten this.", ctx, ()))
    system_msg = messages[0]["content"]
    assert "Glass Harbor" in system_msg
    assert "Chapter 3" in system_msg
    assert "<selected_passage>\nTARGET_PASSAGE\n</selected_passage>" in system_msg
    assert len(system_msg) < 18500
    assert messages[-1] == {"role": "user", "content": "Tighten this."}


@pytest.mark.asyncio
async def test_stream_turn_records_ephemeral_thread_and_builds_handoff() -> None:
    backend = _FakeBackend(["Tighter ", "version."])
    ctrl = WritingAssistantController(backend)
    ctx = WritingSceneContext(
        source="local",
        project_id="p1",
        project_title="Novel",
        project_genre=None,
        project_synopsis=None,
        chapter_title="Ch 1",
        chapter_synopsis=None,
        scene_id="s1",
        scene_title="Scene 1",
        scene_markdown="Rain fell softly.",
    )
    out = [chunk async for chunk in ctrl.stream_turn(ctx, "Critique opening")]
    assert "".join(out) == "Tighter version."
    thread = ctrl.get_thread("local", "s1")
    assert [(t.role, t.content) for t in thread] == [
        ("user", "Critique opening"),
        ("assistant", "Tighter version."),
    ]
    payload = ctrl.build_console_handoff_payload(ctx)
    assert payload.source == "writing"
    assert payload.item_type == "writing-scene"
    assert payload.source_id == "s1"
    assert "Rain fell softly." in payload.body
    assert "Tighter version." in payload.body
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest Tests/UI/test_writing_assistant_controller.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `writing_assistant_controller.py`**

Implement:
- `truncate_scene_window(text: str, *, cursor_offset: int, max_chars: int = 16000) -> str` centering the window around `cursor_offset` (or selection start) with `[... truncated ...]` markers when exceeding `max_chars`.
- `GatewayWritingAssistantBackend`: resolves selection via `build_console_provider_selection_from_settings`, resolves route via `ConsoleProviderGateway`, streams chunks via `gateway.stream_chat(resolution, messages, route=None)` with one non-streaming fallback (`streaming=False`) if streaming raises before completion.
- `WritingAssistantController`: builds messages, maintains per-`(source, scene_id)` in-memory `WritingChatTurn` list, streams turns, supports `clear_thread` / `cancel`, and produces `ChatHandoffPayload` with `source="writing"`, `item_type="writing-scene"`, `source_owner=context.source`, `runtime_backend=context.source`, `display_summary`, `suggested_prompt`, and formatted scene + Q&A body.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest Tests/UI/test_writing_assistant_controller.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py \
        tldw_chatbook/UI/Writing_Modules/__init__.py \
        Tests/UI/test_writing_assistant_controller.py
git commit -m "feat(writing): add WritingAssistantController and gateway streaming backend"
```

---

### Task 5: Core Writing Widgets (`WritingProseEditor`, `WritingOutlineRail`, `WritingLeaderPopup`)

**Files:**
- Create: `tldw_chatbook/Widgets/Writing/writing_prose_editor.py`
- Create: `tldw_chatbook/Widgets/Writing/writing_outline_rail.py`
- Create: `tldw_chatbook/Widgets/Writing/writing_leader_popup.py`
- Create: `Tests/UI/test_writing_widgets.py`

**Interfaces:**
- Produces:
  - `WritingProseEditor(DetachSafeTextArea)`:
    - `load_scene_text(text: str) -> None` (uses `_hydrating_buffer` guard; does not post `ProseEdited`)
    - `selected_passage() -> str`
    - `cursor_character_offset() -> int`
    - `has_selection() -> bool`
    - `clear_selection_keep_cursor() -> None`
    - Messages: `ProseEdited(text: str, word_count: int)`, `SaveRequested()` (`ctrl+s` when focused).
  - `WritingOutlineRail(Tree[dict[str, Any]])`:
    - `set_structure(projects: list[dict[str, Any]], active_project_id: str | None, structure: Mapping[str, Any] | None, active_scene_id: str | None) -> None`
    - Messages: `SceneOpenRequested(scene_id: str)`, `MetadataEditRequested(node: dict[str, Any])`, `CreateChildRequested(parent_node: dict[str, Any])`, `RenameRequested(node: dict[str, Any])`, `DeleteRequested(node: dict[str, Any])`, `ReorderRequested(node: dict[str, Any], direction: int)`, `ReturnToEditorRequested()`.
  - `WritingLeaderPopup(Vertical)`:
    - `open_root(capabilities: Mapping[str, bool], *, has_active_scene: bool) -> None`
    - `close() -> None`
    - `is_open: bool`
    - Message: `LeaderActionSelected(action_id: str)` / `LeaderDismissed()`.

- [ ] **Step 1: Write failing widget tests in `Tests/UI/test_writing_widgets.py`**

```python
from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup
from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor


class _EditorHarness(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.edited_events: list[int] = []
        self.save_events: int = 0
        self.leader_actions: list[str] = []

    def compose(self) -> ComposeResult:
        yield WritingProseEditor(id="ed")
        yield WritingLeaderPopup(id="leader")

    def on_writing_prose_editor_prose_edited(self, event: WritingProseEditor.ProseEdited) -> None:
        self.edited_events.append(event.word_count)

    def on_writing_prose_editor_save_requested(self, _: WritingProseEditor.SaveRequested) -> None:
        self.save_events += 1

    def on_writing_leader_popup_leader_action_selected(
        self, event: WritingLeaderPopup.LeaderActionSelected
    ) -> None:
        self.leader_actions.append(event.action_id)


@pytest.mark.asyncio
async def test_prose_editor_hydration_does_not_mark_dirty_and_does_not_bind_f6_f7() -> None:
    app = _EditorHarness()
    async with app.run_test() as pilot:
        ed = app.query_one("#ed", WritingProseEditor)
        bound_keys = {b.key for b in ed.BINDINGS}
        assert "f6" not in bound_keys
        assert "f7" not in bound_keys
        ed.load_scene_text("One two three.")
        await pilot.pause()
        assert app.edited_events == []
        ed.focus()
        await pilot.press("a")
        await pilot.pause()
        assert len(app.edited_events) >= 1
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.save_events == 1


@pytest.mark.asyncio
async def test_leader_popup_gates_unsupported_actions_and_handles_submenu() -> None:
    app = _EditorHarness()
    async with app.run_test() as pilot:
        popup = app.query_one("#leader", WritingLeaderPopup)
        popup.open_root({"trash": False, "versions": True, "direct_manuscript_scene": False}, has_active_scene=True)
        await pilot.pause()
        assert popup.is_open
        # Pressing disabled 't' must not emit trash action
        await pilot.press("t")
        await pilot.pause()
        assert app.leader_actions == []
        # Pressing 'v' then 'c' emits version_create
        await pilot.press("v")
        await pilot.press("c")
        await pilot.pause()
        assert app.leader_actions == ["version_create"]
        assert not popup.is_open
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest Tests/UI/test_writing_widgets.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `writing_prose_editor.py`, `writing_outline_rail.py`, and `writing_leader_popup.py`**

Key implementation rules:
- `WritingProseEditor(DetachSafeTextArea)`:
  - Copies `TextArea.BINDINGS` filtering out `f6` and `f7`, and adds `Binding("ctrl+s", "request_save", "Save", show=False)`.
  - In `__init__`, sets `soft_wrap=True`, `show_line_numbers=False`; tries `self.language = "markdown"` wrapped in `try ... except LanguageDoesNotExist: self.language = None`.
  - `_hydrating_buffer: bool = False` suppresses `ProseEdited` emission during `load_scene_text(...)`.
- `WritingOutlineRail(Tree)`:
  - Single-letter announced list keys (`j`/`k` cursor down/up, `e`, `n`, `r`, `d`, `shift+up`/`shift+down`, `escape`).
  - Pressing `Enter` on a `scene` node posts `SceneOpenRequested(scene_id)`; pressing `Enter` on a `project`/`manuscript`/`chapter` toggles expansion without changing the open scene.
- `WritingLeaderPopup`:
  - Renders root strip (`w` Workbench, `o` Outline, `a` Agent, `p` Switch, `n` New…, `v` Versions…, `t` Trash, `m` Measure, `r` Reload, `s` Source, `Esc` Close) and 1-level sub-menus (`n`: `s/c/m/p`; `v`: `c/h`).
  - Omits or refuses any key whose capability gate is `False` (or requires an active scene when none is open).

- [ ] **Step 4: Run test to verify pass**

Run: `pytest Tests/UI/test_writing_widgets.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 5**

```bash
git add tldw_chatbook/Widgets/Writing/writing_prose_editor.py \
        tldw_chatbook/Widgets/Writing/writing_outline_rail.py \
        tldw_chatbook/Widgets/Writing/writing_leader_popup.py \
        Tests/UI/test_writing_widgets.py
git commit -m "feat(writing): add WritingProseEditor, WritingOutlineRail, and WritingLeaderPopup"
```

---

### Task 6: `WritingAgentPanel` and `SafeModalDismissMixin` Modals

**Files:**
- Create: `tldw_chatbook/Widgets/Writing/writing_agent_panel.py`
- Create: `tldw_chatbook/Widgets/Writing/writing_modals.py`
- Modify: `tldw_chatbook/Widgets/Writing/__init__.py`
- Modify: `Tests/UI/test_writing_widgets.py`

**Interfaces:**
- Consumes: `WritingAssistantController`, `WritingSceneContext`, `SafeModalDismissMixin`, `confirmation_dialog`.
- Produces:
  - `WritingAgentPanel(Vertical)`:
    - `set_provider_status(label: str, block_reason: str | None) -> None`
    - `render_thread(turns: Sequence[WritingChatTurn]) -> None`
    - `begin_assistant_stream() -> None`, `append_stream_chunk(chunk: str) -> None`, `finish_assistant_stream(error: str | None = None) -> None`
    - `last_assistant_reply() -> str`
    - Messages: `PromptSubmitted(prompt: str)`, `ClearRequested()`, `CopyLastReplyRequested(text: str)`, `OpenInConsoleRequested()`, `ReturnToEditorRequested()`.
  - Modals in `writing_modals.py` (all subclass `SafeModalDismissMixin, ModalScreen[...]`):
    - `WritingQuickJumpModal(projects, structure_nodes)` → returns `dict[str, Any] | None`
    - `WritingMetadataModal(entity_kind, title, synopsis, status)` → returns `dict[str, Any] | None`
    - `WritingVersionsModal(entity_title, versions, *, can_restore: bool)` → returns `int | None` (selected `version_number` to restore)
    - `WritingTrashModal(entries, *, can_restore: bool)` → returns `dict[str, Any] | None` (selected entry to restore)
    - `WritingNameInputModal(prompt_title, initial_value="")` → returns `str | None`

- [ ] **Step 1: Write failing tests for `WritingAgentPanel` and modal safe-dismissal in `Tests/UI/test_writing_widgets.py`**

```python
@pytest.mark.asyncio
async def test_agent_panel_submit_stream_copy_and_handoff() -> None:
    from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel

    events: list[tuple[str, str]] = []

    class _PanelApp(App[None]):
        def compose(self) -> ComposeResult:
            yield WritingAgentPanel(id="agent")

        def on_writing_agent_panel_prompt_submitted(self, e: WritingAgentPanel.PromptSubmitted) -> None:
            events.append(("submit", e.prompt))

        def on_writing_agent_panel_copy_last_reply_requested(
            self, e: WritingAgentPanel.CopyLastReplyRequested
        ) -> None:
            events.append(("copy", e.text))

        def on_writing_agent_panel_open_in_console_requested(
            self, _: WritingAgentPanel.OpenInConsoleRequested
        ) -> None:
            events.append(("handoff", ""))

    app = _PanelApp()
    async with app.run_test() as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        panel.set_provider_status("Claude · Sonnet", None)
        panel.focus_composer()
        await pilot.press("h", "i", "enter")
        await pilot.pause()
        assert ("submit", "hi") in events
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Hello writer.")
        panel.finish_assistant_stream()
        assert panel.last_assistant_reply() == "Hello writer."
        await pilot.click("#writing-agent-copy")
        await pilot.click("#writing-agent-handoff")
        await pilot.pause()
        assert ("copy", "Hello writer.") in events
        assert ("handoff", "") in events


@pytest.mark.asyncio
async def test_quick_jump_modal_escape_returns_none() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingQuickJumpModal

    results: list[object] = []

    class _ModalApp(App[None]):
        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test() as pilot:
        app.push_screen(
            WritingQuickJumpModal(projects=[{"id": "p1", "title": "Novel"}], structure_nodes=[]),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert results == [None]
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest Tests/UI/test_writing_widgets.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `writing_agent_panel.py`, `writing_modals.py`, and export via `Widgets/Writing/__init__.py`**

Ensure every modal in `writing_modals.py` inherits `SafeModalDismissMixin` (`tldw_chatbook/Widgets/modal_dismissal.py`), handles `Esc` + Cancel button + primary-button backdrop safely returning `None`, and implements `confirm_quit` where edits are unsaved (`WritingMetadataModal`).

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest Tests/UI/test_writing_widgets.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 6**

```bash
git add tldw_chatbook/Widgets/Writing/writing_agent_panel.py \
        tldw_chatbook/Widgets/Writing/writing_modals.py \
        tldw_chatbook/Widgets/Writing/__init__.py \
        Tests/UI/test_writing_widgets.py
git commit -m "feat(writing): add WritingAgentPanel and SafeModalDismissMixin writing modals"
```

---

### Task 7: Token-Only Lazy CSS, Rewritten `WritingScreen`, Retire `WritingWindow`, and Real-SQLite Screen Tests

**Files:**
- Create: `tldw_chatbook/css/features/_writing.tcss`
- Modify: `tldw_chatbook/css/build_css.py` (add `ScreenOwnedSplit` for `writing` → `screen_feature_writing.tcss`)
- Generate: `tldw_chatbook/css/screen_feature_writing.tcss` (via `python tldw_chatbook/css/build_css.py`)
- Modify: `tldw_chatbook/UI/Navigation/screen_registry.py:79-87` (add `TAB_WRITING: ("screen_feature_writing.tcss",)`)
- Modify: `tldw_chatbook/UI/Screens/writing_screen.py`
- Modify: `Tests/UI/test_writing_screen.py`
- Delete: `tldw_chatbook/UI/Writing_Window.py`, `tldw_chatbook/Widgets/Writing/writing_detail_panel.py`, `tldw_chatbook/Widgets/Writing/writing_source_panel.py`, `tldw_chatbook/Widgets/Writing/writing_outline_tree.py`

**Interfaces:**
- Consumes: `WritingController`, `SingleFlightSceneSaver`, `WritingSessionState`, `WritingAssistantController`, `GatewayWritingAssistantBackend`, all widgets in `Widgets/Writing/`, `await_quit_prompt` (`Widgets/confirmation_dialog.py`).
- Produces: Complete `WritingScreen(BaseAppScreen)` implementing:
  - `handle_focus_toggle() -> bool` (toggles Quiet ↔ Workbench locally for `ctrl+shift+f`)
  - `save_state() -> dict[str, Any]` / `restore_state(state)`
  - `confirm_quit() -> bool` / `prepare_for_quit() -> None` (flushes dirty buffer first, falls back to `await_quit_prompt`)
  - CSS mode switching (`-writing-quiet`, `-writing-workbench`, `-measure-focused`, `-measure-wide`, `-measure-full`, `-outline-hidden`, `-agent-hidden`)
  - 3-rung `Esc` ladder, `ctrl+g` & `Esc → Space` Leader Popup, `ctrl+b` mode toggle, `ctrl+j` agent toggle, `ctrl+o` quick-jump, `ctrl+s` editor flush, truthful `register_footer_shortcuts`.

- [ ] **Step 1: Author `tldw_chatbook/css/features/_writing.tcss`, register `ScreenOwnedSplit`, and build CSS**

1. Create `tldw_chatbook/css/features/_writing.tcss` using `$ds-*` tokens only (zero raw hex):
   - `WritingScreen.-writing-quiet MainNavigationBar { display: none; }`
   - `WritingScreen.-writing-quiet #writing-outline-rail { display: none; }`
   - `WritingScreen.-writing-quiet #writing-agent-panel { display: none; }`
   - `WritingScreen.-writing-quiet #writing-editor-column { align-horizontal: center; }`
   - `#writing-editor-shell.-measure-focused { max-width: 82; width: 1fr; }`
   - `#writing-editor-shell.-measure-wide { max-width: 108; width: 1fr; }`
   - `#writing-editor-shell.-measure-full { max-width: 100%; width: 1fr; }`
   - `WritingScreen.-writing-workbench #writing-outline-rail { width: 28; border-right: solid $ds-column-line; background: $ds-surface-panel; }`
   - `WritingScreen.-writing-workbench #writing-agent-panel { width: 38; border-left: solid $ds-column-line; background: $ds-surface-panel; }`
   - `WritingScreen.-outline-hidden #writing-outline-rail { display: none; }`
   - `WritingScreen.-agent-hidden #writing-agent-panel { display: none; }`
   - `#writing-prose-editor { border: none; background: $surface; padding: $ds-space-1 $ds-space-2; }`
   - `#writing-leader-popup { dock: bottom; height: auto; max-height: 4; background: $ds-surface-raised; border-top: solid $ds-control-edge; padding: $ds-space-0 $ds-space-2; }`
   - `#writing-status-strip { height: $ds-control-height-compact; background: $ds-surface-sunken; color: $ds-text-muted; padding: $ds-space-0 $ds-space-1; }`
2. Add `ScreenOwnedSplit(modules=("features/_writing.tcss",), sheets={"writing": "screen_feature_writing.tcss"}, prefixes={"writing": ("writing", "-writing-", "-measure-", "-outline-hidden", "-agent-hidden")}, pinned=frozenset())` to `tldw_chatbook/css/build_css.py`.
3. Add `TAB_WRITING: ("screen_feature_writing.tcss",)` to `_SCREEN_OWNED_ROUTE_CSS` in `tldw_chatbook/UI/Navigation/screen_registry.py`.
4. Run `python tldw_chatbook/css/build_css.py` to generate `screen_feature_writing.tcss`.

- [ ] **Step 2: Write failing real-SQLite mounted screen tests in `Tests/UI/test_writing_screen.py`**

Replace `FakeWritingScopeService` tests with real-SQLite `WritingScreen` tests covering:
1. Empty-state landing in Workbench, creating project → manuscript → chapter → scene, typing prose, debounced/`ctrl+s` save persisted to SQLite.
2. Quiet ↔ Workbench toggle via `ctrl+b`, `ctrl+shift+f`, and Leader `w`: assert `editor` widget identity (`ed_before is ed_after`), `cursor_location`, `selection`, undo stack, and scroll offset stay identical; assert `MainNavigationBar` and side rails have `display == "none"` in Quiet.
3. 3-rung `Esc` ladder: Leader Popup open → `Esc` closes popup back to editor; selection active → `Esc` clears selection; no selection → `Esc` enters Command state → `Space` opens Leader Popup → `m` cycles measure back to editor.
4. Clicking a Chapter/Manuscript in `WritingOutlineRail` expands/collapses without replacing the open scene in `WritingProseEditor`.
5. `ctrl+g` opens Leader Popup directly from editor; `v c` creates a version snapshot; `v h` restores prior version; `d` soft-deletes with confirmation; `t` restores from trash.
6. Agent panel prompt streams reply via injected test backend, includes `<selected_passage>` when text is selected, `Copy reply` triggers clipboard helper, and `Open in Console` calls `open_chat_with_handoff`.
7. `confirm_quit` flushes dirty buffer cleanly; if flush fails, calls `await_quit_prompt`.
8. `ADR-299` footer-hint truthfulness across Editor, Command, Outline, and Agent focus zones.

- [ ] **Step 3: Run `Tests/UI/test_writing_screen.py` to verify failure**

Run: `pytest Tests/UI/test_writing_screen.py -v`
Expected: FAIL (legacy `WritingWindow`-based `WritingScreen` does not satisfy new contract).

- [ ] **Step 4: Implement rewritten `tldw_chatbook/UI/Screens/writing_screen.py` and retire legacy files**

1. Compose `#writing-root` (`Horizontal` holding `WritingOutlineRail`, `#writing-editor-column` with `#writing-scene-title` + `WritingProseEditor` + `#writing-empty-state`, and `WritingAgentPanel`), `WritingLeaderPopup`, and `#writing-status-strip` directly inside `WritingScreen.compose_content()`.
2. Wire:
   - Debounced 1.5s autosave timer (`set_timer(1.5, ...)`) + `SingleFlightSceneSaver` + `_load_seq` stale-load guard.
   - `ctrl+b`, `ctrl+g`, `ctrl+j`, `ctrl+o`, `escape`, `space` (only in announced `Command` state via `check_action`).
   - `handle_focus_toggle()` for `ctrl+shift+f`.
   - `confirm_quit()` / `prepare_for_quit()` flushing first, then delegating to `await_quit_prompt` (`Widgets/confirmation_dialog.py`) if still dirty.
   - `register_footer_shortcuts(source="writing", ...)` updated on every focus/mode change so advertised keys equal active working keys.
   - `on_resize` applying `WritingSessionState.effective_rails(event.size.width)`.
   - `on_unmount` cancelling in-flight debounce timer and agent stream cleanly.
   - `WritingCommandProvider(Provider)` exposed on `WritingScreen.COMMANDS` so every leader-menu action is also discoverable and runnable from the global `ctrl+p` command palette while on Writing.
   - Server `content_markdown_fidelity` check when loading a scene, surfacing a non-blocking warning in `#writing-status-strip` when lossy.
3. Delete retired legacy files:
   - `tldw_chatbook/UI/Writing_Window.py`
   - `tldw_chatbook/Widgets/Writing/writing_detail_panel.py`
   - `tldw_chatbook/Widgets/Writing/writing_source_panel.py`
   - `tldw_chatbook/Widgets/Writing/writing_outline_tree.py`

- [ ] **Step 5: Run `Tests/UI/test_writing_screen.py` to verify pass**

Run: `pytest Tests/UI/test_writing_screen.py -v`
Expected: PASS.

- [ ] **Step 6: Commit Task 7**

```bash
git add tldw_chatbook/css/features/_writing.tcss \
        tldw_chatbook/css/screen_feature_writing.tcss \
        tldw_chatbook/css/build_css.py \
        tldw_chatbook/UI/Navigation/screen_registry.py \
        tldw_chatbook/UI/Screens/writing_screen.py \
        Tests/UI/test_writing_screen.py
git rm tldw_chatbook/UI/Writing_Window.py \
       tldw_chatbook/Widgets/Writing/writing_detail_panel.py \
       tldw_chatbook/Widgets/Writing/writing_source_panel.py \
       tldw_chatbook/Widgets/Writing/writing_outline_tree.py
git commit -m "feat(writing): ship two-mode WritingScreen harness and retire WritingWindow (TASK-34908)"
```

---

### Task 8: Targeted Governance, Architecture, Ruff, and Live Visual Verification

**Files:**
- Verify only (fix any discovered governance/contrast/navigation regression inline).

- [ ] **Step 1: Run targeted Writing, CSS token governance, quit-flow, and shell navigation tests**

Run:
```bash
pytest \
  Tests/Writing_Interop/test_writing_controller_live_wiring.py \
  Tests/Writing_Interop/test_local_writing_service.py \
  Tests/UI/test_writing_session_state.py \
  Tests/UI/test_writing_assistant_controller.py \
  Tests/UI/test_writing_widgets.py \
  Tests/UI/test_writing_screen.py \
  Tests/UI/test_design_token_governance.py \
  Tests/UI/test_css_bundle_sync_guard.py \
  Tests/UI/test_master_shell_navigation.py \
  Tests/UI/test_screen_navigation.py \
  Tests/Architecture/test_quit_flow_prompt_choke_point.py \
  Tests/Docs/test_user_guide_contract.py -v
```
Expected: All PASS.

- [ ] **Step 2: Run ruff check on modified and created Python files**

Run:
```bash
ruff check \
  tldw_chatbook/UI/Screens/writing_screen.py \
  tldw_chatbook/UI/Writing_Modules/ \
  tldw_chatbook/Widgets/Writing/ \
  tldw_chatbook/UI/Navigation/shell_destinations.py \
  tldw_chatbook/UI/Navigation/screen_registry.py \
  tldw_chatbook/Writing_Interop/writing_scope_service.py \
  Tests/Writing_Interop/test_writing_controller_live_wiring.py \
  Tests/UI/test_writing_session_state.py \
  Tests/UI/test_writing_assistant_controller.py \
  Tests/UI/test_writing_widgets.py \
  Tests/UI/test_writing_screen.py
```
Expected: 0 violations.

- [ ] **Step 3: Live visual verification (`backlog/docs/lessons-live-verification.md`)**

Launch the app live in a terminal / tmux session at standard desktop (120×40) and wide (211×44) sizes across the default theme plus two additional themes (including one light theme), verifying:
1. `f10` opens Writing cleanly and `MainNavigationBar` displays all destinations without broken wrap/clipping.
2. Quiet mode shows centered prose (82-col measure), zero borders, hidden nav bar, and readable 1-row bottom status strip.
3. `ctrl+b` and `ctrl+shift+f` toggle instantly to Workbench showing Outline rail | Editor | Agent panel with cursor/scroll preserved.
4. `ctrl+g` and `Esc → Space` open a readable bottom-docked Leader Popup with AA contrast.
5. Typing and `ctrl+s` persist to SQLite and survive app restart landing directly back into Quiet mode on the last scene.

- [ ] **Step 4: Close `TASK-21295` notes and commit any verification polish**

Update `backlog/tasks/task-21295 - Writing screen is dead on the live click path - WritingController calls seven methods no backend implements.md` with verification evidence once Task 8 passes, and commit any final polish.
