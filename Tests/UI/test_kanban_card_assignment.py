"""TASK-43782: Kanban card editing and persona/workspace assignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from textual.widgets import Input, Select, TextArea

from tldw_chatbook.Character_Chat.local_character_persona_service import (
    LocalCharacterPersonaService,
)
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.UI.Kanban.board_models import (
    BoardSnapshot,
    CardView,
    FilterState,
    card_view,
    filter_snapshot,
    parse_metadata,
)
from tldw_chatbook.UI.Kanban.board_widgets import _card_text, _inspector_text
from tldw_chatbook.UI.Kanban.kanban_board_screen import KanbanBoardScreen, NewCardModal
from tldw_chatbook.UI.Kanban.kanban_card_editor import (
    EditCardModal,
    merge_assignment,
    persona_options,
    workspace_options,
)
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

from Tests.Kanban.test_kanban_board import ConsolidatedCSSApp
from Tests.UI.test_schedules_ux_fixes import _FORBIDDEN_KEYS
from Tests.private_profile import private_profile_test


def test_assignment_renders_on_the_card_and_in_the_inspector() -> None:
    assigned = CardView(id=1, list_id=10, title="Fix parser", status="To Do",
                        assigned_persona_id="p1", assigned_persona_name="Coding Sensei",
                        assigned_workspace_id="ws1", assigned_workspace_name="Core Repo")
    plain = CardView(id=2, list_id=10, title="Write notes", status="To Do")

    assert _card_text(assigned) == "#1\nFix parser\n@Coding Sensei"
    assert "@Coding Sensei" not in _card_text(plain)
    inspector = _inspector_text(assigned)
    assert "Assignee: Coding Sensei" in inspector
    assert "Workspace: Core Repo" in inspector
    assert "Assignee" not in _inspector_text(plain)


def test_the_board_filter_matches_persona_and_workspace_names() -> None:
    sensei = CardView(id=1, list_id=10, title="Fix parser", status="To Do",
                      assigned_persona_name="Coding Sensei", assigned_workspace_name="Core Repo")
    other = CardView(id=2, list_id=10, title="Write notes", status="To Do", assigned_persona_name="Ada")
    board = BoardSnapshot(board_id=1, board_name="Personal", statuses=("To Do",),
                          columns={"To Do": (sensei, other)}, list_ids={"To Do": 10})

    assert [c.id for c in filter_snapshot(board, FilterState(text="sensei")).columns["To Do"]] == [1]
    assert [c.id for c in filter_snapshot(board, FilterState(text="core repo")).columns["To Do"]] == [1]
    assert [c.id for c in filter_snapshot(board, FilterState(text="ada")).columns["To Do"]] == [2]
    assert [c.id for c in filter_snapshot(board, FilterState(text="")).columns["To Do"]] == [1, 2]


def test_merge_assignment_sets_and_clears_only_its_own_keys() -> None:
    original = {"linked_run_id": "run-9", "assigned_persona_id": "old", "assigned_persona_name": "Old"}

    assigned = merge_assignment(original, persona=("p1", "Coding Sensei"), workspace=("ws1", "Core Repo"))
    assert assigned == {
        "linked_run_id": "run-9",
        "assigned_persona_id": "p1",
        "assigned_persona_name": "Coding Sensei",
        "assigned_workspace_id": "ws1",
        "assigned_workspace_name": "Core Repo",
    }
    assert original["assigned_persona_id"] == "old"  # the input dict is not mutated

    cleared = merge_assignment(assigned, persona=None, workspace=None)
    assert cleared == {"linked_run_id": "run-9"}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"a": 1}, {"a": 1}),
        ('{"a": 1}', {"a": 1}),
        ("", {}),
        (None, {}),
        ("not json", {}),
        ("[1, 2]", {}),
    ],
)
def test_parse_metadata_accepts_every_shape_the_store_may_return(raw: Any, expected: dict) -> None:
    assert parse_metadata(raw) == expected


def test_card_view_reads_the_assignment_out_of_a_store_row() -> None:
    row = {"id": 7, "list_id": 3, "title": "Fix", "priority": "high", "version": 4,
           "metadata": {"assigned_persona_id": "p1", "assigned_persona_name": "Coding Sensei"}}
    view = card_view(row, status="Doing", list_id=99)
    assert (view.id, view.list_id, view.status) == (7, 3, "Doing")
    assert (view.assigned_persona_id, view.assigned_persona_name) == ("p1", "Coding Sensei")
    assert view.version == 4
    assert card_view({"id": 8, "title": "Plain"}, status="To Do", list_id=10).assigned_persona_id is None


def test_options_come_from_the_real_persona_and_workspace_stores(tmp_path: Path) -> None:
    personas = LocalCharacterPersonaService(None, persona_store_path=tmp_path / "personas.json")
    personas.create_persona_profile({"name": "Coding Sensei", "system_prompt": "Pragmatic engineer."})
    personas.create_persona_profile({"name": "Ada", "system_prompt": "Reviewer."})
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "ws.sqlite", client_id="t"))
    registry.create_workspace(workspace_id="ws-core", name="Core Repo")
    registry.create_workspace(workspace_id="ws-old", name="Archived Repo")
    registry.archive_workspace("ws-old")

    persona_rows = persona_options(personas)
    assert [label for label, _ in persona_rows] == ["Ada", "Coding Sensei"]  # newest first
    assert all(value.startswith("local-persona-") for _, value in persona_rows)

    assert workspace_options(registry) == [("Core Repo", "ws-core")]  # archived ones are left out
    assert persona_options(None) == [] and workspace_options(None) == []


class _BoardApp(ConsolidatedCSSApp[None]):
    """The real board screen pushed over a default screen, with real stores."""

    def __init__(self, store: Any, personas: Any, registry: Any) -> None:
        super().__init__()
        self.store, self.personas, self.registry = store, personas, registry
        self.messages: list[tuple[str, str]] = []

    def notify(self, message, **kwargs):  # type: ignore[override]
        self.messages.append((str(kwargs.get("severity", "information")), str(message)))
        return None

    def on_mount(self) -> None:
        class AppInstance:
            local_kanban_service = self.store
            local_character_persona_service = self.personas
            workspace_registry_service = self.registry

        self.board = KanbanBoardScreen(AppInstance())  # type: ignore[arg-type]
        self.push_screen(self.board)


@private_profile_test
async def test_editing_a_card_from_the_board_assigns_a_persona_and_persists_it(request) -> None:
    tmp_path: Path = request.node.funcargs["tmp_path"]  # type: ignore[attr-defined]
    store = LocalKanbanService(db_path=tmp_path / "kanban.db")

    async def seed() -> dict[str, int]:
        board = int((await store.create_board({"name": "Personal", "client_id": "b"}))["id"])
        todo = int((await store.create_list(board, {"name": "To Do", "client_id": "l"}))["id"])
        card = int((await store.create_card(todo, {"title": "Fix parser", "client_id": "c",
                                                    "metadata": {"linked_run_id": "run-9"}}))["id"])
        return {"board": board, "todo": todo, "card": card}

    ids = await seed()
    personas = LocalCharacterPersonaService(None, persona_store_path=tmp_path / "personas.json")
    persona_id = personas.create_persona_profile({"name": "Coding Sensei", "system_prompt": "P."})["id"]
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "ws.sqlite", client_id="t"))
    registry.create_workspace(workspace_id="ws-core", name="Core Repo")

    app = _BoardApp(store, personas, registry)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.3)
        board = app.board
        loaded = next(iter(board.snapshot.columns["To Do"]))
        assert loaded.metadata == {"linked_run_id": "run-9"} and loaded.assigned_persona_id is None

        await pilot.press("e")
        await pilot.pause(0.3)
        modal = app.screen
        assert isinstance(modal, EditCardModal)

        modal.query_one("#kanban-edit-card-description", TextArea).text = "Handle empty lines."
        modal.query_one("#kanban-edit-card-priority", Select).value = "high"
        modal.query_one("#kanban-edit-card-persona", Select).value = persona_id
        modal.query_one("#kanban-edit-card-workspace", Select).value = "ws-core"
        await pilot.click("#kanban-edit-card-save")
        await pilot.pause(0.6)

        assert app.screen is board
        card = await store.get_card(ids["card"])
        assert card["description"] == "Handle empty lines."
        assert card["priority"] == "high"
        # The assignment landed and the unrelated metadata key survived.
        assert card["metadata"]["assigned_persona_id"] == persona_id
        assert card["metadata"]["assigned_persona_name"] == "Coding Sensei"
        assert card["metadata"]["assigned_workspace_id"] == "ws-core"
        assert card["metadata"]["linked_run_id"] == "run-9"

        # The board reloaded and shows the assignment on the card.
        shown = next(iter(board.snapshot.columns["To Do"]))
        assert shown.assigned_persona_name == "Coding Sensei"
        assert "@Coding Sensei" in board.query_one(f"#kanban-card-{ids['card']}").renderable
        assert not [m for m in app.messages if m[0] == "error"], app.messages


@private_profile_test
async def test_a_stale_edit_is_refused_and_reported_not_silently_applied(request) -> None:
    tmp_path: Path = request.node.funcargs["tmp_path"]  # type: ignore[attr-defined]
    store = LocalKanbanService(db_path=tmp_path / "kanban.db")

    async def seed() -> int:
        board = int((await store.create_board({"name": "Personal", "client_id": "b"}))["id"])
        todo = int((await store.create_list(board, {"name": "To Do", "client_id": "l"}))["id"])
        return int((await store.create_card(todo, {"title": "Fix parser", "client_id": "c"}))["id"])

    card_id = await seed()

    app = _BoardApp(store, None, None)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.3)
        board = app.board
        await pilot.press("e")
        await pilot.pause(0.3)
        assert isinstance(app.screen, EditCardModal)

        # ctrl+s must save even while a text field has focus -- the focused
        # widget gets first refusal on keys, which is why the binding is priority.
        app.screen.query_one("#kanban-edit-card-title", Input).focus()
        app.screen.query_one("#kanban-edit-card-title", Input).value = "Renamed by key"
        await pilot.pause(0.1)
        await pilot.press("ctrl+s")
        await pilot.pause(0.6)
        assert (await store.get_card(card_id))["title"] == "Renamed by key"
        assert app.screen is board

        # Reopen the dialog; this time someone else changes the card while it
        # is open (an agent, in TASK-43783's flow; here, directly).
        await pilot.press("e")
        await pilot.pause(0.3)
        assert isinstance(app.screen, EditCardModal)
        await store.update_card(card_id, {"title": "Changed elsewhere"})
        version_now = int((await store.get_card(card_id))["version"])
        app.screen.query_one("#kanban-edit-card-title", Input).value = "My edit"
        await pilot.click("#kanban-edit-card-save")
        await pilot.pause(0.6)

        card = await store.get_card(card_id)
        assert card["title"] == "Changed elsewhere"  # the other change was not overwritten
        assert int(card["version"]) == version_now
        errors = [m for m in app.messages if m[0] == "error"]
        assert errors and "failed" in errors[0][1].lower(), app.messages


def test_board_bindings_follow_the_keybinding_conventions() -> None:
    """ADR-299, statically: no terminal-convention or app-global key on the board."""
    bound = {binding.key for binding in KanbanBoardScreen.BINDINGS}
    assert bound.isdisjoint(_FORBIDDEN_KEYS), bound & _FORBIDDEN_KEYS
    # Every advertised binding has a real action (no stubs that only toast).
    for binding in KanbanBoardScreen.BINDINGS:
        assert hasattr(KanbanBoardScreen, f"action_{binding.action}"), binding
    assert "e" in bound  # edit is advertised, and so is in the footer hints
    assert {b.key for b in KanbanBoardScreen.BINDINGS if b.show} >= {"H", "L", "enter", "n", "e", "r"}


def test_card_editor_saves_with_ctrl_s_like_every_editor() -> None:
    """ADR-299's 2026-10-03 refinement: an editing form binds ctrl+s to its Save."""
    editor = {binding.key: binding for binding in EditCardModal.BINDINGS}
    assert editor["ctrl+s"].action == "save" and hasattr(EditCardModal, "action_save")
    assert editor["ctrl+s"].priority, "it must win over the focused TextArea/Input"
    assert set(editor) == {"escape", "ctrl+s"}, set(editor)
    # The board's other dialog is a single Input, not an editing form: Enter adds.
    assert {binding.key for binding in NewCardModal.BINDINGS} == {"escape", "enter"}
