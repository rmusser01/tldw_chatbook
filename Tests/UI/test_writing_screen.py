import asyncio
import threading
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from textual.widgets import ListView, Static, TextArea, Tree

from Tests.app_module_patches import patch_app_global
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Writing_Interop.server_writing_service import (
    REASON_DIRECT_MANUSCRIPT_SCENE,
    REASON_SCENE_REPARENT,
    REASON_TRASH_RESTORE,
    REASON_VERSION_HISTORY,
)
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService
from tldw_chatbook.UI.Writing_Modules.writing_controller import WritingController
from tldw_chatbook.UI.Screens.writing_screen import WritingScreen
from tldw_chatbook.UI.Writing_Window import WritingWindow


def test_writing_screen_composes_writing_window():
    app = SimpleNamespace(writing_scope_service=object())
    screen = WritingScreen(app)

    widgets = list(screen.compose_content())

    assert len(widgets) == 2  # destination header + writing window
    assert isinstance(widgets[1], WritingWindow)


def test_writing_screen_round_trips_window_state():
    app = SimpleNamespace(writing_scope_service=object())
    screen = WritingScreen(app)
    window = WritingWindow(app)
    window.restore_state({"source": "server"})
    screen.query_one = lambda *_args, **_kwargs: window

    state = screen.save_state()
    screen.restore_state({"source": "local"})

    assert state == {"source": "server"}
    assert window.save_state() == {"source": "local"}


def test_writing_screen_applies_state_restored_before_compose():
    app = SimpleNamespace(writing_scope_service=object())
    screen = WritingScreen(app)

    screen.restore_state({"source": "server"})
    widgets = list(screen.compose_content())

    assert widgets[1].save_state() == {"source": "server"}


class FakeWritingScopeService:
    def __init__(self, *, server_available=True, restricted_server_history=False):
        self.capabilities = WritingScopeService(local_service=None, server_service=None)
        self.restricted_server_history = restricted_server_history
        self.server_available = server_available
        self.calls = []
        self.entities = {
            "project": SimpleNamespace(
                id="local-project",
                title="Local Draft",
                subtitle="A draft",
                author="Ada",
                genre="Speculative",
                status="draft",
                synopsis="Project synopsis",
                target_word_count=90000,
                word_count=1200,
                version=1,
                metadata={"setting": "value"},
            ),
            "manuscript": SimpleNamespace(
                id="manuscript-1",
                project_id="local-project",
                title="Book One",
                status="draft",
                synopsis="Manuscript synopsis",
                word_count=1000,
                sort_order=1,
                version=1,
                metadata={},
            ),
            "chapter": SimpleNamespace(
                id="chapter-1",
                project_id="local-project",
                manuscript_id="manuscript-1",
                title="Chapter One",
                status="draft",
                synopsis="Chapter synopsis",
                word_count=500,
                sort_order=1,
                version=1,
                metadata={},
            ),
            "scene": SimpleNamespace(
                id="scene-1",
                project_id="local-project",
                chapter_id="chapter-1",
                manuscript_id=None,
                title="Opening Scene",
                status="draft",
                synopsis="Scene synopsis",
                content_markdown="Draft A",
                word_count=25,
                sort_order=1,
                version=1,
                metadata={},
            ),
        }
        self.projects = {
            "local": [self.entities["project"]],
            "server": [
                SimpleNamespace(id="server-project", title="Server Draft", version=2)
            ],
        }
        self.structure = {
            "project_id": "local-project",
            "manuscripts": [{
                **vars(self.entities["manuscript"]),
                "chapters": [{**vars(self.entities["chapter"]), "scenes": [vars(self.entities["scene"])]}],
                "scenes": [],
            }],
            "unassigned_chapters": [{
                "id": "chapter-loose", "title": "Loose Chapter", "version": 1,
                "scenes": [{"id": "scene-loose", "title": "Loose Scene", "version": 1}],
            }],
        }
        self.versions = [
            SimpleNamespace(
                source="local",
                id="version-1",
                entity_kind="scene",
                entity_id="scene-1",
                project_id="local-project",
                version_number=1,
                metadata={"title": "Opening Scene"},
                body_markdown="Draft A",
            )
        ]
        self.trash_entries = [
            SimpleNamespace(
                source="local",
                entity_kind="project",
                entity_id="local-project",
                project_id="local-project",
                title="Local Draft",
            ),
            SimpleNamespace(
                source="local",
                entity_kind="manuscript",
                entity_id="manuscript-1",
                project_id="local-project",
                title="Book One",
            ),
            SimpleNamespace(
                source="local",
                entity_kind="chapter",
                entity_id="chapter-1",
                project_id="local-project",
                title="Chapter One",
            ),
            SimpleNamespace(
                source="local",
                entity_kind="scene",
                entity_id="scene-1",
                project_id="local-project",
                title="Opening Scene",
            ),
        ]

    async def list_projects(self, *, mode, **_kwargs):
        self.calls.append(("list_projects", mode))
        if mode == "server" and not self.server_available:
            raise ValueError("Server writing backend is unavailable")
        return list(self.projects[mode])

    async def get_structure(self, *, mode, project_id):
        self.calls.append(("get_structure", mode, project_id))
        if mode == "server" and not self.server_available:
            raise ValueError("Server writing backend is unavailable")
        return self.structure

    async def create_project(self, *, mode, **payload):
        self.calls.append(("create_project", mode, dict(payload)))
        return SimpleNamespace(
            id="server-project-new", title=payload["title"], version=1
        )

    async def create_manuscript(self, *, project_id, mode, **payload):
        self.calls.append(("create_manuscript", mode, project_id, dict(payload)))
        return SimpleNamespace(
            id="part-new", project_id=project_id, title=payload["title"], version=1
        )

    async def create_chapter(self, *, project_id, mode, manuscript_id=None, **payload):
        self.calls.append(
            ("create_chapter", mode, project_id, manuscript_id, dict(payload))
        )
        return SimpleNamespace(
            id="chapter-new",
            project_id=project_id,
            manuscript_id=manuscript_id,
            title=payload["title"],
            version=1,
        )

    async def create_scene(
        self, *, mode, chapter_id=None, manuscript_id=None, **payload
    ):
        self.calls.append(
            ("create_scene", mode, chapter_id, manuscript_id, dict(payload))
        )
        return SimpleNamespace(
            id="scene-new",
            chapter_id=chapter_id,
            manuscript_id=manuscript_id,
            title=payload["title"],
            body_markdown=payload.get("body_markdown", ""),
            version=1,
        )

    async def get_project(self, *, mode, project_id):
        self.calls.append(("get_project", mode, project_id))
        return self.entities["project"]

    async def update_project(
        self, *, mode, project_id, expected_version=None, **payload
    ):
        self.calls.append(
            ("update_project", mode, project_id, dict(payload), expected_version)
        )
        return self.entities["project"]

    async def delete_project(self, *, mode, project_id, expected_version=None):
        self.calls.append(("delete_project", mode, project_id, expected_version))
        return SimpleNamespace(id=project_id, deleted=True)

    async def get_manuscript(self, *, mode, manuscript_id):
        self.calls.append(("get_manuscript", mode, manuscript_id))
        return self.entities["manuscript"]

    async def update_manuscript(
        self, *, mode, manuscript_id, expected_version=None, **payload
    ):
        self.calls.append(
            ("update_manuscript", mode, manuscript_id, dict(payload), expected_version)
        )
        return self.entities["manuscript"]

    async def delete_manuscript(self, *, mode, manuscript_id, expected_version=None):
        self.calls.append(("delete_manuscript", mode, manuscript_id, expected_version))
        return SimpleNamespace(id=manuscript_id, deleted=True)

    async def get_chapter(self, *, mode, chapter_id):
        self.calls.append(("get_chapter", mode, chapter_id))
        return self.entities["chapter"]

    async def update_chapter(
        self, *, mode, chapter_id, expected_version=None, **payload
    ):
        self.calls.append(
            ("update_chapter", mode, chapter_id, dict(payload), expected_version)
        )
        return self.entities["chapter"]

    async def delete_chapter(self, *, mode, chapter_id, expected_version=None):
        self.calls.append(("delete_chapter", mode, chapter_id, expected_version))
        return SimpleNamespace(id=chapter_id, deleted=True)

    async def get_scene(self, *, mode, scene_id):
        self.calls.append(("get_scene", mode, scene_id))
        return self.entities["scene"]

    async def update_scene(self, *, mode, scene_id, expected_version=None, **payload):
        self.calls.append(
            ("update_scene", mode, scene_id, dict(payload), expected_version)
        )
        if "content_markdown" in payload:
            self.entities["scene"].content_markdown = payload["content_markdown"]
        return self.entities["scene"]

    async def delete_scene(self, *, mode, scene_id, expected_version=None):
        self.calls.append(("delete_scene", mode, scene_id, expected_version))
        return SimpleNamespace(id=scene_id, deleted=True)

    async def reorder_entities(self, *, mode, project_id, entity_type, items):
        self.calls.append(
            ("reorder_entities", mode, project_id, entity_type, list(items))
        )
        return True

    async def create_version(self, *, entity_type, entity_id, mode, label=None):
        self.calls.append(("create_version", mode, entity_type, entity_id, label))
        return self.versions[0]

    async def list_versions(self, *, entity_type, entity_id, mode):
        self.calls.append(("list_versions", mode, entity_type, entity_id))
        return list(self.versions)

    async def restore_version(
        self, *, mode, entity_type, entity_id, version_number, expected_version=None
    ):
        self.calls.append(
            (
                "restore_version",
                mode,
                entity_type,
                entity_id,
                version_number,
                expected_version,
            )
        )
        self.entities[entity_type].content_markdown = "Draft A"
        return self.entities[entity_type]

    async def list_trash(self, *, mode, entity_type=None):
        self.calls.append(("list_trash", mode, entity_type))
        return list(self.trash_entries)

    async def restore_trash(
        self, *, mode, entity_type, entity_id, expected_version=None
    ):
        self.calls.append(
            ("restore_trash", mode, entity_type, entity_id, expected_version)
        )
        self.trash_entries = [
            entry for entry in self.trash_entries if entry.entity_id != entity_id
        ]
        return self.entities[entity_type]

    def get_capability(self, **kwargs):
        if self.restricted_server_history and kwargs["mode"] == "server":
            reason = {
                "create_version": REASON_VERSION_HISTORY,
                "restore_deleted": REASON_TRASH_RESTORE,
            }.get(kwargs["action"])
            if reason:
                return SimpleNamespace(supported=False, reason=reason, metadata=kwargs)
        return self.capabilities.get_capability(**kwargs)


def _writing_window(scope=None):
    app = SimpleNamespace(writing_scope_service=scope or FakeWritingScopeService())
    return WritingWindow(app)


@asynccontextmanager
async def _mounted_production_writing_window(scope=None):
    """Mount the production Writing screen inside the full production app."""
    app = _build_test_app()
    app.writing_scope_service = scope or FakeWritingScopeService()
    screen = WritingScreen(app)

    def setting_without_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return default

    with patch_app_global(
        "get_cli_setting",
        side_effect=setting_without_splash,
    ):
        async with app.run_test() as pilot:
            await app.push_screen(screen)
            await pilot.pause()
            yield app, screen.query_one(WritingWindow), pilot


def test_writing_window_defaults_to_local_source():
    window = _writing_window()

    assert window.save_state() == {"source": "local"}
    assert window.current_source == "local"


@pytest.mark.asyncio
async def test_switching_source_reloads_projects_from_selected_source_only():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)

    await window.load_projects("local")
    await window.switch_source("server")

    assert scope.calls == [("list_projects", "local"), ("list_projects", "server")]
    assert window.source_panel.project_titles == ["Server Draft"]
    assert window.source_panel.project_ids == ["server-project"]
    assert window.current_source == "server"


@pytest.mark.asyncio
async def test_missing_server_configuration_shows_unavailable_state_without_local_fallback():
    scope = FakeWritingScopeService(server_available=False)
    window = _writing_window(scope)

    await window.load_projects("local")
    await window.switch_source("server")

    assert scope.calls == [("list_projects", "local"), ("list_projects", "server")]
    assert window.source_panel.project_titles == []
    assert "Server writing backend is unavailable" in window.status_message


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_server_unavailable_state_updates_visible_status():
    scope = FakeWritingScopeService(server_available=False)

    async with _mounted_production_writing_window(scope) as (app, window, _pilot):
        await window.load_projects("local")
        await window.switch_source("server")

        source_status = app.query_one("#writing-source-status", Static)
        window_status = app.query_one("#writing-status", Static)
        project_list = app.query_one("#writing-project-list", ListView)

        assert "Server writing backend is unavailable" in str(source_status.render())
        assert "Server writing backend is unavailable" in str(window_status.render())
        assert len(project_list.children) == 0


@pytest.mark.asyncio
async def test_outline_renders_project_hierarchy_and_unassigned_chapters():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)

    await window.load_project_structure("local-project")

    assert window.outline_tree.labels == [
        "Local Draft",
        "Book One",
        "Chapter One",
        "Opening Scene",
        "Unassigned Chapters",
        "Loose Chapter",
        "Loose Scene",
    ]


def test_selecting_outline_node_loads_detail_panel():
    window = _writing_window()
    node_data = {
        "source": "local",
        "kind": "scene",
        "id": "scene-1",
        "project_id": "project-1",
        "title": "Opening Scene",
        "version": 3,
    }

    window.select_outline_node(node_data)

    assert window.detail_panel.selected_node == node_data
    assert window.detail_panel.title == "Opening Scene"
    assert "scene" in window.detail_panel.detail_text


@pytest.mark.asyncio
async def test_controller_autosaves_scene_body_through_scene_autosave():
    scope = FakeWritingScopeService()
    controller = WritingController(scope)

    await controller.autosave_current(
        "local",
        "scene",
        "scene-1",
        {"body_markdown": "Draft B"},
        expected_version=1,
    )

    assert ("update_scene", "local", "scene-1", {"content_markdown": "Draft B"}, 1) in scope.calls


@pytest.mark.asyncio
async def test_controller_autosaves_container_metadata_without_body_fields():
    scope = FakeWritingScopeService()
    controller = WritingController(scope)

    await controller.autosave_current(
        "local",
        "project",
        "local-project",
        {"title": "Project Revised", "body_markdown": "not allowed"},
        expected_version=1,
    )
    await controller.autosave_current(
        "local",
        "manuscript",
        "manuscript-1",
        {"title": "Book Revised", "body_markdown": "not allowed"},
        expected_version=1,
    )
    await controller.autosave_current(
        "local",
        "chapter",
        "chapter-1",
        {"title": "Chapter Revised", "body_markdown": "not allowed"},
        expected_version=1,
    )

    assert (
        "update_project",
        "local",
        "local-project",
        {"title": "Project Revised"},
        1,
    ) in scope.calls
    assert (
        "update_manuscript",
        "local",
        "manuscript-1",
        {"title": "Book Revised"},
        1,
    ) in scope.calls
    assert (
        "update_chapter",
        "local",
        "chapter-1",
        {"title": "Chapter Revised"},
        1,
    ) in scope.calls


def test_detail_panel_enables_body_editor_only_for_scenes():
    scope = FakeWritingScopeService()
    panel = _writing_window(scope).detail_panel

    panel.load_entity(
        {
            "source": "local",
            "kind": "scene",
            "id": "scene-1",
            "project_id": "local-project",
        },
        scope.entities["scene"],
    )
    assert panel.body_editor_enabled is True
    assert panel.detail_text == "Draft A"

    panel.load_entity(
        {
            "source": "local",
            "kind": "chapter",
            "id": "chapter-1",
            "project_id": "local-project",
        },
        scope.entities["chapter"],
    )
    assert panel.body_editor_enabled is False
    assert "body_markdown" not in panel.detail_text
    assert "Chapter synopsis" in panel.detail_text

    panel.load_entity(
        {
            "source": "local",
            "kind": "manuscript",
            "id": "manuscript-1",
            "project_id": "local-project",
        },
        scope.entities["manuscript"],
    )
    assert panel.body_editor_enabled is False
    assert "body_markdown" not in panel.detail_text
    assert "Manuscript synopsis" in panel.detail_text


def test_detail_panel_local_versions_are_available_only_for_non_project_entities():
    scope = FakeWritingScopeService()
    panel = _writing_window(scope).detail_panel

    for kind in ("manuscript", "chapter", "scene"):
        panel.load_entity(
            {
                "source": "local",
                "kind": kind,
                "id": scope.entities[kind].id,
                "project_id": "local-project",
            },
            scope.entities[kind],
        )
        assert panel.create_version_enabled is True

    panel.load_entity(
        {
            "source": "local",
            "kind": "project",
            "id": "local-project",
            "project_id": "local-project",
        },
        scope.entities["project"],
    )
    assert panel.create_version_enabled is False


def test_detail_panel_version_list_is_read_only():
    scope = FakeWritingScopeService()
    panel = _writing_window(scope).detail_panel

    panel.set_versions(scope.versions)

    assert panel.version_list_read_only is True
    assert panel.version_labels == ["v1"]
    assert "Draft A" in panel.version_preview_text


def test_detail_panel_non_entity_selection_clears_editable_entity_state():
    scope = FakeWritingScopeService()
    panel = _writing_window(scope).detail_panel

    panel.load_entity(
        {
            "source": "local",
            "kind": "scene",
            "id": "scene-1",
            "project_id": "local-project",
        },
        scope.entities["scene"],
    )
    panel.set_versions(scope.versions)
    panel.load_node(
        {
            "source": "local",
            "kind": "unassigned_chapters",
            "id": None,
            "project_id": "local-project",
            "title": "Unassigned Chapters",
        }
    )

    assert panel.entity is None
    assert panel.selected_version_id is None
    assert panel.create_version_enabled is False
    assert panel.current_payload() == {}


@pytest.mark.asyncio
async def test_window_restore_local_version_updates_working_state_and_detail():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)

    await window.load_entity_detail(
        {
            "source": "local",
            "kind": "scene",
            "id": "scene-1",
            "project_id": "local-project",
            "version": 2,
        }
    )
    restored = await window.restore_selected_version("version-1")

    assert restored is scope.entities["scene"]
    assert (
        "restore_version", "local", "scene", "scene-1", 1, 1,
    ) in scope.calls
    assert window.detail_panel.detail_text == "Draft A"


@pytest.mark.asyncio
async def test_window_local_trash_can_restore_deleted_entities():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)

    entries = await window.load_trash("local-project")
    for entry in list(entries):
        await window.restore_trash_entry(entry)

    assert ("restore_trash", "local", "project", "local-project", None) in scope.calls
    assert ("restore_trash", "local", "manuscript", "manuscript-1", None) in scope.calls
    assert ("restore_trash", "local", "chapter", "chapter-1", None) in scope.calls
    assert ("restore_trash", "local", "scene", "scene-1", None) in scope.calls
    assert window.detail_panel.trash_entries == []


@pytest.mark.asyncio
async def test_server_project_create_update_delete_routes_scope_methods():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)
    window.current_source = "server"

    await window.create_project({"title": "Server Project"})
    await window.load_entity_detail(
        {
            "source": "server",
            "kind": "project",
            "id": "local-project",
            "project_id": "local-project",
        }
    )
    update_payload = window.detail_panel.current_payload()
    await window.autosave_selected_entity()
    await window.delete_selected_entity()

    assert ("create_project", "server", {"title": "Server Project"}) in scope.calls
    assert (
        "update_project",
        "server",
        "local-project",
        update_payload,
        1,
    ) in scope.calls
    assert ("delete_project", "server", "local-project", 1) in scope.calls


@pytest.mark.asyncio
async def test_server_child_create_and_chapter_assignment_route_through_scope_methods():
    scope = FakeWritingScopeService()
    controller = WritingController(scope)

    await controller.create_child(
        "server",
        {"kind": "project", "id": "local-project"},
        {"title": "Part Two"},
    )
    await controller.create_child(
        "server",
        {"kind": "manuscript", "id": "part-1", "project_id": "local-project"},
        {"title": "Server Chapter"},
    )
    await controller.create_child(
        "server",
        {"kind": "unassigned_chapters", "project_id": "local-project"},
        {"title": "Loose Server Chapter"},
    )
    await controller.assign_chapter(
        "server",
        "chapter-1",
        manuscript_id=None,
        expected_version=5,
        sort_order=10,
    )

    assert (
        "create_manuscript",
        "server",
        "local-project",
        {"title": "Part Two"},
    ) in scope.calls
    assert (
        "create_chapter",
        "server",
        "local-project",
        "part-1",
        {"title": "Server Chapter"},
    ) in scope.calls
    assert (
        "create_chapter",
        "server",
        "local-project",
        None,
        {"title": "Loose Server Chapter"},
    ) in scope.calls
    assert ("update_chapter", "server", "chapter-1", {"manuscript_id": None, "sort_order": 10}, 5) in scope.calls


def test_server_action_states_expose_unsupported_reason_codes():
    scope = FakeWritingScopeService()
    window = _writing_window(scope)
    window.current_source = "server"

    direct_scene = window.get_action_state("create", "scene", parent_kind="manuscript")
    version = window.get_action_state("create_version", "scene")
    trash = window.get_action_state("restore_deleted", "scene")
    reparent = window.get_action_state("reparent", "scene")

    assert direct_scene.supported is False
    assert direct_scene.reason == REASON_DIRECT_MANUSCRIPT_SCENE
    assert version.supported is True
    assert trash.supported is True
    assert reparent.supported is False
    assert reparent.reason == REASON_SCENE_REPARENT


@pytest.mark.asyncio
async def test_server_scene_create_is_enabled_only_under_chapter():
    scope = FakeWritingScopeService()
    controller = WritingController(scope)

    await controller.create_child(
        "server",
        {"kind": "chapter", "id": "chapter-1", "project_id": "local-project"},
        {"title": "Server Scene", "body_markdown": "Draft"},
    )

    assert (
        "create_scene",
        "server",
        "chapter-1",
        None,
        {"title": "Server Scene", "content_markdown": "Draft"},
    ) in scope.calls


@pytest.mark.asyncio
async def test_restricted_server_versions_and_trash_are_disabled_with_visible_reasons():
    scope = FakeWritingScopeService(restricted_server_history=True)
    window = _writing_window(scope)
    window.current_source = "server"

    await window.load_entity_detail(
        {
            "source": "server",
            "kind": "scene",
            "id": "scene-1",
            "project_id": "local-project",
        }
    )
    trash_entries = await window.load_trash("local-project")

    assert window.detail_panel.create_version_enabled is False
    assert (
        window.detail_panel.unsupported_reasons["create_version"]
        == REASON_VERSION_HISTORY
    )
    assert trash_entries == []
    assert (
        window.detail_panel.unsupported_reasons["restore_deleted"]
        == REASON_TRASH_RESTORE
    )
    assert REASON_TRASH_RESTORE in window.status_message


@pytest.mark.asyncio
async def test_restricted_server_version_reason_survives_autosave_refresh():
    scope = FakeWritingScopeService(restricted_server_history=True)
    window = _writing_window(scope)
    window.current_source = "server"

    await window.load_entity_detail(
        {
            "source": "server",
            "kind": "scene",
            "id": "scene-1",
            "project_id": "local-project",
        }
    )
    await window.autosave_selected_entity()

    assert (
        window.detail_panel.unsupported_reasons["create_version"]
        == REASON_VERSION_HISTORY
    )


@pytest.mark.asyncio
async def test_controller_reorder_move_and_search_are_source_specific():
    scope = FakeWritingScopeService()
    controller = WritingController(scope)

    await controller.reorder_items(
        "local",
        "local-project",
        "scenes",
        [{"id": "scene-1", "sort_order": 2, "version": 1}],
    )
    await controller.move_scene(
        "local",
        "scene-1",
        manuscript_id="manuscript-1",
        chapter_id=None,
        expected_version=1,
        sort_order=3,
    )
    for source in ("local", "server"):
        search = controller.get_capability(source, action="search_project", entity_kind="project")
        assert not search.supported
        assert "Project-wide" in search.reason

    assert (
        "reorder_entities",
        "local",
        "local-project",
        "scenes",
        [{"id": "scene-1", "sort_order": 2, "version": 1}],
    ) in scope.calls
    assert ("update_scene", "local", "scene-1",
            {"manuscript_id": "manuscript-1", "chapter_id": None, "sort_order": 3}, 1) in scope.calls


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_project_list_renders_and_selects_project():
    scope = FakeWritingScopeService()

    async with _mounted_production_writing_window(scope) as (app, window, _pilot):
        await window.load_projects("local")
        project_list = app.query_one("#writing-project-list", ListView)

        assert len(project_list.children) == 1
        assert getattr(project_list.children[0], "project_id") == "local-project"

        await window._handle_project_selected(
            SimpleNamespace(item=project_list.children[0])
        )

    assert ("get_structure", "local", "local-project") in scope.calls
    assert window.outline_tree.labels[0] == "Local Draft"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounted_outline_tree_renders_and_selects_nodes():
    async with _mounted_production_writing_window() as (app, window, _pilot):
        await window.load_project_structure("local-project")
        tree = app.query_one("#writing-outline-tree", Tree)

        assert len(tree.root.children) == 2
        scene_node = tree.root.children[0].children[0].children[0]
        assert scene_node.data["kind"] == "scene"

        await window._handle_outline_node_selected(SimpleNamespace(node=scene_node))
        detail_title = app.query_one("#writing-detail-title", Static)
        detail_editor = app.query_one("#writing-detail-editor", TextArea)

    assert window.detail_panel.title == "Opening Scene"
    assert "Opening Scene" in str(detail_title.render())
    assert detail_editor.text == "Draft A"
    assert detail_editor.read_only is False


# --- TASK-21125: the controller never calls a sync backend on the loop -----


@pytest.mark.asyncio
async def test_controller_runs_sync_service_calls_off_the_event_loop():
    loop_thread = threading.current_thread().name
    observed: list[str] = []

    class _SyncScopeService:
        def list_projects(self, *, mode=None, **_kwargs):
            observed.append(threading.current_thread().name)
            return [{"id": "local-project", "title": "Novel"}]

        def get_project(self, *, project_id, mode=None):
            observed.append(threading.current_thread().name)
            return {"id": project_id, "title": "Novel", "version": 1}

        def update_project(self, *, project_id, expected_version, mode=None, **payload):
            observed.append(threading.current_thread().name)
            return {"id": project_id, **dict(payload), "version": 2}

    controller = WritingController(_SyncScopeService())

    await controller.load_projects("local")
    await controller.load_entity_detail("local", "project", "local-project")
    await controller.autosave_current(
        "local", "project", "local-project", {"title": "Novel"}, 1
    )

    assert len(observed) == 3
    assert loop_thread not in observed


@pytest.mark.asyncio
async def test_controller_awaits_async_service_calls_without_a_thread_hop():
    loop_thread = threading.current_thread().name
    observed: list[str] = []

    class _AsyncScopeService:
        async def list_projects(self, *, mode=None, **_kwargs):
            observed.append(threading.current_thread().name)
            return []

    controller = WritingController(_AsyncScopeService())

    await controller.load_projects("local")

    assert observed == [loop_thread]


# --- TASK-21125: shutdown seam and first-use error surface -----------------


@pytest.mark.asyncio
async def test_app_unmount_closes_the_local_writing_service_by_peeking_the_slot():
    """Shutdown releases held connections without constructing a service."""
    import inspect
    import types

    from tldw_chatbook.app import TldwCli

    unmount = inspect.getsource(TldwCli.on_unmount)
    assert "await self._close_local_writing_service()" in unmount, unmount

    closer = inspect.getsource(TldwCli._close_local_writing_service)
    assert 'getattr(self, "local_writing_service", None)' in closer, closer

    app = object.__new__(TldwCli)
    logged = []
    app.loguru_logger = types.SimpleNamespace(error=logged.append)

    # Never wired: nothing to close, and nothing gets constructed.
    await app._close_local_writing_service()
    assert not hasattr(app, "local_writing_service")

    # Wiring failed (the except branch in _wire_writing_services).
    app.local_writing_service = None
    await app._close_local_writing_service()

    closed = []
    app.local_writing_service = types.SimpleNamespace(
        close=lambda: closed.append(threading.current_thread().name)
    )
    await app._close_local_writing_service()
    assert closed and closed[0] != threading.current_thread().name, (
        "close() ran on the event loop thread"
    )
    assert logged == []

    def _boom():
        raise RuntimeError("close failed")

    app.local_writing_service = types.SimpleNamespace(close=_boom)
    await app._close_local_writing_service()
    assert len(logged) == 1
    assert "RuntimeError" in logged[0]
    assert "close failed" not in logged[0]


@pytest.mark.asyncio
async def test_unopenable_writing_database_degrades_to_a_status_message(tmp_path):
    """A broken writing DB must not crash compose/mount (TASK-21105 caution).

    Holding the connection changes only WHERE the connection is cached, not
    when it is opened: the first failure still surfaces inside the operation
    the user triggered, where WritingWindow already turns it into a status
    message.
    """
    from tldw_chatbook.Writing_Interop.local_writing_service import (
        LocalWritingService,
    )
    from tldw_chatbook.Writing_Interop.writing_scope_service import (
        WritingScopeService,
    )

    db_path = tmp_path / "writing.db"
    db_path.write_bytes(b"this is not a sqlite database" * 64)
    db_path.chmod(0o600)

    service = LocalWritingService(db_path)
    scope = WritingScopeService(local_service=service, server_service=None)
    screen = WritingScreen(SimpleNamespace(writing_scope_service=scope))

    # Construction and compose must stay clean of the failure.
    widgets = list(screen.compose_content())
    window = widgets[1]

    try:
        projects = await window.load_projects("local")

        assert projects == []
        assert window.status_message
        # Still degrading (not latched into a crash) on the second attempt.
        assert await window.load_projects("local") == []
    finally:
        service.close()


@pytest.mark.asyncio
async def test_app_unmount_close_never_freezes_the_loop_or_breaks_an_autosave(
    tmp_path,
):
    """MAJOR-3 regression: the settle wait must not run on the event loop.

    Before the fix, ``on_unmount`` called ``close()`` inline: the loop froze for
    the whole 5 s settle timeout (a 50 ms ticker fired zero times), and the
    operation it was waiting for then hit a closed connection and surfaced as
    ``Task exception was never retrieved``.
    """
    import types

    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Writing_Interop.local_writing_service import (
        LocalWritingService,
    )

    service = LocalWritingService(tmp_path / "writing.db")
    project = service.create_project(title="Novel")

    entered = threading.Event()
    release = threading.Event()
    failures: list[BaseException] = []

    def _park_then_write():
        try:
            with service._transaction() as conn:
                entered.set()
                assert release.wait(10)
                conn.execute(
                    "UPDATE writing_projects SET synopsis = 'in flight' WHERE id = ?",
                    (project["id"],),
                )
        except BaseException as exc:  # pragma: no cover - failure path
            failures.append(exc)

    worker = threading.Thread(target=_park_then_write)
    worker.start()
    assert entered.wait(10), "the parked transaction never started"

    ticks = 0

    async def _ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    unhandled: list[dict] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    app = object.__new__(TldwCli)
    app.loguru_logger = types.SimpleNamespace(error=lambda *_a, **_k: None)
    app.local_writing_service = service

    ticker = asyncio.create_task(_ticker())
    try:
        releaser = threading.Timer(0.3, release.set)
        releaser.start()
        started = time.perf_counter()
        await app._close_local_writing_service()
        waited = time.perf_counter() - started
        releaser.join(10)
        worker.join(10)
        await asyncio.sleep(0.05)
    finally:
        ticker.cancel()
        loop.set_exception_handler(previous_handler)

    assert not failures, f"the in-flight operation was broken by close(): {failures}"
    assert waited >= 0.25, "close() did not wait for the in-flight operation"
    # The loop kept running while close() waited.
    assert ticks >= 3, f"the event loop was frozen during close() ({ticks} ticks)"
    assert not unhandled, f"an exception escaped to the loop: {unhandled}"
    assert service.get_project(project["id"])["synopsis"] == "in flight"
    service.close()


@pytest.mark.asyncio
async def test_close_leaves_a_wedged_operations_connection_open(tmp_path, monkeypatch):
    """A settle timeout must not hand a live operation a closed database.

    Review finding: closing anyway produced the 21101 signature
    (``ProgrammingError: Cannot operate on a closed database``) inside the
    wedged operation. The busy thread now keeps its connection.
    """
    from tldw_chatbook.Writing_Interop import local_writing_service
    from tldw_chatbook.Writing_Interop.local_writing_service import (
        LocalWritingService,
    )

    monkeypatch.setattr(local_writing_service, "_LIFECYCLE_SETTLE_TIMEOUT", 0.2)

    service = LocalWritingService(tmp_path / "writing.db")
    project = service.create_project(title="Novel")

    entered = threading.Event()
    release = threading.Event()
    failures: list[BaseException] = []

    def _wedged():
        try:
            with service._transaction() as conn:
                entered.set()
                assert release.wait(10)
                conn.execute(
                    "UPDATE writing_projects SET synopsis = 'survived' WHERE id = ?",
                    (project["id"],),
                )
        except BaseException as exc:  # pragma: no cover - failure path
            failures.append(exc)

    worker = threading.Thread(target=_wedged)
    worker.start()
    assert entered.wait(10)

    # close() gives up waiting well before the operation finishes.
    await asyncio.to_thread(service.close)
    release.set()
    worker.join(10)

    assert not failures, f"the wedged operation hit a closed connection: {failures}"
    assert service.get_project(project["id"])["synopsis"] == "survived"
    service.close()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_live_writing_sidebar_opens_real_sqlite_outline_and_edits_scene(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
    from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService

    owner = LocalWritingService(tmp_path / "writing.sqlite")
    service = WritingScopeService(local_service=owner, server_service=None)
    project = await service.create_project(mode="local", title="New manuscript")
    manuscript = await service.create_manuscript(
        mode="local", project_id=project["id"], title="Part one"
    )
    chapter = await service.create_chapter(
        mode="local",
        project_id=project["id"],
        manuscript_id=manuscript["id"],
        title="Chapter one",
    )
    scene = await service.create_scene(
        mode="local",
        chapter_id=chapter["id"],
        title="Opening",
        content_markdown="Original draft",
    )
    try:
        async with _mounted_production_writing_window(service) as (app, window, pilot):
            await window.load_projects("local")
            projects = app.query_one("#writing-project-list", ListView)
            projects.index = 0
            projects.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert window.outline_tree.labels == [
                "New manuscript",
                "Part one",
                "Chapter one",
                "Opening",
            ]
            tree = app.query_one("#writing-outline-tree", Tree)
            node = tree.root.children[0].children[0].children[0]
            assert node.data["id"] == scene["id"]
            await window._handle_outline_node_selected(SimpleNamespace(node=node))
            editor = app.query_one("#writing-detail-editor", TextArea)
            assert editor.text == "Original draft"
            editor.text = "Revised draft"
            await window.autosave_selected_entity()
            saved = await service.get_scene(mode="local", scene_id=scene["id"])
            assert saved["content_markdown"] == "Revised draft"
            version = await window.create_new_version()
            editor.text = "Later edit"
            await window.autosave_selected_entity()
            restored = await window.restore_selected_version(version["id"])
            assert restored["content_markdown"] == "Revised draft"
            moved = await window.controller.move_scene(
                "local",
                scene["id"],
                chapter_id=None,
                manuscript_id=manuscript["id"],
                expected_version=restored["version"],
            )
            assert (moved["chapter_id"], moved["manuscript_id"]) == (
                None,
                manuscript["id"],
            )
            other = await service.create_project(mode="local", title="Another project")
            outside = await service.create_manuscript(
                mode="local", project_id=other["id"], title="Other part"
            )
            assigned = await window.controller.assign_chapter(
                "local",
                chapter["id"],
                manuscript_id=None,
                expected_version=chapter["version"],
            )
            assert assigned["manuscript_id"] is None
            assert await window.controller.reorder_items(
                "local",
                project["id"],
                "chapters",
                [
                    {
                        "id": chapter["id"],
                        "version": assigned["version"],
                        "sort_order": 2,
                    }
                ],
            )
            with pytest.raises(ValueError, match="does not belong"):
                await window.controller.assign_chapter(
                    "local",
                    chapter["id"],
                    manuscript_id=outside["id"],
                    expected_version=None,
                )
            with pytest.raises(ValueError, match="does not belong"):
                await window.controller.move_scene(
                    "local",
                    scene["id"],
                    chapter_id=None,
                    manuscript_id=outside["id"],
                    expected_version=moved["version"],
                )
            assert (await service.get_scene(mode="local", scene_id=scene["id"]))[
                "manuscript_id"
            ] == manuscript["id"]
            assert await window.controller.delete_current(
                "local", "scene", scene["id"], moved["version"]
            )
            trashed = await window.load_trash(project["id"])
            assert [entry["entity_id"] for entry in trashed] == [scene["id"]]
            assert (await window.restore_trash_entry(trashed[0]))["id"] == scene["id"]
            original = service.get_structure

            async def unavailable(**kwargs):
                raise RuntimeError("Writing storage is unavailable")

            monkeypatch.setattr(service, "get_structure", unavailable)
            projects.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert "retry" in window.status_message
            assert window.current_project_id is None
            monkeypatch.setattr(service, "get_structure", original)
            await window.load_project_structure(project["id"])
            assert window.current_project_id == project["id"]
    finally:
        owner.close()
