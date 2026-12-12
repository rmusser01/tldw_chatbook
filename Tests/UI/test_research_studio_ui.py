"""Native Research Studio drafts and mounted owner interactions."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Select, Static, TextArea

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingScopeService
from tldw_chatbook.Research_Workspace import (
    LocalResearchWorkspaceAdapter,
    QualifiedWorkspaceRef,
    ResearchWorkspaceController,
    WorkspaceDataSource,
)
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.fixture
def studio(tmp_path):
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    media = MediaDatabase(":memory:", client_id="reader")
    owner = LocalResearchWorkspaceAdapter(
        registry,
        media_scope_service=MediaReadingScopeService(
            LocalMediaReadingService(media), None
        ),
    )
    registry.create_workspace(workspace_id="a", name="Field work")
    registry.create_workspace(workspace_id="b", name="Notebook [/b]")
    ref = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "a")
    controller = ResearchWorkspaceController({WorkspaceDataSource.LOCAL: owner})
    controller.select_workspace(ref)

    def attach(title, body):
        item_id, _, _ = media.add_media_with_keywords(
            title=title, media_type="document", content=body
        )
        return registry.link_membership("a", item_type="media", item_id=str(item_id))

    try:
        yield SimpleNamespace(
            registry=registry,
            media=media,
            owner=owner,
            ref=ref,
            controller=controller,
            attach=attach,
        )
    finally:
        media.close()
        registry.db.close()


@pytest.mark.parametrize("kind", ["summary", "report", "flashcards", "quiz"])
async def test_draft_uses_only_selected_ready_local_sources(studio, kind):
    from tldw_chatbook.Research_Workspace.studio_drafts import generate_studio_draft

    kept = studio.attach("Volcanoes", "Crystalline obsidian forms in volcanic flows.")
    studio.attach("Botany", "Wildflowers bloom each year.")
    trashed = studio.attach("Wildlife", "Albatrosses travel great distances.")
    assert studio.media.mark_as_trash(int(trashed.item_id))
    await studio.owner.set_selected_scope(studio.ref, (kept.item_id, trashed.item_id))
    draft = await generate_studio_draft(studio.controller, kind)
    assert draft["source_ids"] == (kept.membership_id,)
    assert draft["metadata"]["sourceDetails"][0]["title"] == "Volcanoes"
    assert draft["artifact_type"] == kind
    assert "obsidian" in draft["content"]
    assert "Wildflowers" not in str(draft)
    assert "Albatrosses" not in str(draft)
    if kind == "quiz":
        question = draft["data"]["questions"][0]
        assert question["sourceMediaId"] == int(kept.item_id)
        assert question["answer"] in question["options"]
        assert len(set(question["options"])) >= 2
        assert question["answer"] in draft["content"]
    elif kind == "flashcards":
        card = draft["data"]["flashcards"][0]
        assert card["front"] in draft["content"]
        assert card["back"] in draft["content"]
    elif kind == "report":
        assert "## " in draft["content"] and "Volcanoes" in draft["content"]


async def test_draft_refuses_empty_selection_and_never_uses_remote_sources(studio):
    from tldw_chatbook.Research_Workspace.studio_drafts import generate_studio_draft

    studio.attach("Field", "An observational study of trees.")
    await studio.owner.set_selected_scope(studio.ref, ())
    with pytest.raises(ValueError):
        await generate_studio_draft(studio.controller, "summary")
    studio.controller.select_workspace(
        QualifiedWorkspaceRef(WorkspaceDataSource.SERVER, "a", server_profile_id="home")
    )
    with pytest.raises(ValueError):
        await generate_studio_draft(studio.controller, "summary")


async def test_comparison_needs_multiple_sources_and_keeps_workspace_order(studio):
    from tldw_chatbook.Research_Workspace.studio_drafts import generate_studio_draft

    first = studio.attach("May", "Seeds sprouted in early May.")
    with pytest.raises(ValueError):
        await generate_studio_draft(studio.controller, "compare_sources")
    second = studio.attach("June", "Plants flowered in early June.")
    draft = await generate_studio_draft(studio.controller, "compare_sources")
    assert draft["source_ids"] == (first.membership_id, second.membership_id)
    assert draft["content"].index("sprouted") < draft["content"].index("flowered")


class StudioApp(ConsolidatedCSSApp):
    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, studio):
        from tldw_chatbook.UI.Screens.research_workspace_screen import (
            ResearchWorkspaceScreen,
        )

        super().__init__()
        self.workspace_registry_service = studio.registry
        self.workspace = ResearchWorkspaceScreen(self, controller=studio.controller)

    async def on_mount(self):
        await self.push_screen(self.workspace)


async def wait_for(pilot, condition):
    async with asyncio.timeout(8):
        while not condition():
            await pilot.pause(0.02)
    await pilot.pause()


async def press(pilot, selector):
    app = pilot.app
    await wait_for(
        pilot,
        lambda: any(
            button.is_mounted
            and button.region.area > 0
            and not button.disabled
            and not button.has_class("-active")
            for button in app.screen.query(selector)
        ),
    )
    button = app.screen.query_one(selector, Button)
    button.focus()
    await pilot.pause()

    # A compact pane can be mounted before the compositor lays it out.
    # Wait for the focused control to scroll into view before testing the click.
    def fully_visible():
        if not button.region.area:
            return False
        painted = app.screen.find_widget(button)
        return painted.region.intersection(painted.clip) == painted.region

    await wait_for(pilot, fully_visible)
    assert await pilot.click(selector)
    if selector in ("#research-studio-open", "#research-studio-new"):
        await wait_for(
            pilot, lambda: bool(list(app.screen.query("#research-studio-title")))
        )
    await pilot.pause()


async def test_generate_review_save_edit_and_remove_a_quiz_from_studio(studio):
    source = studio.attach("Map [/b]", "Santiago is the capital of Chile.")
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        await press(pilot, "#research-pane-mode-studio")
        await press(pilot, "#research-studio-new")
        from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

        store = ResearchStudioStore(studio.registry)
        kind = app.screen.query_one("#research-studio-kind", Select)
        kind.focus()
        await pilot.press("enter", "end", "enter")
        assert kind.value == "quiz"
        await press(pilot, "#research-studio-generate")
        body = app.screen.query_one("#research-studio-content", TextArea)
        await wait_for(pilot, lambda: "Santiago" in body.text)
        rendered = body.text
        assert store.list("a") == ((), 0)
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        (saved,), count = store.list("a")
        assert count == 1 and saved.content == rendered
        assert saved.source_ids == (source.membership_id,)
        question = saved.data["questions"][0]
        assert question["sourceMediaId"] == int(source.item_id)
        assert question["answer"] in rendered

        await press(pilot, "#research-studio-open")
        title = app.screen.query_one("#research-studio-title", Input)
        assert "Map [/b]" in title.value
        assert "Map [/b]" in str(
            app.screen.query_one("#research-studio-sources", Static).render()
        )
        assert (
            app.screen.query_one("#research-studio-content", TextArea).text == rendered
        )
        data = app.screen.query_one("#research-studio-data", TextArea)
        assert json.loads(data.text) == saved.data
        changed = json.loads(data.text)
        del changed["questions"][0]["sourceMediaId"]
        data.text = json.dumps(changed)
        await press(pilot, "#research-studio-save")
        assert store.get("a", saved.id) == saved
        data.text = json.dumps(saved.data)
        title.value = "Cities [/b]"
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        edited = store.get("a", saved.id)
        assert edited.title == "Cities [/b]"
        assert edited.data == saved.data and edited.source_ids == saved.source_ids

        await press(pilot, "#research-studio-open")
        await press(pilot, "#research-studio-remove")
        await press(pilot, "#cancel-button")
        assert store.get("a", saved.id) == edited
        await press(pilot, "#research-studio-remove")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        assert store.get("a", saved.id) is None
        assert studio.registry.list_workspace_media_source_ids("a") == (source.item_id,)
        route = app.workspace.query_one("#research-processing-route", Static)
        assert "on device" in str(route.render()).lower()
        assert "1 selected" in str(
            app.workspace.query_one("#research-readiness-summary", Static).render()
        )


async def test_paste_into_second_workspace_and_keep_stale_edits_for_recovery(studio):
    app = StudioApp(studio)
    async with app.run_test(size=(160, 40)) as pilot:
        chooser = app.workspace.query_one("#research-workspace-picker", Select)
        await wait_for(pilot, lambda: chooser.value == studio.ref)
        other = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "b")
        chooser.focus()
        await pilot.press("enter", "down", "enter")
        await wait_for(pilot, lambda: studio.controller.selected_ref == other)
        await press(pilot, "#research-studio-new")
        app.screen.query_one("#research-studio-kind", Select).value = "report"
        app.screen.query_one("#research-studio-title", Input).value = "Reopened"
        text = "[/b] literal report\n東京"
        app.screen.query_one("#research-studio-content", TextArea).text = text
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

        store = ResearchStudioStore(studio.registry)
        assert store.list("a") == ((), 0)
        (saved,), _ = store.list("b")
        assert saved.content == text and saved.artifact_type == "report"
        assert saved.source_ids == ()
        chooser.value = studio.ref
        await wait_for(pilot, lambda: studio.controller.selected_ref == studio.ref)
        assert app.screen.query_one("#research-studio-open", Button).disabled
        chooser.value = other
        await wait_for(pilot, lambda: studio.controller.selected_ref == other)
        picker = app.screen.query_one("#research-studio-list", Select)
        await wait_for(pilot, lambda: not picker.disabled)
        picker.value = saved.id
        await press(pilot, "#research-studio-open")
        body = app.screen.query_one("#research-studio-content", TextArea)
        assert body.text == text
        store.update(
            "b", saved.id, content="Remote edit", expected_version=saved.version
        )
        body.text = "Typing my own local edit"
        await press(pilot, "#research-studio-save")
        status = app.screen.query_one("#research-studio-status", Static)
        await wait_for(pilot, lambda: "reopen" in str(status.render()).lower())
        assert body.text == "Typing my own local edit"
        assert store.get("b", saved.id).content == "Remote edit"
        await press(pilot, "#research-studio-cancel")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        await press(pilot, "#research-data-source-server")
        await wait_for(
            pilot,
            lambda: (
                studio.controller.selected_data_source is WorkspaceDataSource.SERVER
            ),
        )
        assert app.workspace.query_one("#research-studio-new", Button).disabled
        assert picker.disabled and picker.value == Select.NULL
        route = app.workspace.query_one("#research-processing-route", Static)
        assert "on device" not in str(route.render()).lower()


async def test_saved_study_data_survives_invalid_edit_and_workspace_change(studio):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    original = store.create(
        "a",
        title="Color",
        content="Green",
        artifact_type="flashcards",
        data={"flashcards": [{"front": "Leaves", "back": "Green"}]},
    )
    app = StudioApp(studio)
    async with app.run_test(size=(100, 30)) as pilot:
        picker = app.screen.query_one("#research-studio-list", Select)
        await wait_for(pilot, lambda: not picker.disabled)
        await press(pilot, "#research-pane-mode-studio")
        picker.focus()
        await pilot.press("enter", "down", "enter")
        assert picker.value == original.id
        await press(pilot, "#research-studio-open")
        data = app.screen.query_one("#research-studio-data", TextArea)
        data.text = "{}"
        await press(pilot, "#research-studio-save")
        assert store.get("a", original.id) == original
        assert data.text == "{}"
        data.text = json.dumps(original.data).replace("Green", "Brown")
        app.screen.query_one("#research-studio-content", TextArea).text = "Brown"
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        changed = store.get("a", original.id)
        assert changed.data == {"flashcards": [{"front": "Leaves", "back": "Brown"}]}
        assert changed.content == "Brown"
        await press(pilot, "#research-studio-open")
        app.screen.query_one("#research-studio-title", Input).value = "Stale owner"
        studio.controller.select_workspace(
            QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "b")
        )
        await press(pilot, "#research-studio-save")
        assert store.get("a", original.id) == changed
        assert store.list("b") == ((), 0)
        await press(pilot, "#research-studio-cancel")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        await press(pilot, "#research-studio-refresh")
        await wait_for(
            pilot,
            lambda: (
                "Loading"
                not in str(
                    app.screen.query_one("#research-studio-summary", Static).render()
                )
            ),
        )
        assert app.screen.query_one("#research-studio-new", Button).disabled


async def test_file_output_import_save_copy_and_update_title(studio, tmp_path):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    original = tmp_path / "Lecture.wav"
    original.write_bytes(b"RIFF" + bytes(4) + b"WAVE" + bytes(100))
    destination = tmp_path / "export"
    destination.mkdir()
    store = ResearchStudioStore(studio.registry)
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        await press(pilot, "#research-pane-mode-studio")
        await press(pilot, "#research-studio-new")
        app.screen.query_one("#research-studio-kind", Select).value = "audio_overview"
        await pilot.pause()
        assert not app.screen.query_one("#research-studio-generate").display
        app.screen.query_one("#research-studio-title", Input).value = "New talk"
        app.screen.query_one("#research-studio-import", Input).value = str(original)
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        (saved,), _ = store.list("a")
        assert saved.file["display_name"] == original.name
        await press(pilot, "#research-studio-open")
        app.screen.query_one("#research-studio-folder", Input).value = str(destination)
        await press(pilot, "#research-studio-export")
        exported = destination / original.name
        await wait_for(pilot, exported.exists)
        assert exported.read_bytes() == original.read_bytes()
        exported.write_bytes(b"existing")
        await press(pilot, "#research-studio-export")
        await wait_for(
            pilot,
            lambda: (
                "exists"
                in str(app.screen.query_one("#research-studio-status", Static).render())
            ),
        )
        assert exported.read_bytes() == b"existing"
        app.screen.query_one("#research-studio-title", Input).value = "Edited"
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        (edited,), _ = store.list("a")
        assert edited.title == "Edited" and edited.file == saved.file
