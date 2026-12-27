"""Native Research Studio drafts and mounted owner interactions."""

import asyncio
import base64
import io
import json
from types import SimpleNamespace
import wave
import zipfile

import pytest
from textual.widgets import Button, Input, Select, Static, TextArea

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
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
        # close() releases only this thread's handle. Retire the workspace readers too.
        assert registry.db.close_idle_connections()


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
    CSS_PATH = list(APP_STYLESHEETS)
    NAVIGATION_FLUSH_TIMEOUT_SECONDS = 5.0

    def _retain_unfinished_flush(self, task, screen_name):
        self.retained = task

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
    if selector == "#research-pane-mode-studio":
        # The mode strip mounts before the workspace catalog changes the layout.
        # The first Studio read enables New even while its pane is still hidden.
        await wait_for(
            pilot,
            lambda: any(
                not button.disabled
                for button in app.screen.query("#research-studio-new")
            ),
        )
    await wait_for(
        pilot,
        lambda: any(
            button.is_mounted
            and button.region.area > 0
            and not button.is_disabled
            and not button.has_class("-active")
            for button in app.screen.query(selector)
        ),
    )
    button = app.screen.query_one(selector, Button)
    button.focus()
    await pilot.pause()

    # A compact pane can be mounted before the compositor lays it out.
    # Wait for the focused control to scroll into view before testing the click.
    # Notes that load after the focus can push it out again, so scroll once more.
    def fully_visible():
        if not button.region.area:
            return False
        painted = app.screen.find_widget(button)
        if painted.region.intersection(painted.clip) == painted.region:
            return True
        button.scroll_visible(animate=False)
        return False

    await wait_for(pilot, fully_visible)
    assert await pilot.click(selector)
    if selector in ("#research-studio-open", "#research-studio-new"):
        await wait_for(
            pilot, lambda: bool(list(app.screen.query("#research-studio-title")))
        )
    await pilot.pause()


async def test_studio_refresh_ignores_completion_after_the_list_is_removed(studio):
    from tldw_chatbook.UI.Research_Workspace_Modules.saved_outputs_section import (
        ResearchSavedOutputsSection,
    )

    app = StudioApp(studio)
    async with app.run_test() as pilot:
        await press(pilot, "#research-pane-mode-studio")
        region = app.workspace.query_one(ResearchSavedOutputsSection)
        capture, store = region._capture, region._store
        assert region._current(capture)
        await region.query_one("#research-studio-list").remove()
        assert not region._current(capture)
        await region._read(store, capture, 0, None).wait()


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
        # Quiz is no longer the final option in the expanded Studio menu.
        await pilot.press("enter", "q", "u", "i", "z", "enter")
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
        # Studio can use a remote provider, so the header must not promise on-device.
        route = app.workspace.query_one("#research-processing-route", Static)
        assert "on device" not in str(route.render()).lower()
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


@pytest.fixture
def deck(studio, tmp_path):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    saved = store.create(
        "a",
        artifact_type="slides",
        title="Survey",
        file_name="Survey.json",
        file_bytes=json.dumps(
            {
                "title": "Survey",
                "slides": [
                    {"title": "Overview", "content": "Survey area"},
                    {"title": "Map [/b]", "content": "Field notes"},
                ],
            }
        ).encode(),
    )
    image = tmp_path / "Map.png"
    image.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    )
    audio = tmp_path / "Walk.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 44100, 0, "NONE", ""))
        stream.writeframes(bytes(1200))
    return SimpleNamespace(store=store, saved=saved, image=image, audio=audio)


async def open_saved_output(pilot, saved):
    await press(pilot, "#research-pane-mode-studio")
    picker = pilot.app.screen.query_one("#research-studio-list", Select)
    await wait_for(pilot, lambda: not picker.disabled)
    picker.value = saved.id
    await press(pilot, "#research-studio-open")
    return pilot.app.screen


async def open_deck(pilot, deck):
    editor = await open_saved_output(pilot, deck.saved)
    assert list(editor.query("#research-studio-slide")), (
        "No slide controls for a saved deck"
    )
    slide = editor.query_one("#research-studio-slide", Input)
    await wait_for(pilot, lambda: slide.focusable and slide.value == "1")
    return editor


@pytest.mark.parametrize(
    ("kind", "data", "detail"),
    [
        ("summary", {}, "Original text"),
        ("report", {}, "Original text"),
        ("compare_sources", {}, "Original text"),
        ("timeline", {}, "Original text"),
        ("mindmap", {"mermaid": "mindmap\n  Earth"}, "Earth"),
        ("data_table", {"table": {"headers": ["Country"], "rows": [["Peru"]]}}, "Peru"),
        ("quiz", {"questions": [{"question": "City?", "answer": "Lima"}]}, "Lima"),
        ("flashcards", {"flashcards": [{"front": "Sky", "back": "Blue"}]}, "Blue"),
    ],
)
async def test_output_versions_preview_and_confirm_restoring_a_saved_card(
    studio, kind, data, detail
):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    source = studio.attach("Atlas", "Map of the world.")
    original = store.create(
        "a",
        artifact_type=kind,
        title="First [/b]",
        content="Original text",
        data=data,
        source_ids=(source.membership_id,),
        metadata={"sourceDetails": [{"title": "Atlas"}]},
    )
    current = store.update(
        "a",
        original.id,
        expected_version=original.version,
        title="Latest",
        content="Updated text",
        data={},
        source_ids=(),
        metadata={},
    )
    # Saving the same state changes the card revision without adding a third snapshot.
    current = store.update(
        "a", original.id, expected_version=current.version, title="Latest"
    )
    assert current.version == 3
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_saved_output(pilot, current)

        def frame():
            return "\n".join(strip.text for strip in editor._compositor.render_strips())

        assert "Versions" in frame(), frame()
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        preview = editor.query_one("#research-studio-version-preview", TextArea)
        restore = editor.query_one("#research-studio-restore", Button)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 2)
        assert preview.read_only and "Updated text" in preview.text
        assert restore.disabled and "Atlas" not in preview.text
        picker.focus()
        await pilot.press("enter", "down", "enter")
        await wait_for(pilot, lambda: restore.focusable)
        assert picker.value == 1
        for part in ("First [/b]", "Original text", detail, "Atlas", "Restore"):
            assert part in frame(), frame()
        await press(pilot, "#research-studio-restore")
        await press(pilot, "#cancel-button")
        await wait_for(pilot, lambda: app.screen is editor)
        assert store.get("a", current.id) == current
        await press(pilot, "#research-studio-restore")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        restored = store.get("a", current.id)
        assert restored.version == current.version + 1
        assert restored.data == data and restored.source_ids == (source.membership_id,)
        await press(pilot, "#research-studio-open")
        editor = app.screen
        assert editor.query_one("#research-studio-title", Input).value == "First [/b]"
        assert (
            editor.query_one("#research-studio-content", TextArea).text
            == "Original text"
        )
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 3)
        picker.value = 2
        await wait_for(pilot, lambda: "Updated text" in frame())


async def test_stale_output_version_read_clears_preview_and_restore_target(studio):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    old = store.create("a", artifact_type="summary", title="Atlas", content="First")
    current = store.update("a", old.id, expected_version=old.version, content="Second")
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_saved_output(pilot, current)
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        preview = editor.query_one("#research-studio-version-preview", TextArea)
        restore = editor.query_one("#research-studio-restore", Button)
        status = editor.query_one("#research-studio-status", Static)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 2)
        picker.value = 1
        await wait_for(pilot, lambda: restore.focusable and "First" in preview.text)
        newer = store.update(
            "a", old.id, expected_version=current.version, content="Third"
        )
        picker.value = 2
        await wait_for(pilot, lambda: "reopen" in str(status.render()).lower())
        assert not preview.text and restore.disabled
        assert store.get("a", old.id) == newer


async def test_output_versions_preserve_unsaved_text_and_file_path(studio):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    old = store.create(
        "a",
        artifact_type="slides",
        title="Tour",
        file_name="Day.pdf",
        file_bytes=b"%PDF-1.4 Day",
    )
    current = store.update(
        "a",
        old.id,
        expected_version=old.version,
        file_name="Night.pdf",
        file_bytes=b"%PDF-1.4 Night",
    )
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_saved_output(pilot, current)
        title = editor.query_one("#research-studio-title", Input)
        path = editor.query_one("#research-studio-import", Input)
        picker = editor.query_one("#research-studio-version", Select)
        preview = editor.query_one("#research-studio-version-preview", TextArea)
        status = editor.query_one("#research-studio-status", Static)
        for field, draft in ((title, "New label"), (path, "/pending.pdf")):
            initial = field.value
            field.value = draft
            await press(pilot, "#research-studio-versions")
            await wait_for(pilot, lambda: picker.focusable and picker.value == 2)
            picker.value = 1
            await wait_for(pilot, lambda: "Day.pdf" in preview.text)
            assert editor.query_one("#research-studio-restore").disabled
            assert "save" in str(status.render()).lower()
            await pilot.press("escape")
            await wait_for(pilot, lambda: title.focusable)
            assert field.value == draft and store.get("a", current.id) == current
            field.value = initial


def _file_original(filename, revision):
    """Vary the original while keeping the display name and size identical."""
    if filename == "Tour.pptx":
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for name in (
                "[Content_Types].xml",
                "ppt/presentation.xml",
                "ppt/slides/slide1.xml",
            ):
                archive.writestr(name, b"<xml>" + revision + b"</xml>")
        return stream.getvalue()
    header = {
        "Tour.pdf": b"%PDF-1.4 ",
        "Tour.wav": b"RIFF" + bytes(4) + b"WAVE",
        "Tour.mp4": bytes(4) + b"ftypisom",
        "Tour.png": b"\x89PNG\r\n\x1a\n",
    }[filename]
    return header + revision


@pytest.mark.parametrize(
    ("kind", "filename"),
    [
        ("slides", "Tour.pdf"),
        ("slides", "Tour.pptx"),
        ("audio_overview", "Tour.wav"),
        ("video_overview", "Tour.mp4"),
        ("infographic", "Tour.png"),
    ],
)
async def test_file_versions_identify_and_restore_an_earlier_original(
    studio, kind, filename
):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    first = _file_original(filename, b"one")
    second = _file_original(filename, b"two")
    old = store.create(
        "a",
        artifact_type=kind,
        title="Tour",
        file_name=filename,
        file_bytes=first,
    )
    current = store.update(
        "a",
        old.id,
        expected_version=old.version,
        file_name=filename,
        file_bytes=second,
    )
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_saved_output(pilot, current)
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        preview = editor.query_one("#research-studio-version-preview", TextArea)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 2)
        assert current.file["sha256"] in preview.text
        picker.value = 1
        await wait_for(pilot, lambda: old.file["sha256"] in preview.text)
        assert filename in preview.text and old.file["mime_type"] in preview.text
        assert f"{len(first)} bytes" in preview.text
        await press(pilot, "#research-studio-restore")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        restored = store.get("a", old.id)
        assert restored.file == old.file
        assert store.read_file("a", old.id, expected_version=restored.version) == first


def saved_project(store, uid):
    saved = store.get("a", uid)
    return json.loads(store.read_file("a", uid, expected_version=saved.version))


async def test_restore_previewed_deck_preserves_card_draft_and_intervening_save(
    studio, deck
):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia, DeckProject

    store, saved = deck.store, deck.saved
    for file in (deck.image, deck.audio):
        saved = DeckMedia(store, "a", saved).link(
            0, file_name=file.name, file_bytes=file.read_bytes()
        )
    saved = DeckProject(store, "a", saved).edit(
        0,
        project_title="Route [/b]",
        title="Arrival",
        content="Meet at noon",
        speaker_notes="Bring a map",
    )
    original = saved_project(store, saved.id)
    current = DeckProject(store, "a", saved).remove(0)
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_deck(pilot, deck)
        label = editor.query_one("#research-studio-title", Input)
        text = editor.query_one("#research-studio-content", TextArea)
        label.value, text.text = "Draft label", "Draft description"

        def frame():
            return "\n".join(strip.text for strip in editor._compositor.render_strips())

        assert "Versions" in frame(), frame()
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        preview = editor.query_one("#research-studio-version-preview", TextArea)
        restore = editor.query_one("#research-studio-restore", Button)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 5)
        assert preview.read_only and "Field notes" in preview.text
        assert "Meet at noon" not in preview.text and restore.disabled
        picker.focus()
        await pilot.press("enter", "down", "enter")
        await wait_for(pilot, lambda: restore.focusable)
        assert picker.value == 4
        assert all(
            part in frame()
            for part in (
                "Route [/b]",
                "Meet at noon",
                "Bring a map",
                ".png",
                ".wav",
                "Restore",
            )
        ), frame()
        assert preview.text.index("Arrival") < preview.text.index("Map [/b]")
        await pilot.resize_terminal(120, 36)
        await pilot.pause()
        assert "Field notes" in frame(), frame()
        await pilot.resize_terminal(80, 24)
        await press(pilot, "#research-studio-restore")
        await press(pilot, "#cancel-button")
        await wait_for(pilot, lambda: app.screen is editor)
        assert store.get("a", saved.id) == current
        await press(pilot, "#research-studio-restore")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is editor and label.focusable)
        assert (label.value, text.text) == ("Draft label", "Draft description")
        assert store.get("a", saved.id).title == "Survey"
        restored = saved_project(store, saved.id)
        assert restored["slides"] == original["slides"]
        assert restored["assets"] == original["assets"]
        assert "Arrival" in frame(), frame()
        await press(pilot, "#research-studio-versions")
        await wait_for(pilot, lambda: picker.focusable and picker.value == 6)
        picker.value = 5
        await wait_for(pilot, lambda: restore.focusable)
        assert "Field notes" in preview.text and "Meet at noon" not in preview.text
        await pilot.press("escape")
        await wait_for(pilot, lambda: label.focusable)
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        assert store.get("a", saved.id).title == "Draft label"
        assert saved_project(store, saved.id) == restored


@pytest.mark.parametrize("switch_workspace", [False, True])
@pytest.mark.parametrize("presentation", [False, True])
async def test_restore_rechecks_open_revision_and_workspace_after_confirmation(
    studio, deck, switch_workspace, presentation
):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckProject

    store = deck.store
    if presentation:
        saved = DeckProject(store, "a", deck.saved).remove(0)
    else:
        old = store.create("a", artifact_type="report", title="Maps", content="Old")
        saved = store.update("a", old.id, expected_version=old.version, content="New")
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_saved_output(pilot, saved)
        assert list(editor.query("#research-studio-versions"))
        await press(pilot, "#research-studio-versions")
        picker = editor.query_one("#research-studio-version", Select)
        await wait_for(pilot, lambda: picker.focusable and picker.value == 2)
        picker.value = 1
        await press(pilot, "#research-studio-restore")
        await wait_for(pilot, lambda: app.screen is not editor)
        if switch_workspace:
            studio.controller.select_workspace(
                QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "b")
            )
        else:
            saved = store.update(
                "a", saved.id, title="Received", expected_version=saved.version
            )
        await press(pilot, "#confirm-button")
        status = editor.query_one("#research-studio-status", Static)
        expected = "workspace changed" if switch_workspace else "reopen"
        await wait_for(pilot, lambda: expected in str(status.render()).lower())
        assert store.get("a", saved.id) == saved
        assert store.list("b") == ((), 0)


async def test_deck_copy_omits_removed_slide_and_its_media(studio, deck, tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia, DeckProject

    store = deck.store
    saved = DeckMedia(store, "a", deck.saved).link(
        0, file_name=deck.image.name, file_bytes=deck.image.read_bytes()
    )
    saved = DeckProject(store, "a", saved).remove(0)
    assert "history" in saved_project(store, saved.id)
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_deck(pilot, deck)
        editor.query_one("#research-studio-folder", Input).value = str(tmp_path)
        await press(pilot, "#research-studio-export")
        copy = tmp_path / "Survey.json"
        await wait_for(pilot, copy.exists)
        exported = json.loads(copy.read_bytes())
        assert "history" not in exported and "assets" not in exported
        assert [slide["content"] for slide in exported["slides"]] == ["Field notes"]


async def test_create_presentation_without_a_file_then_edit_and_reopen(studio):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    store = ResearchStudioStore(studio.registry)
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        await press(pilot, "#research-pane-mode-studio")
        await press(pilot, "#research-studio-new")
        app.screen.query_one("#research-studio-kind", Select).value = "slides"
        app.screen.query_one("#research-studio-title", Input).value = "Survey"
        await pilot.pause()
        assert (
            "blank"
            in app.screen.query_one("#research-studio-import", Input).placeholder
        )
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        (saved,), _ = store.list("a")
        deck = saved_project(store, saved.id)
        assert deck["title"] == saved.title == "Survey"
        assert len(deck["slides"]) == 1

        await press(pilot, "#research-studio-open")
        editor = app.screen
        await wait_for(
            pilot, lambda: editor.query_one("#research-studio-slide", Input).focusable
        )
        frame = "\n".join(strip.text for strip in editor._compositor.render_strips())
        assert "Edit slide" in frame and "Add slide" in frame and "Link file" in frame
        label = editor.query_one("#research-studio-title", Input)
        label.value = "Pending label"
        await press(pilot, "#research-studio-slide-edit")
        await wait_for(
            pilot, lambda: editor.query_one("#research-studio-project-title").focusable
        )
        frame = "\n".join(strip.text for strip in editor._compositor.render_strips())
        assert all(
            label in frame
            for label in (
                "Project title",
                "Slide title",
                "Slide text",
                "Speaker notes",
                "Save slide",
            )
        ), frame
        assert (
            app.screen.query_one("#research-studio-project-title", Input).value
            == "Survey"
        )
        app.screen.query_one("#research-studio-project-title", Input).value = "Changes"
        app.screen.query_one(
            "#research-studio-slide-heading", Input
        ).value = "[/b] Overview"
        app.screen.query_one(
            "#research-studio-slide-body", TextArea
        ).text = "Fields\n東京"
        app.screen.query_one(
            "#research-studio-slide-notes", TextArea
        ).text = "Ask about maps"
        assert store.get("a", saved.id) == saved
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: label.focusable)
        assert (
            label.value == "Pending label"
            and store.get("a", saved.id).title == "Survey"
        )
        deck = saved_project(store, saved.id)
        assert deck["title"] == "Changes"
        slide = deck["slides"][0]
        assert slide["title"] == "[/b] Overview"
        assert slide["content"] == "Fields\n東京"
        assert slide["speaker_notes"] == "Ask about maps"
        await press(pilot, "#research-studio-cancel")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        await press(pilot, "#research-studio-open")
        await press(pilot, "#research-studio-slide-edit")
        await wait_for(
            pilot,
            lambda: app.screen.query_one("#research-studio-slide-notes").focusable,
        )
        assert (
            app.screen.query_one("#research-studio-project-title", Input).value
            == "Changes"
        )
        assert (
            app.screen.query_one("#research-studio-slide-heading", Input).value
            == "[/b] Overview"
        )
        assert (
            app.screen.query_one("#research-studio-slide-body", TextArea).text
            == "Fields\n東京"
        )
        assert (
            app.screen.query_one("#research-studio-slide-notes", TextArea).text
            == "Ask about maps"
        )
        await pilot.press("escape")
        await wait_for(
            pilot,
            lambda: app.screen.query_one("#research-studio-slide-edit").region.area,
        )
        assert await app.screen.confirm_quit() is True


async def test_slide_order_and_confirmed_deletion_follow_linked_media(studio, deck):
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_deck(pilot, deck)
        number = editor.query_one("#research-studio-slide", Input)
        assert editor.query_one("#research-studio-slide-up").disabled
        path = editor.query_one("#research-studio-media-path", Input)
        for file in (deck.image, deck.audio):
            path.value = str(file)
            await press(pilot, "#research-studio-media-link")
            await wait_for(pilot, lambda: path.focusable and not path.value)
        before = saved_project(deck.store, deck.saved.id)
        await press(pilot, "#research-studio-slide-add")
        await wait_for(pilot, lambda: number.focusable and number.value == "2")
        slides = saved_project(deck.store, deck.saved.id)["slides"]
        assert [slide["content"] for slide in slides] == [
            "Survey area",
            "",
            "Field notes",
        ]
        await press(pilot, "#research-studio-slide-up")
        await wait_for(pilot, lambda: number.focusable and number.value == "1")
        await press(pilot, "#research-studio-slide-remove")
        await press(pilot, "#cancel-button")
        assert len(saved_project(deck.store, deck.saved.id)["slides"]) == 3
        await press(pilot, "#research-studio-slide-remove")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is editor and number.focusable)
        await press(pilot, "#research-studio-slide-down")
        await wait_for(pilot, lambda: number.focusable and number.value == "2")
        assert editor.query_one("#research-studio-slide-down").disabled
        moved = saved_project(deck.store, deck.saved.id)
        assert [slide["content"] for slide in moved["slides"]] == [
            "Field notes",
            "Survey area",
        ]
        assert moved["slides"][1]["metadata"] == before["slides"][0]["metadata"]
        assert moved["assets"] == before["assets"]
        await press(pilot, "#research-studio-slide-remove")
        await press(pilot, "#confirm-button")
        await wait_for(
            pilot,
            lambda: app.screen is editor and number.focusable and number.value == "1",
        )
        assert editor.query_one("#research-studio-slide-remove").disabled
        final = saved_project(deck.store, deck.saved.id)
        assert len(final["slides"]) == 1 and "assets" not in final
        committed = deck.store.get("a", deck.saved.id)
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        assert deck.store.get("a", deck.saved.id) == committed


async def test_slide_save_keeps_draft_after_stale_revision_or_workspace_switch(
    studio, deck
):
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_deck(pilot, deck)
        await press(pilot, "#research-studio-slide-edit")
        await wait_for(
            pilot, lambda: app.screen.query_one("#research-studio-slide-body").focusable
        )
        body = app.screen.query_one("#research-studio-slide-body", TextArea)
        status = app.screen.query_one("#research-studio-status", Static)
        body.text = "Local draft"
        quitting = app.run_worker(editor.confirm_quit())
        await press(pilot, "#cancel-button")
        assert await quitting.wait() is False
        newer = deck.store.update(
            "a", deck.saved.id, title="Received", expected_version=deck.saved.version
        )
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: "reopen" in str(status.render()).lower())
        assert body.text == "Local draft" and deck.store.get("a", newer.id) == newer
        studio.controller.select_workspace(
            QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "b")
        )
        await press(pilot, "#research-studio-save")
        assert "workspace changed" in str(status.render()).lower()
        assert body.text == "Local draft" and deck.store.list("b") == ((), 0)
        await pilot.press("escape")
        await press(pilot, "#cancel-button")
        assert body.text == "Local draft"
        await pilot.press("escape")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: app.screen is editor and not body.region.area)
        assert deck.store.get("a", newer.id) == newer


async def test_link_reopen_export_and_unlink_slide_media_offline(
    studio, deck, tmp_path
):
    app = StudioApp(studio)
    async with app.run_test(size=(80, 24)) as pilot:
        editor = await open_deck(pilot, deck)
        frame = "\n".join(strip.text for strip in editor._compositor.render_strips())
        assert (
            "Overview" in frame and "Link file" in frame and "Save media copy" in frame
        )
        title = editor.query_one("#research-studio-title", Input)
        title.value = "Draft title"
        await press(pilot, "#research-studio-slide-next")
        assert "Map [/b]" in str(
            editor.query_one("#research-studio-slide-title", Static).render()
        )
        path = editor.query_one("#research-studio-media-path", Input)
        originals = {}
        for file in (deck.image, deck.audio):
            originals[file.suffix] = file.read_bytes()
            path.value = str(file)
            await press(pilot, "#research-studio-media-link")
            await wait_for(pilot, lambda: not path.is_disabled)
            assert not path.value, str(
                editor.query_one("#research-studio-status", Static).render()
            )
            assert title.value == "Draft title"
            assert deck.store.get("a", deck.saved.id).title == "Survey"
            file.unlink()
        await press(pilot, "#research-studio-save")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        assert deck.store.get("a", deck.saved.id).title == "Draft title"

        await press(pilot, "#research-studio-open")
        editor = app.screen
        slide = editor.query_one("#research-studio-slide", Input)
        await wait_for(pilot, lambda: slide.focusable and slide.value == "1")
        assert editor.query_one("#research-studio-media-export", Button).disabled
        await press(pilot, "#research-studio-slide-next")
        media = editor.query_one("#research-studio-media", Select)
        editor.query_one("#research-studio-folder", Input).value = str(tmp_path)
        for position, suffix in enumerate((".png", ".wav"), 1):
            if suffix == ".wav":
                media.focus()
                await pilot.press("enter", "end", "enter")
            label = "\n".join(
                strip.text for strip in editor._compositor.render_strips()
            )
            assert suffix in label and f"{position}/2" in label
            await press(pilot, "#research-studio-media-export")
            await wait_for(
                pilot, lambda suffix=suffix: bool(list(tmp_path.glob(f"*{suffix}")))
            )
            (copy,) = tmp_path.glob(f"*{suffix}")
            assert copy.name in label and copy.read_bytes() == originals[suffix]
        copy.write_bytes(b"unrelated")
        await press(pilot, "#research-studio-media-export")
        status = editor.query_one("#research-studio-status", Static)
        await wait_for(pilot, lambda: "exists" in str(status.render()))
        assert copy.read_bytes() == b"unrelated"
        await press(pilot, "#research-studio-media-remove")
        await press(pilot, "#confirm-button")
        await wait_for(pilot, lambda: "saved" in str(status.render()).lower())
        await press(pilot, "#research-studio-cancel")
        await wait_for(pilot, lambda: app.screen is app.workspace)
        changed = deck.store.get("a", deck.saved.id)
        slides = json.loads(
            deck.store.read_file("a", changed.id, expected_version=changed.version)
        )["slides"]
        assert not slides[0].get("metadata")
        assert slides[1]["metadata"]["images"]
        assert "audio" not in slides[1]["metadata"].get("studio", {})


async def test_slide_media_cannot_replace_newer_deck_or_cross_workspaces(studio, deck):
    app = StudioApp(studio)
    async with app.run_test(size=(100, 30)) as pilot:
        editor = await open_deck(pilot, deck)
        newer = deck.store.update(
            "a", deck.saved.id, title="Received", expected_version=deck.saved.version
        )
        path = editor.query_one("#research-studio-media-path", Input)
        path.value = str(deck.image)
        await press(pilot, "#research-studio-media-link")
        status = editor.query_one("#research-studio-status", Static)
        await wait_for(pilot, lambda: "reopen" in str(status.render()).lower())
        assert path.value == str(deck.image)
        assert deck.store.get("a", newer.id) == newer
        studio.controller.select_workspace(
            QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "b")
        )
        await press(pilot, "#research-studio-media-link")
        assert "workspace changed" in str(status.render()).lower()
        assert deck.store.list("b") == ((), 0)


async def test_slide_media_and_whole_deck_changes_stay_separate(studio, deck):
    app = StudioApp(studio)
    async with app.run_test(size=(100, 30)) as pilot:
        editor = await open_deck(pilot, deck)
        status = editor.query_one("#research-studio-status", Static)
        path = editor.query_one("#research-studio-media-path", Input)
        number = editor.query_one("#research-studio-slide", Input)
        number.value = "3"
        await wait_for(
            pilot, lambda: editor.query_one("#research-studio-media-link").disabled
        )
        number.value = "2"
        await wait_for(
            pilot, lambda: not editor.query_one("#research-studio-media-link").disabled
        )
        path.value = str(deck.image)
        await press(pilot, "#research-studio-save")
        assert "link" in str(status.render()).lower()
        replacement = editor.query_one("#research-studio-import", Input)
        replacement.value = "/pending.json"
        await press(pilot, "#research-studio-media-link")
        assert "replacement" in str(status.render()).lower()
        await press(pilot, "#research-studio-slide-add")
        assert "replacement" in str(status.render()).lower()
        assert deck.store.get("a", deck.saved.id) == deck.saved
        assert path.value == str(deck.image) and replacement.value == "/pending.json"
        replacement.value = ""
        await press(pilot, "#research-studio-slide-up")
        assert "link" in str(status.render()).lower()
        assert deck.store.get("a", deck.saved.id) == deck.saved
        await press(pilot, "#research-studio-cancel")
        await press(pilot, "#cancel-button")
        assert path.value == str(deck.image)


async def test_slide_import_bounds_are_applied_before_reading_the_deck(deck):
    from tldw_chatbook.Research_Workspace.studio_files import read_import

    for path, cap in ((deck.image, 5), (deck.audio, 50)):
        with path.open("r+b") as stream:
            stream.truncate(cap * 1024 * 1024 + 1)
        with pytest.raises(ValueError):
            read_import(str(path), slide_media=True)
