"""Mounted local-source authoring, actual event routing and atomic handoff."""

# ruff: noqa: F811 -- imported pytest fixtures are parameter names

from io import BytesIO

import pytest
from PIL import Image
from textual.pilot import Pilot
from textual.widgets import Button, Collapsible, Static

from Tests.UI.test_personas_expression_slots import (
    expr_db,  # noqa: F401 -- pytest fixture dependency
    personas_editor_with_bound_pack,  # noqa: F401 -- pytest fixture re-export
    personas_editor_with_saved_character,  # noqa: F401 -- pytest fixture re-export
)
from tldw_chatbook.Character_Chat.portrait_performance import FRAME_ROLES
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from tldw_chatbook.Widgets.Persona_Widgets.portrait_performance_editor import (
    CharacterPerformanceRequested,
    PortraitPerformanceEditor,
)

pytestmark = pytest.mark.bootstrap_profile


def png(color="red", size=(12, 12)):
    with Image.new("RGB", size, color) as image, BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def saved_source(fixture):
    app, screen, db, character_id = fixture
    screen.app_instance.character_persona_scope_service = None
    record = db.get_character_card_by_id(character_id)
    assert db.update_character_card(character_id, {"image": png()}, record["version"])
    editor = screen.query_one(PersonasCharacterEditorWidget)
    editor.load_character(db.get_character_card_by_id(character_id))
    assert screen._local_character_actions_allowed()
    assert screen._character_editor_is_active()
    assert screen.state.selected_entity_kind == "character"
    assert str(screen.state.selected_entity_id) == str(character_id)
    assert screen.app_instance.chachanotes_db is db
    assert screen.app_instance.character_persona_scope_service is None
    return app, screen, db, character_id, editor


@pytest.mark.asyncio
async def test_keyboard_prepare_import_apply_remove_and_reopen(
    personas_editor_with_saved_character, tmp_path
):
    app, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    view = editor.query_one(PortraitPerformanceEditor)
    view.query_one(Collapsible).collapsed = False
    view.query_one("#portrait-performance-prepare", Button).focus()
    await Pilot(app).press("enter")
    await app.workers.wait_for_complete()
    controller = screen._portrait_performance()
    assert controller.draft is not None, str(
        view.query_one("#portrait-performance-status", Static).renderable
    )
    for index, role in enumerate(FRAME_ROLES):
        path = tmp_path / f"{role}.png"
        path.write_bytes(png((index * 30, 0, 0)))
        assert await controller.handle(
            CharacterPerformanceRequested("import", role=role), path=str(path)
        )
    assert not view.query_one("#portrait-performance-apply", Button).disabled
    assert await controller.handle(CharacterPerformanceRequested("apply"))
    record = db.get_character_portrait_performance(
        character_id=character_id, expression_key="neutral"
    )
    assert record.active and record.revision == 1
    controller.discard()
    assert await controller.handle(CharacterPerformanceRequested("prepare")), str(
        editor.query_one("#portrait-performance-status", Static).renderable
    )
    assert controller.draft.frames() == record.frames
    assert await controller.handle(CharacterPerformanceRequested("remove"))
    assert not db.get_character_portrait_performance(
        character_id=character_id, expression_key="neutral"
    ).active
    assert db.get_character_card_by_id(character_id)["image"] == png()


@pytest.mark.asyncio
async def test_source_gates_do_not_save_text_or_cross_server_identity(
    personas_editor_with_saved_character,
):
    _, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    controller = screen._portrait_performance()
    editor._area("description").text = "Unrelated unsaved text"
    editor.set_avatar_image(png("blue"))
    assert not await controller.handle(CharacterPerformanceRequested("prepare"))
    assert controller.draft is None
    editor.discard_unsaved_attachment()
    assert await controller.handle(CharacterPerformanceRequested("prepare")), str(
        editor.query_one("#portrait-performance-status", Static).renderable
    )
    assert (
        db.get_character_card_by_id(character_id)["description"]
        != "Unrelated unsaved text"
    )
    screen.state = __import__("dataclasses").replace(
        screen.state, runtime_source="server"
    )
    assert not await controller.handle(CharacterPerformanceRequested("apply"))
    controller._check_context()
    assert controller.draft is None
    assert (
        db.get_character_portrait_performance(
            character_id=character_id, expression_key="neutral"
        )
        is None
    )


@pytest.mark.asyncio
async def test_bad_import_and_failed_apply_keep_current_artwork(
    personas_editor_with_saved_character, tmp_path, monkeypatch
):
    _, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare")), str(
        editor.query_one("#portrait-performance-status", Static).renderable
    )
    path = tmp_path / "pose.png"
    for role in FRAME_ROLES:
        path.write_bytes(png())
        assert await controller.handle(
            CharacterPerformanceRequested("import", role=role), path=str(path)
        )
    before = controller.draft.frames()
    path.write_bytes(png(size=(13, 12)))
    assert not await controller.handle(
        CharacterPerformanceRequested("import", role="small"), path=str(path)
    )
    assert controller.draft.frames() == before

    def fail(*args, **kwargs):
        raise RuntimeError("injected transaction failure")

    monkeypatch.setattr(db, "apply_character_portrait_performance", fail)
    assert not await controller.handle(CharacterPerformanceRequested("apply"))
    assert controller.draft.frames() == before
    assert not controller._busy
    assert (
        db.get_character_portrait_performance(
            character_id=character_id, expression_key="neutral"
        )
        is None
    )
    await controller.handle(CharacterPerformanceRequested("cancel"))
    assert controller.draft is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["cancel", "profile", "source"])
async def test_held_import_never_retargets_or_stages_after_change(
    personas_editor_with_saved_character, tmp_path, monkeypatch, change
):
    import asyncio
    from threading import Event
    from types import SimpleNamespace

    import tldw_chatbook.UI.Persona_Modules.portrait_performance as authoring
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    _, screen, db, character_id, _ = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    path = tmp_path / "held.png"
    path.write_bytes(png())
    entered, release = Event(), Event()
    original = authoring.normalize_performance_frame

    def held(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    monkeypatch.setattr(authoring, "normalize_performance_frame", held)
    task = asyncio.create_task(
        controller.handle(CharacterPerformanceRequested("import"), path=str(path))
    )
    other = None
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        assert not await controller.handle(
            CharacterPerformanceRequested("import"), path=str(path)
        )
        if change == "cancel":
            await controller.handle(CharacterPerformanceRequested("cancel"))
        elif change == "profile":
            other = CharactersRAGDB(tmp_path / "replacement.db", "other-client")
            screen.app_instance.chachanotes_db = other
            screen.app_instance.character_persona_scope_service = SimpleNamespace(
                local_service=SimpleNamespace(db=other)
            )
            controller._check_context()
        else:
            record = db.get_character_card_by_id(character_id)
            assert db.update_character_card(
                character_id, {"image": png("blue")}, record["version"]
            )
        release.set()
        assert not await task
        assert controller.draft is None
        assert (
            db.get_character_portrait_performance(
                character_id=character_id, expression_key="neutral"
            )
            is None
        )
    finally:
        release.set()
        await task
        screen.app_instance.chachanotes_db = db
        screen.app_instance.character_persona_scope_service = None
        if other is not None:
            other.close_connection()


@pytest.mark.asyncio
async def test_staged_bound_pack_requires_explicit_apply(
    personas_editor_with_bound_pack,
):
    from tldw_chatbook.Widgets.Persona_Widgets.personas_visual_identity_pack_widget import (
        PersonasVisualIdentityPackWidget,
    )

    _, screen, _db, _id, _calls = personas_editor_with_bound_pack
    screen.app_instance.character_persona_scope_service = None
    editor = screen.query_one(PersonasCharacterEditorWidget)
    browser = editor.query_one(PersonasVisualIdentityPackWidget)
    browser.set_staged_change(browser.pack.assets[0].expression_key, "replace")
    controller = screen._portrait_performance()
    assert not await controller.handle(CharacterPerformanceRequested("prepare"))
    assert controller.draft is None
    assert "Save or discard" in str(
        editor.query_one("#portrait-performance-status", Static).renderable
    )


@pytest.mark.asyncio
async def test_keyboard_cancel_import_picker_restores_focus(
    personas_editor_with_saved_character,
):
    app, screen, _db, _id, editor = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    view = editor.query_one(PortraitPerformanceEditor)
    view.query_one(Collapsible).collapsed = False
    button = view.query_one("#portrait-performance-import", Button)
    button.focus()
    pilot = Pilot(app)
    await pilot.press("enter")
    await pilot.pause()
    assert app.screen is not screen
    await pilot.press("escape")
    await app.workers.wait_for_complete()
    await pilot.pause()
    assert app.screen is screen
    assert button.has_focus
    assert controller.draft.staged_roles == ()


@pytest.mark.asyncio
async def test_reduce_motion_allows_manual_still_review_without_a_timer(
    personas_editor_with_saved_character,
):
    from textual.widgets import Select

    from Tests.Chat.test_portrait_performance_state import performance_record
    from Tests.UI.test_character_expression_avatar import wait_ready
    from tldw_chatbook.Widgets.Console.character_expression_avatar import (
        CharacterExpressionAvatar,
    )

    app, screen, _db, _id, editor = saved_source(personas_editor_with_saved_character)
    app.app_config.setdefault("appearance", {})["reduce_motion"] = True
    editor.query_one(PortraitPerformanceEditor).query_one(Collapsible).collapsed = False
    await Pilot(app).pause()
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    for frame in performance_record().frames:
        controller.draft.stage(frame)
    editor.query_one("#portrait-performance-preview-mode", Select).value = "blink_open"
    await Pilot(app).pause()
    await app.workers.wait_for_complete()
    avatar = editor.query_one("#portrait-performance-staged", CharacterExpressionAvatar)
    await wait_ready(avatar, Pilot(app))
    assert avatar._timer is None
    assert avatar.current_image.getpixel((3, 3)) == (255, 0, 255, 255)


@pytest.mark.asyncio
async def test_preview_failure_after_commit_reports_the_saved_result(
    personas_editor_with_saved_character, monkeypatch
):
    from Tests.Chat.test_portrait_performance_state import performance_record

    _, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    for frame in performance_record().frames:
        controller.draft.stage(frame)

    async def unavailable(*args, **kwargs):
        raise RuntimeError("preview failed after commit")

    monkeypatch.setattr(
        editor.query_one(PortraitPerformanceEditor), "show_draft", unavailable
    )
    assert await controller.handle(CharacterPerformanceRequested("apply"))
    assert db.get_character_portrait_performance(
        character_id=character_id, expression_key="neutral"
    ).active
    assert "saved; preview unavailable" in str(
        editor.query_one("#portrait-performance-status", Static).renderable
    )


@pytest.mark.asyncio
async def test_narrow_review_stacks_images_and_keeps_keyboard_prepare(
    personas_editor_with_saved_character,
):
    app, screen, _db, _id, editor = saved_source(personas_editor_with_saved_character)
    pilot = Pilot(app)
    await pilot.resize_terminal(80, 30)
    view = editor.query_one(PortraitPerformanceEditor)
    view.query_one(Collapsible).collapsed = False
    await pilot.pause()
    assert view.has_class("portrait-review-compact")
    view.query_one("#portrait-performance-prepare", Button).focus()
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    assert screen._portrait_performance().draft is not None


@pytest.mark.asyncio
async def test_large_source_keeps_manual_authoring_and_removal_available(
    personas_editor_with_saved_character, tmp_path
):
    from tldw_chatbook.Character_Chat.portrait_performance import (
        capture_performance_source,
        normalize_performance_frames,
    )

    _, screen, db, cid, editor = saved_source(personas_editor_with_saved_character)
    original = png(size=(4096, 4096))
    card = db.get_character_card_by_id(cid)
    assert db.update_character_card(cid, {"image": original}, card["version"])
    editor.load_character(db.get_character_card_by_id(cid))
    source, _ = capture_performance_source(db, character_id=cid, requested_state="idle")
    frames = normalize_performance_frames({role: png() for role in FRAME_ROLES})
    db.apply_character_portrait_performance(source, frames, expected_revision=0)
    controller = screen._portrait_performance()
    view = editor.query_one(PortraitPerformanceEditor)
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    assert controller.draft.frames() == frames
    assert not view.query_one("#portrait-performance-import", Button).disabled
    assert not view.query_one("#portrait-performance-remove", Button).disabled
    assert view.query_one("#portrait-performance-regions", Button).disabled
    assert view.query_one("#portrait-performance-generate", Button).disabled
    assert controller._reference is None
    assert not await controller.handle(CharacterPerformanceRequested("generate"))
    path = tmp_path / "manual.png"
    path.write_bytes(png("blue"))
    assert await controller.handle(
        CharacterPerformanceRequested("import", role="small"), path=str(path)
    )
    assert await controller.handle(CharacterPerformanceRequested("apply"))
    current = db.get_character_portrait_performance(
        character_id=cid, expression_key="neutral"
    )
    assert current.revision == 2 and current.frames[1].png != frames[1].png
    controller.discard()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    assert controller.draft.frames() == current.frames
    assert await controller.handle(CharacterPerformanceRequested("remove"))
    assert not db.get_character_portrait_performance(
        character_id=cid, expression_key="neutral"
    ).active
    assert db.get_character_card_by_id(cid)["image"] == original


@pytest.mark.asyncio
async def test_draft_render_drops_completion_after_controls_are_removed(
    personas_editor_with_saved_character, monkeypatch
):
    import asyncio

    _, screen, _, _, editor = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    view = editor.query_one(PortraitPerformanceEditor)
    source = view.query_one("#portrait-performance-source-image")
    entered, release = asyncio.Event(), asyncio.Event()
    mount = source.mount

    async def held_mount(*args, **kwargs):
        entered.set()
        await release.wait()
        return await mount(*args, **kwargs)

    monkeypatch.setattr(source, "mount", held_mount)
    task = asyncio.create_task(view.show_draft(controller.draft, lambda: True))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
        await view.query_one("#portrait-performance-role").remove()
        release.set()
        await task
        assert not view.query("#portrait-performance-staged")
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("artwork_changed", [False, True])
@pytest.mark.parametrize("text_dirty", [False, True])
async def test_external_card_change_preserves_only_current_portrait_draft(
    personas_editor_with_saved_character, tmp_path, artwork_changed, text_dirty
):
    from tldw_chatbook.Character_Chat.character_events import CharacterCardChanged

    app, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    path = tmp_path / "mouth.png"
    path.write_bytes(png("green"))
    assert await controller.handle(
        CharacterPerformanceRequested("import", role=FRAME_ROLES[1]), path=str(path)
    )
    draft = controller.draft
    if text_dirty:
        editor._area("description").text = "Keep my unsaved description"
    await Pilot(app).pause()
    record = db.get_character_card_by_id(character_id)
    update = (
        {"image": png("blue")} if artwork_changed else {"description": "External text"}
    )
    assert db.update_character_card(character_id, update, record["version"])
    await screen._on_character_card_changed(CharacterCardChanged(character_id))
    if artwork_changed:
        assert controller.draft is None
    else:
        assert controller.draft is draft
        assert FRAME_ROLES[1] in draft.staged_roles
        if text_dirty:
            assert editor._area("description").text == "Keep my unsaved description"


@pytest.mark.asyncio
async def test_late_saved_source_check_keeps_replacement_draft(
    personas_editor_with_saved_character, monkeypatch
):
    import asyncio

    from tldw_chatbook.Character_Chat.portrait_performance import PerformanceConflict

    _, screen, _, _, _ = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    entered, release = asyncio.Event(), asyncio.Event()

    async def changed_source(*args):
        entered.set()
        await release.wait()
        raise PerformanceConflict("Saved artwork changed")

    monkeypatch.setattr(controller, "_source_current", changed_source)
    check = asyncio.create_task(controller.check_saved_source())
    await entered.wait()
    controller.discard()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    replacement = controller.draft
    release.set()
    await check
    assert controller.draft is replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("artwork_changed", [False, True])
@pytest.mark.parametrize("stage", ["before", "during"])
async def test_saved_source_check_waits_for_character_save(
    personas_editor_with_saved_character, monkeypatch, artwork_changed, stage
):
    import asyncio

    _, screen, db, character_id, _ = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    draft = controller.draft
    entered, release = asyncio.Event(), asyncio.Event()
    native = controller._native

    async def held_read(*args, **kwargs):
        result = await native(*args, **kwargs)
        entered.set()
        await release.wait()
        return result

    if stage == "before":
        screen._character_save_inflight = True
    else:
        monkeypatch.setattr(controller, "_native", held_read)
    check = asyncio.create_task(controller.check_saved_source())
    try:
        if stage == "during":
            await entered.wait()
            screen._character_save_inflight = True
            release.set()
        await asyncio.sleep(0.06)
        controller._check_context()
        assert not check.done() and controller.draft is draft
        record = db.get_character_card_by_id(character_id)
        update = (
            {"image": png("blue")} if artwork_changed else {"description": "Saved text"}
        )
        assert db.update_character_card(character_id, update, record["version"])
    finally:
        screen._character_save_inflight = False
        release.set()
        await check
    assert (controller.draft is None) == artwork_changed
    if not artwork_changed:
        assert controller.draft is draft


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["character", "kind", "runtime"])
async def test_external_change_rechecks_selection_after_source_read(
    personas_editor_with_saved_character, monkeypatch, change
):
    import asyncio
    from dataclasses import replace

    from tldw_chatbook.Character_Chat.character_events import CharacterCardChanged

    _, screen, _, character_id, _ = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    entered, release = asyncio.Event(), asyncio.Event()
    reloads, notices = [], []

    async def held_check():
        entered.set()
        await release.wait()
        controller.discard()

    async def reload(*args, **kwargs):
        reloads.append(args)

    monkeypatch.setattr(controller, "check_saved_source", held_check)
    monkeypatch.setattr(screen, "_select_character", reload)
    monkeypatch.setattr(screen, "_notify", lambda *args: notices.append(args))
    pending = asyncio.create_task(
        screen._on_character_card_changed(CharacterCardChanged(character_id))
    )
    await entered.wait()
    updates = {
        "character": {"selected_entity_id": str(character_id + 1)},
        "kind": {"selected_entity_kind": "persona"},
        "runtime": {"runtime_source": "server"},
    }
    screen.state = replace(screen.state, **updates[change])
    release.set()
    await pending
    assert not reloads and not notices
    assert str(character_id) not in screen._console_changed_character_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("artwork_changed", [False, True])
@pytest.mark.parametrize("stale_session", [False, True])
async def test_actual_save_reconciliation_preserves_only_same_source_draft(
    personas_editor_with_saved_character,
    tmp_path,
    monkeypatch,
    artwork_changed,
    stale_session,
):
    import asyncio

    from tldw_chatbook.UI.CCP_Modules import ccp_character_handler

    _, screen, db, character_id, editor = saved_source(
        personas_editor_with_saved_character
    )
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    path = tmp_path / "pose.png"
    path.write_bytes(png("green"))
    assert await controller.handle(
        CharacterPerformanceRequested("import", role=FRAME_ROLES[1]), path=str(path)
    )
    draft = controller.draft
    record = db.get_character_card_by_id(character_id)
    update = (
        {"image": png("blue")} if artwork_changed else {"description": "Saved text"}
    )
    assert db.update_character_card(character_id, update, record["version"])
    monkeypatch.setattr(
        ccp_character_handler,
        "fetch_character_by_id",
        lambda _db, character_id: db.get_character_card_by_id(character_id),
    )
    screen._character_save_inflight = True
    if stale_session:
        screen._character_editor_generation += 1
    generation = screen._character_editor_generation
    pending = asyncio.create_task(controller.check_saved_source())
    await asyncio.sleep(0.06)
    try:
        await screen._after_character_save(str(character_id), record["name"])
    finally:
        screen._character_save_inflight = False
        await pending
    controller._check_context()
    assert screen._character_editor_generation == generation + 1
    assert (controller.draft is None) == (artwork_changed or stale_session)
    if not artwork_changed and not stale_session:
        assert controller.draft is draft and FRAME_ROLES[1] in draft.staged_roles
        assert controller._current(controller._authority)
        assert editor.visual_identity_session_token == controller._authority.identity[5]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["refresh", "import"])
async def test_invalid_saved_source_retires_draft_on_every_verification_path(
    personas_editor_with_saved_character, monkeypatch, tmp_path, action
):
    from tldw_chatbook.UI.Persona_Modules import portrait_performance

    _, screen, _, _, _ = saved_source(personas_editor_with_saved_character)
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))

    def invalid_source(*args, **kwargs):
        raise ValueError("portrait_performance_source_reference_invalid")

    monkeypatch.setattr(
        portrait_performance, "capture_performance_source", invalid_source
    )
    if action == "refresh":
        await controller.check_saved_source()
    else:
        path = tmp_path / "pose.png"
        path.write_bytes(png())
        assert not await controller.handle(
            CharacterPerformanceRequested("import", role=FRAME_ROLES[1]), path=str(path)
        )
    assert controller.draft is None


@pytest.mark.asyncio
async def test_corrupt_optional_regions_keep_manual_import_and_remove_available(
    personas_editor_with_saved_character, tmp_path
):
    from tldw_chatbook.Character_Chat.portrait_compositing import (
        PixelRect,
        PortraitCompositionRecipe,
        prepared_base_pixel_sha256,
    )
    from tldw_chatbook.Character_Chat.portrait_performance import (
        capture_performance_source,
        normalize_performance_frames,
    )
    from tldw_chatbook.Character_Chat.portrait_performance_authoring import (
        performance_reference,
    )

    _, screen, db, cid, _ = saved_source(personas_editor_with_saved_character)
    source, data = capture_performance_source(
        db, character_id=cid, requested_state="idle"
    )
    base = performance_reference(data, source.source_sha256).content
    recipe = PortraitCompositionRecipe(
        1,
        12,
        12,
        prepared_base_pixel_sha256(base),
        PixelRect(1, 1, 3, 3),
        PixelRect(8, 1, 3, 3),
        PixelRect(4, 8, 4, 3),
        True,
    )
    db.save_character_portrait_regions(source, recipe, expected_revision=0)
    frames = normalize_performance_frames({role: png() for role in FRAME_ROLES})
    db.apply_character_portrait_performance(source, frames, expected_revision=0)
    with db.transaction() as cursor:
        cursor.execute("UPDATE character_portrait_regions SET source_ref_json='null'")
    controller = screen._portrait_performance()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    assert controller.draft.frames() == frames and controller._regions is None
    path = tmp_path / "manual.png"
    path.write_bytes(png("blue"))
    assert await controller.handle(
        CharacterPerformanceRequested("import", role="small"), path=str(path)
    )
    assert await controller.handle(CharacterPerformanceRequested("apply"))
    assert await controller.handle(CharacterPerformanceRequested("remove"))
    assert not db.get_character_portrait_performance(
        character_id=cid, expression_key="neutral"
    ).active


@pytest.mark.asyncio
async def test_performance_editor_saved_expressions_order_tooltips_and_dirty_guard(
    personas_editor_with_saved_character, tmp_path
):
    from textual.widgets import Input, Select

    app, screen, _db, _cid, editor = saved_source(personas_editor_with_saved_character)
    view = editor.query_one(PortraitPerformanceEditor)
    view.query_one(Collapsible).collapsed = False
    controller = screen._portrait_performance()

    # Verify linear task flow order in DOM:
    # Expression & Regions -> Generate/Import -> Preview & Speech -> Review & Apply
    ordered_ids = [
        widget.id
        for widget in view.query("*")
        if widget.id
        in {
            "portrait-performance-source-select",
            "portrait-performance-prepare",
            "portrait-performance-regions",
            "portrait-performance-generate",
            "portrait-performance-regenerate",
            "portrait-performance-import",
            "portrait-performance-preview-mode",
            "portrait-performance-sample",
            "portrait-performance-review",
            "portrait-performance-apply",
        }
    ]
    assert ordered_ids == [
        "portrait-performance-source-select",
        "portrait-performance-prepare",
        "portrait-performance-regions",
        "portrait-performance-generate",
        "portrait-performance-regenerate",
        "portrait-performance-import",
        "portrait-performance-preview-mode",
        "portrait-performance-sample",
        "portrait-performance-review",
        "portrait-performance-apply",
    ]

    # Every disabled button must carry a non-empty disabled-reason tooltip (F-037).
    for btn in view.query(Button):
        if btn.disabled:
            assert btn.tooltip, f"Disabled button {btn.id} missing tooltip"

    # Saved expression Select populates options and toggles custom fallback input.
    source_select = view.query_one("#portrait-performance-source-select", Select)
    custom_input = view.query_one("#portrait-performance-source", Input)
    assert not custom_input.display
    view.set_saved_expressions(["happy", "sad"])
    source_select.value = "happy"
    await Pilot(app).pause()
    assert view.selected_source_expression() == "happy"
    assert not custom_input.display

    source_select.value = "__custom__"
    await Pilot(app).pause()
    assert custom_input.display
    custom_input.value = "custom:wink"
    assert view.selected_source_expression() == "custom:wink"

    # Updating saved expressions while __custom__ is selected must not clobber custom input.
    view.set_saved_expressions(["happy", "sad", "surprised"])
    await Pilot(app).pause()
    assert source_select.value == "__custom__"
    assert custom_input.display
    assert custom_input.value == "custom:wink"

    # Reset must clear prior character's saved expressions and return selector to idle.
    view.reset()
    await Pilot(app).pause()
    assert view._saved_expressions == ()
    assert source_select.value == "idle"
    assert not custom_input.display
    assert view.selected_source_expression() == "idle"

    # Dirty / unsaved draft tracking lifecycle on controller.
    assert not controller.has_unsaved_draft()
    assert not controller.is_dirty()
    assert await controller.handle(CharacterPerformanceRequested("prepare"))
    assert not controller.has_unsaved_draft()

    # Disabled buttons after prepare still explain their prerequisites.
    for btn in view.query(Button):
        if btn.disabled:
            assert btn.tooltip, f"Disabled button {btn.id} missing tooltip after prepare"

    # Importing a mismatched dimension frame yields humanized error text.
    path = tmp_path / "pose.png"
    path.write_bytes(png())
    assert await controller.handle(
        CharacterPerformanceRequested("import", role="rest"), path=str(path)
    )
    assert controller.has_unsaved_draft() and controller.is_dirty()

    bad = tmp_path / "bad.png"
    bad.write_bytes(png(size=(13, 12)))
    assert not await controller.handle(
        CharacterPerformanceRequested("import", role="small"), path=str(bad)
    )
    status_text = str(view.query_one("#portrait-performance-status", Static).renderable)
    assert "dimensions" in status_text.lower()
    assert "portrait_performance_" not in status_text

    # Stage remaining roles, apply -> clean again.
    for role in FRAME_ROLES[1:]:
        assert await controller.handle(
            CharacterPerformanceRequested("import", role=role), path=str(path)
        )
    assert controller.has_unsaved_draft()
    assert await controller.handle(CharacterPerformanceRequested("apply"))
    assert not controller.has_unsaved_draft()
    assert not controller.is_dirty()

    # Clearing a slot dirties draft again; cancel clears it.
    assert await controller.handle(CharacterPerformanceRequested("clear", role="open"))
    assert controller.has_unsaved_draft()
    await controller.handle(CharacterPerformanceRequested("cancel"))
    assert not controller.has_unsaved_draft()
