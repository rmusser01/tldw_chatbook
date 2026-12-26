"""Mounted Workbench coverage for pack-ready actor creation."""

# Imported pytest fixtures are intentionally rebound as test parameters.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image
from textual.widgets import Button, Input, Select, Static, TextArea
from textual.widgets._select import SelectCurrent

from Tests.UI.test_personas_workbench import (
    PersonasTestApp,
    StyledPersonasTestApp,
    _mounted as _workbench_mounted,
    stub_characters as _stub_characters,  # noqa: F401 - registers fixture
    stub_scope_service as _stub_scope_service,  # noqa: F401 - registers fixture
)
from Tests.UI.roleplay_frame_harness import (
    fake_file_picker,
    start_new,
    wait_for_chooser,
    wait_until,
)
from tldw_chatbook.Actor_Packs.creation import (
    ActorPackCreationError,
    ActorPackCreationResult,
)
from tldw_chatbook.UI.Screens import personas_screen as personas_screen_module
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)


# TASK-47109: these tests mount Roleplay, whose config reads fail closed under
# the per-test TLDW_CONFIG_PATH redirect (RecoveryRequired:
# raw_source_selection_changed), as TASK-45970 found for the Watchlists files.
# None selects a config of its own, so they keep the collection-time profile.
pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def _mounted(pilot):
    """Return a Personas screen after its initial loading overlay has settled."""

    screen = await _workbench_mounted(pilot)
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    return screen


def _portrait_bytes(color: tuple[int, int, int, int] = (20, 40, 60, 255)) -> bytes:
    portrait = BytesIO()
    Image.new("RGBA", (2, 2), color).save(portrait, format="PNG")
    return portrait.getvalue()


def _character_rows() -> list[dict[str, object]]:
    return [
        {
            "id": 7,
            "name": "Portrait Host",
            "image": _portrait_bytes(),
            "version": 3,
            "deleted": 0,
        },
        {"id": 8, "name": "No Portrait", "image": None, "version": 1},
    ]


async def test_new_actor_pack_is_distinct_and_reuses_character_editor(
    mock_app_instance, _stub_characters
) -> None:
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()

        assert screen.query_one("#ccp-character-editor-view").display is True
        assert "New Character Actor Pack" in str(
            screen.query_one("#personas-char-editor-title", Static).renderable
        )
        portrait = screen.query_one("#personas-char-editor-pack-status", Static)
        assert portrait.display is True
        assert "Portrait required" in str(portrait.renderable)
        assert pilot.app.focused is not None
        assert pilot.app.focused.id == "personas-char-editor-name"

        await screen._begin_create_character()
        assert "Character Editor" in str(
            screen.query_one("#personas-char-editor-title", Static).renderable
        )
        assert portrait.display is False


async def test_an_actor_pack_picked_in_the_one_import_says_when_packs_are_unavailable(
    mock_app_instance, _stub_characters, monkeypatch, tmp_path
) -> None:
    """Frame slice B2b: the one Import takes Actor Packs (dev had a separate
    Import Actor Pack button); the review flow's own refusal still speaks."""
    mock_app_instance.actor_pack_import_controller = None
    mock_app_instance.actor_pack_import_service = None
    fake_file_picker(monkeypatch, tmp_path / "incoming.tldw-actor-pack")
    app = PersonasTestApp(mock_app_instance)
    notifications: list[tuple[str, str]] = []
    app.notify = lambda message, severity="information", **_: notifications.append(
        (str(message), severity)
    )
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        assert not screen.query("#personas-library-import-actor-pack")
        import_button = screen.query_one("#personas-library-import", Button)
        # The interim Import… on the rail's title row (frame slice B2b, D2).
        assert str(import_button.label) == "Import…"
        await pilot.click("#personas-library-import")
        await wait_until(
            pilot,
            lambda: bool(notifications) and not screen._io_dialog_active,
            what="the refusal",
        )

        assert notifications[-1] == ("Actor Pack import is unavailable.", "error")


async def test_persona_actor_pack_uses_labelled_local_portrait_selector(
    mock_app_instance, _stub_characters, _stub_scope_service
) -> None:
    mock_app_instance.chachanotes_db = SimpleNamespace(
        list_character_cards=Mock(return_value=_character_rows())
    )
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await start_new(pilot, "persona:portrait")
        await pilot.pause()

        assert "New Persona Actor Pack" in str(
            screen.query_one("#personas-editor-title", Static).renderable
        )
        portrait = screen.query_one("#personas-editor-pack-portrait")
        assert portrait.display is True
        selector = screen.query_one("#personas-editor-character-portrait", Select)
        assert selector.value == 7
        assert "Portrait Host" in str(
            selector.query_one(SelectCurrent).query_one("#label", Static).renderable
        )
        assert pilot.app.focused is not None
        assert pilot.app.focused.id == "personas-editor-name"

        await screen._begin_create_profile()
        assert portrait.display is False
        assert selector.value is Select.NULL
        assert (
            "character_card_id"
            not in screen.query_one("#ccp-persona-editor-view").collect()
        )


async def test_persona_portrait_validation_runs_off_the_event_loop(
    mock_app_instance, _stub_characters, _stub_scope_service, monkeypatch
) -> None:
    mock_app_instance.chachanotes_db = SimpleNamespace(
        list_character_cards=Mock(return_value=_character_rows())
    )
    main_thread = threading.get_ident()
    validation_threads: list[int] = []
    release = threading.Event()

    def validate(*args, **kwargs):
        validation_threads.append(threading.get_ident())
        release.wait(timeout=2)

    monkeypatch.setattr(personas_screen_module, "validate_actor_portrait", validate)
    timer = threading.Timer(0.1, release.set)
    timer.start()
    app = PersonasTestApp(mock_app_instance)
    try:
        async with app.run_test() as pilot:
            screen = await _mounted(pilot)
            await pilot.click("#personas-mode-personas")
            await screen._begin_create_actor_pack()

            assert validation_threads
            assert all(thread_id != main_thread for thread_id in validation_threads)
    finally:
        release.set()
        timer.join(timeout=2)


async def test_server_persona_actor_pack_explains_local_copy_requirement(
    mock_app_instance, _stub_characters, _stub_scope_service
) -> None:
    app = PersonasTestApp(mock_app_instance)
    notifications: list[tuple[str, str, float | None]] = []
    app.notify = lambda message, severity="information", timeout=None, **_: (
        notifications.append((str(message), severity, timeout))
    )
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await screen.handle_runtime_backend_changed("server")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        # Frame slice B2b: the New chooser lists the variant, disabled with
        # its reason; dev showed an enabled New Actor Pack button here.
        await pilot.press("ctrl+n")
        options = await wait_for_chooser(pilot)
        assert options.get_option("persona:portrait").disabled
        await pilot.press("escape")
        await pilot.pause()
        await screen._begin_create_actor_pack()

        assert notifications[-1] == ("Save a local copy first", "warning", None)
        assert not list(screen.query("#ccp-persona-editor-view"))


@pytest.mark.parametrize("size", [(80, 24), (160, 48)])
async def test_actor_pack_action_is_keyboard_focusable_inside_supported_layouts(
    mock_app_instance, _stub_characters, size: tuple[int, int]
) -> None:
    app = StyledPersonasTestApp(mock_app_instance)
    async with app.run_test(size=size) as pilot:
        screen = await _mounted(pilot)
        # Frame slice B2b: the Actor Pack create is "From a portrait" in the
        # New chooser, reached from + New (dev had its own toolbar button).
        button = screen.query_one("#personas-library-new", Button)
        assert button.region.width > 0 and button.region.height > 0
        assert button.region.right <= size[0]
        button.focus()
        await pilot.pause()
        assert pilot.app.focused is button
        await pilot.press("enter")
        options = await wait_for_chooser(pilot)
        assert not options.get_option("character:portrait").disabled
        await pilot.press("escape")
        await pilot.pause()


async def test_character_actor_pack_save_uses_atomic_creation_service_once(
    mock_app_instance, _stub_characters, monkeypatch
) -> None:
    service = Mock()
    service.create_character.return_value = ActorPackCreationResult(
        "character", "77", "123e4567-e89b-42d3-a456-426614174000"
    )
    mock_app_instance.actor_pack_creation_service = service
    monkeypatch.setattr(
        personas_screen_module.ccp_character_handler,
        "fetch_character_by_id",
        lambda _db, actor_id: {
            "id": int(actor_id),
            "name": "Pack Hero",
            "version": 1,
            "image": _character_rows()[0]["image"],
        },
    )
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        assert screen._actor_pack_session is not None
        assert screen._edit_mode == "create"
        screen.query_one("#personas-char-editor-name", Input).value = "Pack Hero"
        screen.query_one(
            "#personas-char-editor-first-message", TextArea
        ).text = "Welcome"
        editor.set_avatar_image(_character_rows()[0]["image"])
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        await app.workers.wait_for_complete()
        await pilot.pause()

        service.create_character.assert_called_once()
        kwargs = service.create_character.call_args.kwargs
        assert kwargs["portrait_name"] == "portrait.png"
        assert kwargs["portrait_bytes"] == _character_rows()[0]["image"]
        request = service.create_character.call_args.args[0]
        assert "image" not in request
        assert request["first_message"] == "Welcome"
        assert "first_mes" not in request
        assert "Portable UUID:" in str(
            screen.query_one("#personas-char-editor-pack-status", Static).renderable
        )


async def test_persona_actor_pack_save_pins_selected_portrait_identity(
    mock_app_instance, _stub_characters, _stub_scope_service
) -> None:
    rows = _character_rows()
    mock_app_instance.chachanotes_db = SimpleNamespace(
        list_character_cards=Mock(return_value=rows)
    )
    service = Mock()
    service.create_persona.return_value = ActorPackCreationResult(
        "persona", "local-pack", "223e4567-e89b-42d3-a456-426614174000"
    )
    mock_app_instance.actor_pack_creation_service = service
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await start_new(pilot, "persona:portrait")
        await pilot.pause()
        screen.query_one("#personas-editor-name", Input).value = "Pack Guide"
        await pilot.pause()
        await pilot.click("#personas-editor-save")
        await app.workers.wait_for_complete()
        await pilot.pause()

        service.create_persona.assert_called_once()
        args, kwargs = service.create_persona.call_args
        assert args[0]["character_card_id"] == 7
        assert kwargs["source"] == "local"
        assert kwargs["expected_portrait_revision"] == 3
        assert (
            kwargs["expected_portrait_sha256"]
            == hashlib.sha256(rows[0]["image"]).hexdigest()
        )
        assert "Portable UUID:" in str(
            screen.query_one("#personas-editor-pack-status", Static).renderable
        )


async def test_navigation_signals_and_drains_pack_creation_before_continuing(
    mock_app_instance, _stub_characters
) -> None:
    started = threading.Event()
    finished = threading.Event()
    cancel_observed = threading.Event()
    calls = 0

    def create_character(*args, cancel_requested, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        # Bounds only the wait for the drain's cancel (TASK-47508 review r1:
        # 0.75 s missed it under load); the cancel still has to be observed.
        deadline = time.monotonic() + 10
        while not cancel_requested() and time.monotonic() < deadline:
            threading.Event().wait(0.005)
        finished.set()
        if cancel_requested():
            cancel_observed.set()
        raise ActorPackCreationError("actor_pack_creation_cancelled")

    mock_app_instance.actor_pack_creation_service = SimpleNamespace(
        create_character=create_character
    )
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Cancelled"
        editor.set_avatar_image(_character_rows()[0]["image"])
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        await wait_until(pilot, started.is_set, timeout=10, what="the pack save")
        await pilot.click("#personas-char-editor-save")
        for _ in range(20):
            if calls > 1:
                break
            await asyncio.sleep(0.01)

        # The draft asks at once; its Discard cancels the creation too.
        app.push_screen_wait = AsyncMock(return_value="discard")
        continued: list[bool] = []

        async def continuation() -> None:
            assert finished.is_set()
            continued.append(True)

        await screen._run_guarded(continuation)
        await app.workers.wait_for_complete()
        assert app.push_screen_wait.await_count == 1
        assert calls == 1
        assert cancel_observed.is_set()
        assert continued == [True]
        assert screen._actor_pack_operation_task is None


async def test_declined_dirty_navigation_preserves_actor_pack_draft(
    mock_app_instance, _stub_characters
) -> None:
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        session = screen._actor_pack_session
        screen.state.has_unsaved_changes = True

        async def decline() -> bool:
            return False

        screen._confirm_discard_unsaved = decline
        continued: list[bool] = []

        async def continuation() -> None:
            continued.append(True)

        await screen._run_guarded(continuation)
        await app.workers.wait_for_complete()
        assert continued == []
        assert screen._actor_pack_session is session


async def test_stale_editor_session_is_rejected_before_pack_service_call(
    mock_app_instance, _stub_characters, _stub_scope_service
) -> None:
    rows = _character_rows()
    mock_app_instance.chachanotes_db = SimpleNamespace(
        list_character_cards=Mock(return_value=rows)
    )
    service = Mock()
    mock_app_instance.actor_pack_creation_service = service
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await start_new(pilot, "persona:portrait")
        await pilot.pause()
        editor = screen.query_one("#ccp-persona-editor-view")
        editor.load_persona({}, runtime_source="local")
        screen.query_one("#personas-editor-name", Input).value = "Stale"
        screen.post_message(
            personas_screen_module.PersonaProfileSaveRequested(
                {"name": "Stale", "character_card_id": 7}
            )
        )
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert service.create_persona.call_count == 0


async def test_stale_pack_result_does_not_reconcile_into_newer_editor_authority(
    mock_app_instance, _stub_characters, monkeypatch
) -> None:
    started = threading.Event()
    release = threading.Event()

    def create_character(*args, **kwargs):
        started.set()
        release.wait(timeout=3)
        return ActorPackCreationResult(
            "character", "88", "323e4567-e89b-42d3-a456-426614174000"
        )

    mock_app_instance.actor_pack_creation_service = SimpleNamespace(
        create_character=create_character
    )
    monkeypatch.setattr(
        personas_screen_module.ccp_character_handler,
        "fetch_character_by_id",
        lambda _db, actor_id: {
            "id": int(actor_id),
            "name": "Stale result",
            "version": 1,
            "image": _character_rows()[0]["image"],
        },
    )
    app = PersonasTestApp(mock_app_instance)
    notifications: list[tuple[str, str]] = []
    app.notify = lambda message, severity="information", **_: notifications.append(
        (str(message), severity)
    )
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        refresh = AsyncMock()
        screen.character_handler.refresh_character_list = refresh
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Stale result"
        editor.set_avatar_image(_character_rows()[0]["image"])
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        screen._actor_pack_generation += 1
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "Portable UUID:" not in str(
            screen.query_one("#personas-char-editor-pack-status", Static).renderable
        )
        refresh.assert_awaited_once()
        assert screen.state.selected_entity_id is None
        assert screen._actor_pack_session is None
        assert notifications[-1] == (
            "Actor Pack created in background.",
            "information",
        )


async def test_a_pack_committed_while_personas_is_removed_reports_it_once(
    mock_app_instance, _stub_characters
) -> None:
    """TASK-47508: a character Actor Pack whose create returns while Personas
    is being removed (children dropped, not yet unmounted; the leave here is a
    raw pop, since app navigation joins this worker first). With its editor
    gone the result is stale, so the commit refreshes the character list,
    whose loading overlay looked up its dropped ``.loading-text``:
    ``NoMatches`` under the create worker (default ``exit_on_error``), and the
    app ended before saying the pack was created."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

    started, release, hold = threading.Event(), threading.Event(), asyncio.Event()
    calls: list[str] = []

    def create_character(request, *args, **kwargs):
        calls.append(str(request.get("name")))
        started.set()
        release.wait(timeout=10)
        return ActorPackCreationResult(
            "character", "88", "423e4567-e89b-42d3-a456-426614174000"
        )

    mock_app_instance.actor_pack_creation_service = SimpleNamespace(
        create_character=create_character
    )
    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Left behind"
        editor.set_avatar_image(_character_rows()[0]["image"])
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        try:
            await until(started.is_set, "the pack's create never began")
            (worker,) = [
                w for w in app.workers if w.group == "personas-actor-pack-create"
            ]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(".loading-text")
                and not screen.query(PersonasCharacterEditorWidget),
                "the loading text and the editor never left",
            )
            notifications.clear()
            release.set()
            await until(lambda: worker.is_finished, "the create never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert calls == ["Left behind"]
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == ["Actor Pack created in background."]
        assert app.is_running


async def test_runtime_source_change_fences_inflight_portrait_inventory(
    mock_app_instance, _stub_characters, _stub_scope_service
) -> None:
    started = threading.Event()
    release = threading.Event()

    def list_cards(**kwargs):
        started.set()
        release.wait(timeout=3)
        return _character_rows()

    mock_app_instance.chachanotes_db = SimpleNamespace(list_character_cards=list_cards)
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        opening = asyncio.create_task(screen._begin_create_actor_pack())
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        await screen.handle_runtime_backend_changed("server")
        release.set()
        await opening

        assert screen._actor_pack_session is None
        assert not list(screen.query("#ccp-persona-editor-view"))


@pytest.mark.parametrize("held", ["list", "validation"])
async def test_leaving_after_discard_while_portraits_load_keeps_the_app(
    mock_app_instance, _stub_characters, _stub_scope_service, monkeypatch, held
) -> None:
    """TASK-47109: New > Persona Actor Pack over a typed persona draft,
    Discard, then the user leaves Personas while the portrait Characters are
    listed or validated (each off the loop). Navigation joins only save
    owners, so the screen is removed under the guard's worker (default
    ``exit_on_error``). A step that returned while the screen was being
    removed (children dropped, not yet unmounted) reached the cached editor
    (``is_mounted`` never resets), whose dropped fields raised ``NoMatches``
    and ended the app. Without a cached editor the same resume showed a stray
    "Couldn't open this Personas view" toast."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
    from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
        RoleplayDraftNavigationDialog,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
        PersonasInspectorPane,
    )

    armed, entered, left = threading.Event(), threading.Event(), threading.Event()
    release, hold = threading.Event(), asyncio.Event()
    late_validations: list[int] = []

    def park(step: str) -> None:
        if held == step and armed.is_set() and not entered.is_set():
            entered.set()
            release.wait(5)

    def list_cards(**kwargs):
        park("list")
        return _character_rows()

    validate = personas_screen_module.validate_actor_portrait

    def held_validate(*args, **kwargs):
        if left.is_set():
            late_validations.append(1)
        park("validation")
        return validate(*args, **kwargs)

    monkeypatch.setattr(personas_screen_module, "validate_actor_portrait", held_validate)

    mock_app_instance.chachanotes_db = SimpleNamespace(list_character_cards=list_cards)
    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        await start_new(pilot, "persona:blank")
        await pilot.press("N", "e", "w")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the typed draft"
        )
        await start_new(pilot, "persona:portrait")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, RoleplayDraftNavigationDialog)
            and bool(app.screen.query("#roleplay-draft-discard-continue")),
            what="the unsaved-changes guard",
        )
        armed.set()
        assert await pilot.click("#roleplay-draft-discard-continue")
        # From here a portrait thread may be parked: every exit releases it.
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            left.set()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            notifications.clear()
            release.set()
            await until(lambda: worker.is_finished, "the create never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert late_validations == []  # Nothing starts once Personas is left.
        assert app.is_running


async def test_leaving_during_the_kind_switch_after_discard_keeps_the_app(
    mock_app_instance, _stub_characters, _stub_scope_service, monkeypatch
) -> None:
    """TASK-47109: New > Character Actor Pack from Personas over a typed
    persona draft, Discard, then the user leaves Personas while the switch to
    Characters runs. On dev the switch itself looked up the dropped preview;
    with only the switch stopped, the continuation still started the pack,
    whose cached character editor (``is_mounted`` never resets) raised
    ``NoMatches``. Either way the guard's worker ended the app."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
    from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
        RoleplayDraftNavigationDialog,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
        PersonasInspectorPane,
    )

    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:blank")  # The editor is now cached.
        await pilot.click("#personas-mode-personas")
        await wait_until(
            pilot, lambda: screen.state.active_mode == "personas", what="Personas"
        )
        await start_new(pilot, "persona:blank")
        await pilot.press("N", "e", "w")
        await wait_until(
            pilot, lambda: screen.state.has_unsaved_changes, what="the typed draft"
        )
        await start_new(pilot, "character:portrait")
        await wait_until(
            pilot,
            lambda: isinstance(app.screen, RoleplayDraftNavigationDialog)
            and bool(app.screen.query("#roleplay-draft-discard-continue")),
            what="the unsaved-changes guard",
        )
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        reset = screen.preview.reset

        async def held_reset(*args, **kwargs):
            await reset(*args, **kwargs)
            parked.set()
            await gate.wait()

        monkeypatch.setattr(screen.preview, "reset", held_reset)
        assert await pilot.click("#roleplay-draft-discard-continue")
        try:
            await until(parked.is_set, "the switch never reached its await")
            (worker,) = [w for w in app.workers if w.group == "personas-guard"]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            notifications.clear()
            gate.set()
            await until(lambda: worker.is_finished, "the create never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert screen._actor_pack_session is None
        assert app.is_running


async def test_leaving_while_the_persona_pack_draft_is_discarded_keeps_quiet(
    mock_app_instance, _stub_characters, _stub_scope_service, monkeypatch
) -> None:
    """TASK-47109 review: after the portrait checks, New > Persona Actor Pack
    still awaits the editor's draft cleanup before filling the editor. Left
    there, it filled the removed editor; the ``NoMatches`` reached the New
    chooser's worker, which showed "Could not start a new persona." after
    the user had gone (fatal instead under the Discard guard's worker)."""
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
    from tldw_chatbook.Widgets.Persona_Widgets.personas_inspector_pane import (
        PersonasInspectorPane,
    )

    mock_app_instance.chachanotes_db = SimpleNamespace(
        list_character_cards=Mock(return_value=_character_rows())
    )
    app = PersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, *_args, **_kwargs: notifications.append(str(message))
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await pilot.click("#personas-mode-personas")
        await pilot.pause()
        parked, gate, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        discard = screen._discard_persona_visual_authoring_async

        async def held_discard():
            await discard()
            parked.set()
            await gate.wait()

        monkeypatch.setattr(screen, "_discard_persona_visual_authoring_async", held_discard)
        await start_new(pilot, "persona:portrait", until=parked.is_set)
        try:
            (worker,) = [
                w for w in app.workers if "_new_chooser_worker" in w.description
            ]
            hold_exit(screen.query_one(AppFooterStatus), hold)
            app.pop_screen()
            await until(
                lambda: not screen.query(PersonasInspectorPane),
                "the inspector never left",
            )
            notifications.clear()
            gate.set()
            await until(lambda: worker.is_finished, "the create never finished")
        finally:
            gate.set()
            hold.set()
        await until(lambda: not screen.is_attached, "Personas never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert notifications == []
        assert screen._actor_pack_session is None
        assert app.is_running


async def test_cancel_signals_and_drains_owned_pack_operation(
    mock_app_instance, _stub_characters
) -> None:
    started = threading.Event()
    cancelled = threading.Event()

    def create_character(*args, cancel_requested, **kwargs):
        started.set()
        while not cancel_requested():
            threading.Event().wait(0.005)
        cancelled.set()
        raise ActorPackCreationError("actor_pack_creation_cancelled")

    mock_app_instance.actor_pack_creation_service = SimpleNamespace(
        create_character=create_character
    )
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Cancel me"
        editor.set_avatar_image(_character_rows()[0]["image"])
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()

        async def confirm() -> bool:
            return True

        screen._confirm_discard_unsaved = confirm
        await pilot.click("#personas-char-editor-cancel")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert cancelled.is_set()
        assert screen._actor_pack_operation_task is None
        assert screen._actor_pack_session is None
        assert screen.query_one("#ccp-character-editor-view").display is False


async def test_pack_error_copy_is_plain_text_and_path_free(
    mock_app_instance, _stub_characters
) -> None:
    service = Mock()
    service.create_character.side_effect = ActorPackCreationError(
        "actor_pack_creation_failed", user_message="/Users/private/portrait.png"
    )
    mock_app_instance.actor_pack_creation_service = service
    app = StyledPersonasTestApp(mock_app_instance)
    notifications: list[str] = []
    app.notify = lambda message, **_: notifications.append(str(message))
    async with app.run_test(size=(80, 24)) as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Private"
        editor.set_avatar_image(_character_rows()[0]["image"])
        status = screen.query_one("#personas-char-editor-pack-status", Static)
        assert status.region.width > 0 and status.region.height > 0
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        await app.workers.wait_for_complete()

        assert notifications[-1] == "Actor Pack creation failed."
        assert "/Users" not in notifications[-1]


async def test_portrait_change_during_commit_signals_authority_and_skips_reconcile(
    mock_app_instance, _stub_characters, tmp_path
) -> None:
    started = threading.Event()
    authority_lost = threading.Event()

    def create_character(*args, cancel_requested, authority_guard, **kwargs):
        started.set()
        deadline = time.monotonic() + 1
        while (
            authority_guard() and not cancel_requested() and time.monotonic() < deadline
        ):
            threading.Event().wait(0.005)
        if not authority_guard() or cancel_requested():
            authority_lost.set()
        raise ActorPackCreationError("actor_pack_creation_authority_changed")

    mock_app_instance.actor_pack_creation_service = SimpleNamespace(
        create_character=create_character
    )
    replacement = tmp_path / "replacement.png"
    replacement.write_bytes(_portrait_bytes((80, 10, 20, 255)))
    app = PersonasTestApp(mock_app_instance)
    async with app.run_test() as pilot:
        screen = await _mounted(pilot)
        await start_new(pilot, "character:portrait")
        await pilot.pause()
        editor = screen.query_one(PersonasCharacterEditorWidget)
        screen.query_one("#personas-char-editor-name", Input).value = "Changing"
        editor.set_avatar_image(_portrait_bytes())
        await pilot.pause()
        await pilot.click("#personas-char-editor-save")
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()

        await screen._stage_character_avatar_from_path(str(replacement))
        await app.workers.wait_for_complete()
        assert authority_lost.is_set()
        assert "Portable UUID:" not in str(
            screen.query_one("#personas-char-editor-pack-status", Static).renderable
        )
