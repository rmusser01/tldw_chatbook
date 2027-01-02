"""Conversation settings waits for its exact finite context owner."""

import asyncio
from types import SimpleNamespace

import pytest

from Tests.Backup_Recovery.test_finite_db_retirement import worker_leases
from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.UI.console_controller_stubs import context_spend_for_test
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
    ConsoleSettingsContextEstimate,
)
from tldw_chatbook.UI.Console_Modules import console_spend_projection as spend
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = pytest.mark.bootstrap_profile


def _screen(tmp_path, monkeypatch):
    database, store, controller, _ = _controller(
        tmp_path,
        initial_settings=ConsoleSessionSettings(
            provider="llama_cpp", model="test-model"
        ),
    )
    store.active_session_id = "session-1"
    store.append_message(
        "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
    )
    screen = ChatScreen.__new__(ChatScreen)
    pushed, tasks = [], []

    async def push(modal, **_kwargs):
        pushed.append(modal)

    def schedule(operation, **_kwargs):
        task = asyncio.create_task(operation)
        tasks.append(task)
        return task

    async def models(*_args, **_kwargs):
        return {"llama_cpp": ["test-model"]}

    monkeypatch.setattr(
        ChatScreen,
        "app",
        property(lambda self: SimpleNamespace(push_screen=push, screen_stack=[self])),
    )
    screen.app_instance = SimpleNamespace()
    screen._ensure_console_chat_store = lambda: store
    screen._ensure_console_chat_controller = lambda: controller
    screen._ensure_console_provider_gateway = lambda: SimpleNamespace(
        resolve_context_window=lambda _settings: 4096
    )
    context_spend_for_test(screen)._console_settings_context_estimate_for_session = (
        lambda *_args, **_kwargs: ConsoleSettingsContextEstimate(10, 4096, "10 / 4k")
    )
    # This constructor-free fixture has no composer or runtime-owned launch.
    screen._context_spend._console_composer_or_none = lambda: None
    screen._context_spend._pending_launch = lambda: None
    screen._provider_readiness_app_config = lambda: {
        "api_settings": {"llama_cpp": {"api_url": "http://127.0.0.1:9099"}}
    }
    screen._global_chat_display_name = lambda: "Ada"
    screen._console_run_active = lambda: False
    screen._console_default_durability_state = lambda: None
    screen._providers_models_for_console_settings = models
    screen.run_worker = schedule

    async def refresh():
        return None

    screen._sync_native_console_chat_ui = refresh
    return database, store, controller, screen, pushed, tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["cold", "changed"])
async def test_settings_open_does_not_freeze_completion_on_pending_context(
    tmp_path, monkeypatch, prior
):
    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    try:
        if prior == "changed":
            snapshot = spend.ConsoleContextReadSnapshot.for_screen(screen, max_age=1)
            assert await snapshot.warm(controller, "session-1")
            store.append_message(
                "session-1",
                role=ConsoleMessageRole.USER,
                content="changed",
                persist=True,
            )
        assert await screen._open_console_settings() is True
        modal = pushed[0]
        assert modal._context_state.busy is False
        assert modal._context_operation_active() is False
        assert modal._can_save is True
    finally:
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["session", "payload", "binding", "controller", "deleted"]
)
async def test_settings_open_rejects_owner_changed_during_model_read(
    tmp_path, monkeypatch, change
):
    database, store, _unused_controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)

    async def models(*_args, **_kwargs):
        if change == "session":
            store.create_session(session_id="other")
            store.active_session_id = "other"
        elif change == "deleted":
            store.close_session("session-1")
        elif change == "payload":
            store.append_message(
                "session-1", role=ConsoleMessageRole.USER, content="new", persist=False
            )
        elif change == "binding":
            store.sessions()[0].conversation_binding_revision += 1
        else:
            screen._ensure_console_chat_controller = lambda: object()
        await asyncio.sleep(0)
        return {"llama_cpp": ["test-model"]}

    screen._providers_models_for_console_settings = models
    try:
        assert await screen._open_console_settings() is False
        assert pushed == []
    finally:
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
async def test_cancelled_settings_open_keeps_worker_owned_until_safe_retirement(
    tmp_path, monkeypatch
):
    import threading

    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    from Tests.Chat.test_console_memory_presence import _reset

    session = store.sessions()[0]
    row = store.messages_for_session(session.id)[0]
    controller._context_repository.insert_memory_selection(
        _reset(session.persisted_conversation_id, row.persisted_message_id)
    )
    original = store.persistence.get_message_versions

    def held(ids):
        result = original(ids)
        entered.set()
        try:
            assert release.wait(10)
            return result
        finally:
            exited.set()

    monkeypatch.setattr(store.persistence, "get_message_versions", held)
    opener = asyncio.create_task(screen._open_console_settings())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        opener.cancel()
        await asyncio.wait({opener}, timeout=0.05)
        assert not opener.done(), "Stock context opener detached a live read"
        assert worker_leases(database)
        assert pushed == []
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await opener
        assert await asyncio.to_thread(exited.wait, 5)
        for _ in range(200):
            if not worker_leases(database):
                break
            await asyncio.sleep(0.005)
        assert not worker_leases(database)
        assert pushed == []
        assert screen._console_context_read_snapshot.value is None
    finally:
        release.set()
        await asyncio.gather(opener, return_exceptions=True)
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
async def test_cold_context_modal_mounted_completion_controls_are_enabled(
    tmp_path, monkeypatch
):
    from textual.app import App
    from textual.widgets import Button

    database, _unused_store, _unused_controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    screen._console_default_readiness = None
    try:
        assert await screen._open_console_settings() is True
        modal = pushed[0]
        async with App().run_test(size=(140, 45)) as pilot:
            await pilot.app.push_screen(modal)
            await pilot.pause()
            assert not modal.query_one("#console-settings-save", Button).disabled
            assert not modal.query_one(
                "#console-settings-save-default", Button
            ).disabled
            assert not modal.query_one(
                "#console-settings-make-default", Button
            ).disabled
            assert not modal._context_operation_active()
    finally:
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
async def test_settings_open_rejects_chat_closed_during_actual_thinking_resolve(
    tmp_path, monkeypatch
):
    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    original = controller.provider_gateway.resolve_for_send

    async def held(selection):
        entered.set()
        await release.wait()
        return await original(selection)

    monkeypatch.setattr(controller.provider_gateway, "resolve_for_send", held)
    opener = asyncio.create_task(screen._open_console_settings())
    try:
        await entered.wait()
        store.close_session("session-1")
        release.set()
        assert await opener is False
        assert pushed == []
    finally:
        release.set()
        await asyncio.gather(opener, return_exceptions=True)
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["preparation", "context-read", "model-read"])
@pytest.mark.parametrize("change", ["sync", "stream"])
async def test_settings_open_survives_a_repaint_of_its_own_chat(
    tmp_path, monkeypatch, change, during
):
    """TASK-48907: repaint-only changes are not a new owner. A Console sync's
    first roleplay refresh and every streamed chunk move the display revision;
    either one dropped the user's open without a word."""
    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    reply = store.append_message(
        "session-1", role=ConsoleMessageRole.ASSISTANT, content="", persist=False
    )
    moved = []

    def repaint():
        before = store.display_projection_revision("session-1")
        if change == "sync":
            store.prepare_session_roleplay_projection_refresh(
                "session-1", global_default=""
            )
        else:
            store.append_stream_chunk(reply.id, "word ")
        moved.append(store.display_projection_revision("session-1") > before)

    read_policy = controller.effective_thinking_history_policy_for_session
    read_context = controller.context_control_presentation_inputs

    async def policy(session_id):
        result = await read_policy(session_id)
        if during == "preparation":
            repaint()
        return result

    async def models(*_args, **_kwargs):
        if during == "model-read":
            repaint()
        return {"llama_cpp": ["test-model"]}

    async def context(session_id, **kwargs):
        if during == "context-read":
            repaint()
        return await read_context(session_id, **kwargs)

    monkeypatch.setattr(
        controller, "effective_thinking_history_policy_for_session", policy
    )

    def estimate(*_args, **_kwargs):
        # The real estimate folds a stream's pending text, one more repaint.
        store.messages_for_session("session-1")
        return ConsoleSettingsContextEstimate(10, 4096, "10 / 4k")

    monkeypatch.setattr(controller, "context_control_presentation_inputs", context)
    screen._context_spend._console_settings_context_estimate_for_session = estimate
    screen._providers_models_for_console_settings = models
    try:
        assert await screen._open_console_settings() is True
        assert moved and all(moved) and len(pushed) == 1
        assert pushed[0]._context_state.busy is False
    finally:
        await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", ["chat", "switch-model"])
async def test_settings_open_shows_the_default_its_chat_takes_meanwhile(
    tmp_path, monkeypatch, opener
):
    """TASK-48907: an unused chat takes a newly saved default (D1) in the open's
    own policy read. The open shows it; a draft from Switch model is refused,
    since it was made on the old settings and its opener says so."""
    from dataclasses import replace

    from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
    from tldw_chatbook.Chat.console_settings_apply import ConsoleSettingsTransfer

    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    old = store.session_settings("session-1")
    new = replace(old, model="new-default")
    read_policy = controller.effective_thinking_history_policy_for_session

    async def policy(session_id):
        if store.session_settings(session_id) != new:
            store.replace_session_settings(
                session_id, new, mark_user_work=False, canonical_settings_baseline=new
            )
        return await read_policy(session_id)

    monkeypatch.setattr(
        controller, "effective_thinking_history_policy_for_session", policy
    )
    transfer = None
    if opener == "switch-model":
        transfer = ConsoleSettingsTransfer(
            origin=store.capture_console_settings_origin("session-1"),
            draft=screen._console_settings_initial_draft(
                old, ConsoleContextPolicyOverrides(), exposed_fields=()
            ),
        )
    try:
        opened = await screen._open_console_settings(transfer=transfer)
        assert opened is (opener == "chat")
        assert len(pushed) == int(opened)
        if opened:
            assert pushed[0]._settings == new
            assert pushed[0]._draft.settings == new
    finally:
        await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "reread_seconds", "opens", "reads"),
    [
        ("path-once", 3600.0, True, 2),
        ("message-each-read", 3600.0, False, spend.SETTINGS_WARM_TRIES),
        ("message-each-read", -1.0, True, 1),
    ],
)
async def test_settings_open_reads_a_chat_that_changed_again_within_bounds(
    tmp_path, monkeypatch, change, reread_seconds, opens, reads
):
    """TASK-48907: a message taken back moves only the path, and still counts as
    a change. A chat that never settles ends the open; once a slow provider has
    used up the time, the open keeps the policy it read and goes on."""
    database, store, controller, screen, pushed, tasks = _screen(tmp_path, monkeypatch)
    monkeypatch.setattr(spend, "SETTINGS_REREAD_SECONDS", reread_seconds)
    leaf = store.active_path_message_ids("session-1")[-1]
    reply = store.append_message(
        "session-1", role=ConsoleMessageRole.ASSISTANT, content="", persist=False
    )
    read_policy = controller.effective_thinking_history_policy_for_session
    calls = []

    async def policy(session_id):
        result = await read_policy(session_id)
        calls.append(session_id)
        if change == "message-each-read":
            store.append_message(
                session_id, role=ConsoleMessageRole.USER, content="more", persist=False
            )
        elif len(calls) == 1:
            payload = store.payload_revision(session_id)
            store._rollback_unpersisted_terminal_append(session_id, reply.id, leaf)
            assert store.payload_revision(session_id) == payload
        return result

    monkeypatch.setattr(
        controller, "effective_thinking_history_policy_for_session", policy
    )
    try:
        assert await screen._open_console_settings() is opens
        assert (len(calls), len(pushed)) == (reads, int(opens))
    finally:
        await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
async def test_streamed_text_is_left_to_the_real_screens_ticking_run_poll(
    tmp_path, monkeypatch
):
    """TASK-46217: the context memo reads the run poll by the screen's own names.

    The reader's unit tests use a stand-in screen. Were one of these names
    renamed on ``ChatScreen``, the reader would read every streamed chunk at
    once again: correct, five reads a second, and no other test red.
    """
    database, store, controller, screen, _pushed, tasks = _screen(tmp_path, monkeypatch)
    monkeypatch.setattr(
        ChatScreen, "_console_chat_controller", property(lambda _self: controller)
    )
    assert callable(ChatScreen._console_transcript_poll_needed)
    screen._console_transcript_poll_needed = lambda: True
    screen._console_transcript_sync_timer = ticking = object()
    screen._console_transcript_poll_asked = False
    groups = []
    run_worker = screen.run_worker

    def recording(operation, **kwargs):
        groups.append(kwargs.get("group"))
        return run_worker(operation, **kwargs)

    screen.run_worker = recording
    try:
        reply = store.append_message(
            "session-1", role=ConsoleMessageRole.ASSISTANT, content="", persist=False
        )
        snapshot = spend.ConsoleContextReadSnapshot.for_screen(screen, max_age=60)
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        store.append_stream_chunk(reply.id, "streamed ")
        assert snapshot.inputs(controller, "session-1") == value
        assert "console-context-presentation" not in groups
        # The real starter, with a timer already ticking, only records the
        # ask, which keeps the tick that waited from being the poll's last.
        assert screen._console_transcript_poll_asked is True
        assert screen._console_transcript_sync_timer is ticking
        screen._console_transcript_sync_timer = None  # The poll has stopped.
        assert snapshot.inputs(controller, "session-1") == value
        assert groups.count("console-context-presentation") == 1
    finally:
        if tasks:
            await asyncio.gather(*tasks)
        database.close()


@pytest.mark.asyncio
async def test_a_tick_that_left_streamed_text_waiting_is_not_the_polls_last(
    tmp_path, monkeypatch
):
    """TASK-46217: the screen's real poll callback, with the reader waiting.

    Work that begins and ends inside one paint (TASK-34789's window) is live
    when the reader is asked and over when the tick decides whether to stop.
    The reader left the change to the poll, so the poll owes one more tick.
    That tick finds no live work: the reader reads at once and the poll stops.
    """
    from tldw_chatbook.UI.Console_Modules import config_sync
    from tldw_chatbook.UI.Screens import chat_screen

    database, store, controller, screen, _pushed, tasks = _screen(tmp_path, monkeypatch)
    monkeypatch.setattr(
        ChatScreen, "_console_chat_controller", property(lambda _self: controller)
    )
    state = {"live": False, "work_inside_the_paint": True}
    ticks, shown, settled, groups = [], [], [], []
    screen._console_transcript_poll_needed = lambda: state["live"]
    screen._console_transcript_sync_timer = None
    screen._record_ui_timer_created = lambda _name: None
    screen._record_ui_timer_stopped = lambda _name: None
    screen._workspace = SimpleNamespace(
        _invalidate_console_persisted_rows_cache=lambda: None
    )
    screen._fleet = SimpleNamespace(
        _maybe_start_console_fleet_survivor_tick=lambda: None
    )

    def set_interval(_seconds, callback):
        ticks.append(callback)
        return SimpleNamespace(stop=lambda: None)

    screen.set_interval = set_interval
    run_worker = screen.run_worker

    def recording(operation, **kwargs):
        groups.append(kwargs.get("group"))
        return run_worker(operation, **kwargs)

    screen.run_worker = recording
    snapshot = spend.ConsoleContextReadSnapshot.for_screen(screen, max_age=60)

    async def paint(_display, _screen):
        state["live"] = state["work_inside_the_paint"]
        shown.append(snapshot.inputs(controller, "session-1"))
        state["live"] = False

    monkeypatch.setattr(config_sync, "run_periodic_console_sync", paint)
    monkeypatch.setattr(config_sync, "warm_run_presentation", lambda _screen: None)
    monkeypatch.setattr(
        config_sync, "settle_stopped_poll", lambda *_args: settled.append(1)
    )
    monkeypatch.setattr(
        chat_screen, "request_console_heap_refreeze", lambda *_args: None
    )
    try:
        reply = store.append_message(
            "session-1", role=ConsoleMessageRole.ASSISTANT, content="", persist=False
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        screen._start_console_transcript_sync_timer()
        (tick,) = ticks
        store.append_stream_chunk(reply.id, "streamed ")

        await tick()
        assert shown == [value]
        assert "console-context-presentation" not in groups
        assert screen._console_transcript_sync_timer is not None
        assert not settled

        state["work_inside_the_paint"] = False
        await tick()
        assert shown == [value, value]
        assert groups.count("console-context-presentation") == 1
        assert screen._console_transcript_sync_timer is None
        assert settled == [1]
    finally:
        if tasks:
            await asyncio.gather(*tasks)
        database.close()

