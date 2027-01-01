"""New replies reach the mounted Console during a deferred controls refresh."""

import asyncio
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.UI.response_rules_fixtures import mounted_rules_console
from Tests.UI.test_console_configuration_worker_feedback import _update_contains
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_send_diagnostics import SendDiagnostic
from tldw_chatbook.UI.Console_Modules import config_sync
from tldw_chatbook.Widgets.Console.console_background_effect import (
    active_console_transcript,
)

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.requires_cleanup]


def test_empty_canvas_settlement_keeps_browser_cold():
    forwarded = []
    opens = []
    authority = SimpleNamespace(on_settlement_publication=forwarded.append)

    def open_authority():
        opens.append(True)
        return authority

    runtime = SimpleNamespace(_materialize_canvas_native_authority=open_authority)
    ConsoleRuntime._forward_canvas_settlement(runtime, SimpleNamespace(revisions=()))
    assert not opens and not forwarded
    publication = SimpleNamespace(revisions=(object(),))
    ConsoleRuntime._forward_canvas_settlement(runtime, publication)
    assert len(opens) == 1 and forwarded == [publication]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_runtime", [False, True], ids=["direct", "agent"])
async def test_real_reply_paints_before_controls_recover(
    tmp_path, monkeypatch, agent_runtime
):
    """Hold only control readiness after provider entry, observe real frame cells."""
    async with mounted_rules_console(
        tmp_path, (132, 42), agent_runtime=agent_runtime
    ) as case:
        screen = case.console
        case.reply = "OchreDaylight"
        case.primary_entered = asyncio.Event()
        case.primary_release = asyncio.Event()
        blocked = asyncio.Event()
        recover = asyncio.Event()
        painted = asyncio.Event()
        stages = []
        display = case.host._display
        prepare = config_sync.prepare_console_presentation_sync
        record = SendDiagnostic.record

        def watch_display(screen_arg, renderable):
            display(screen_arg, renderable)
            if (
                screen_arg is screen
                and case.host.screen is screen
                and renderable is not None
            ):
                viewport = active_console_transcript(screen)
                if viewport and _update_contains(
                    renderable, viewport.region, case.reply
                ):
                    painted.set()

        def watch_stage(self, phase, status="entered", **fields):
            stages.append((self.attempt_id, phase, status, fields))
            return record(self, phase, status, **fields)

        async def unavailable(view):
            if view is screen and not recover.is_set():
                blocked.set()
                if agent_runtime:
                    await recover.wait()
                return False
            return await prepare(view)

        monkeypatch.setattr(case.host, "_display", watch_display)
        monkeypatch.setattr(SendDiagnostic, "record", watch_stage)
        case.composer.load_draft("Private draft witness")
        await case.pilot.pause()
        button = screen.query_one("#console-send-message", Button)
        assert not button.disabled
        button.press()
        try:
            # Cold workspace and provider setup can exceed a minute on a
            # busy runner. The display deadline starts after the store write.
            await asyncio.wait_for(case.primary_entered.wait(), 150)
            assert screen._console_transcript_sync_timer is not None
            monkeypatch.setattr(
                config_sync, "prepare_console_presentation_sync", unavailable
            )
            await asyncio.wait_for(blocked.wait(), 10)
            case.primary_release.set()
            async with asyncio.timeout(15):
                while not any(
                    case.reply in row.content
                    for row in case.chats.messages_for_session(case.session_id)
                ):
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(painted.wait(), 5)
            assert not recover.is_set()
        finally:
            recover.set()
            case.primary_release.set()
        async with asyncio.timeout(25):
            while screen._console_transcript_sync_timer is not None:
                await asyncio.sleep(0.02)
        assert screen._console_reply_sync_timer is None
        assert len(case.requests) == 1
        delivery = [
            s for s in stages if s[1] in {"reply_stored", "transcript_published"}
        ]
        assert [s[1] for s in delivery] == ["reply_stored", "transcript_published"]
        assert all(s[0] == stages[0][0] for s in delivery)
        assert case.reply not in repr(delivery)
        assert "Private draft witness" not in repr(delivery)


@pytest.mark.asyncio
async def test_reply_burst_during_publication_survives_until_next_paint():
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_send_diagnostics import send_diagnostic_scope
    from tldw_chatbook.Widgets.Console.console_background_effect import (
        acknowledge_console_transcript,
    )

    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    row = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    screen = SimpleNamespace(
        _console_chat_store=store,
        _rendered_console_terminal_receipts=lambda *a, **kw: (),
    )
    events = []
    monitor = SimpleNamespace(record_diagnostic=lambda *a, **kw: events.append(kw))

    def publish(marker):
        acknowledge_console_transcript(
            screen,
            None,
            [store.get_message(row.id)],
            None,
            (),
            None,
            pending_reply=marker,
        )

    async with send_diagnostic_scope("provider_entry", monitor) as attempt:
        store.append_stream_chunk(row.id, "")
        assert store.pending_reply is None
        store.append_stream_chunk(row.id, "private first")
        earlier = store.pending_reply
        for _ in range(120):
            store.append_stream_chunk(row.id, " more")
        latest = store.pending_reply
        assert earlier is not None and latest is not earlier
        publish(earlier)
        assert store.pending_reply is latest
        publish(latest)
        assert store.pending_reply is None
        assert attempt.phase == "provider_entry"
    assert [e["phase"] for e in events] == [
        "provider_entry",
        "reply_stored",
        "transcript_published",
        "provider_entry",
    ]
    assert len({e["attempt_id"] for e in events}) == 1
    assert "private first" not in repr(events)
    assert row.id not in repr(events)


@pytest.mark.asyncio
async def test_reply_tick_rechecks_active_visit_after_review_read(monkeypatch):
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules import transcript

    store = ConsoleChatStore()
    first = store.create_session(ephemeral=True)
    row = store.append_message(first.id, role=ConsoleMessageRole.ASSISTANT, content="")
    other = store.create_session(ephemeral=True)
    store.append_stream_chunk(row.id, "background")
    assert store.pending_reply is None
    store.switch_session(first.id)
    store.append_stream_chunk(row.id, "foreground")
    screen = SimpleNamespace(
        _console_chat_store=store, is_active=True, _console_sync_maintenance_paused=True
    )
    owner = SimpleNamespace(view=screen)
    screen._console_runtime = lambda: owner
    entered = asyncio.Event()
    release = asyncio.Event()

    async def review(*_):
        entered.set()
        await release.wait()
        return True

    monkeypatch.setattr(transcript, "prepare_change_review_projection", review)
    await transcript.poll_console_reply(screen)
    assert not entered.is_set()
    screen._console_sync_maintenance_paused = False
    owner.view = None
    await transcript.poll_console_reply(screen)
    assert not entered.is_set()
    owner.view = screen
    owner.host_presentation_hidden = True
    await asyncio.wait_for(transcript.poll_console_reply(screen), 2)
    assert not entered.is_set()
    assert store.pending_reply is not None
    owner.host_presentation_hidden = False
    tick = asyncio.create_task(transcript.poll_console_reply(screen))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        store.switch_session(other.id)
        assert store.pending_reply is None
        store.switch_session(first.id)
        store.append_stream_chunk(row.id, "new visit")
        marker = store.pending_reply
    finally:
        release.set()
        await tick
    assert store.pending_reply is marker and marker is not None
    assert not screen._console_reply_sync_in_progress


@pytest.mark.asyncio
async def test_queued_reply_revalidates_after_another_viewport_projection():
    from tldw_chatbook.Widgets.Console.console_background_effect import (
        ConsoleTranscriptSurface,
    )

    surface = ConsoleTranscriptSurface(SimpleNamespace(active=False))
    admitted = True
    async with surface._projection_lock:
        queued = asyncio.create_task(surface.project(None, admitted=lambda: admitted))
        await asyncio.sleep(0)
        assert not queued.done()
        admitted = False
    assert await queued is False


@pytest.mark.asyncio
async def test_fallback_rejects_a_reply_that_lost_its_visit(monkeypatch):
    from textual.css.query import QueryError
    from tldw_chatbook.UI.Console_Modules import transcript
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    active = True
    published = []
    screen = SimpleNamespace(
        _sync_console_transcript_guidance=lambda: published.append("guidance")
    )

    def no_surface(*args):
        raise QueryError("fallback")

    async def prepared(*args):
        return True

    async def refresh(view, widget, current=None, *, force=False):
        nonlocal active
        assert current is not None and current()
        await asyncio.sleep(0)
        active = False
        return lambda: published.append("reply")

    screen.query_one = no_surface
    monkeypatch.setattr(transcript, "prepare_change_review_projection", prepared)
    monkeypatch.setattr(transcript, "active_console_transcript", lambda _: object())
    monkeypatch.setattr(ChatScreen, "_project_native_console_transcript", refresh)
    assert (
        await transcript.sync_console_transcript(screen, current=lambda: active)
        is False
    )
    assert published == []


@pytest.mark.asyncio
async def test_surface_rechecks_admission_after_refresh_but_keeps_input_visit(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Widgets.Console.console_background_effect import (
        ConsoleTranscriptSurface,
    )

    async with mounted_rules_console(tmp_path) as case:
        screen = case.console
        surface = screen.query_one(
            "#console-transcript-surface", ConsoleTranscriptSurface
        )
        await surface.project(screen, force=True)
        accepted = True
        published = []

        async def refresh(viewport, current, **kwargs):
            nonlocal accepted
            assert current()
            await asyncio.sleep(0)
            accepted = False
            return lambda: published.append(viewport)

        monkeypatch.setattr(screen, "_project_native_console_transcript", refresh)
        assert await surface.project(screen, admitted=lambda: accepted) is False
        assert not published
        accepted = True
        surface.transcript._transcript_input_visit = None

        async def settled(viewport, current, **kwargs):
            def acknowledge():
                nonlocal accepted
                accepted = False
                published.append(viewport)

            return acknowledge

        monkeypatch.setattr(screen, "_project_native_console_transcript", settled)
        await surface.project(screen, admitted=lambda: accepted)
        assert published == [surface.transcript]
        assert surface.transcript._transcript_input_visit.is_current()


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_final_poll_keeps_timers_only_for_a_visible_pending_reply(monkeypatch, hidden):
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    callbacks = {}
    store = SimpleNamespace(pending_reply=None)
    runtime = SimpleNamespace(host_presentation_hidden=hidden)

    def interval(seconds, callback):
        callbacks[seconds] = callback
        return SimpleNamespace(stop=lambda: None)

    screen = SimpleNamespace(
        _console_chat_store=store,
        _console_runtime=lambda: runtime,
        _console_chat_controller=object(),
        _console_transcript_sync_timer=None,
        _console_transcript_poll_needed=lambda: False,
        set_interval=interval,
        _record_ui_timer_created=lambda _: None,
        _record_ui_timer_stopped=lambda _: None,
        _workspace=SimpleNamespace(
            _invalidate_console_persisted_rows_cache=lambda: None
        ),
        _fleet=SimpleNamespace(_maybe_start_console_fleet_survivor_tick=lambda: None),
    )
    screen._stop_console_transcript_sync_timer = (
        lambda: ChatScreen._stop_console_transcript_sync_timer(screen)
    )

    markers = iter([("new reply", None), None])

    async def paint(*_):
        store.pending_reply = next(markers)
        return True

    monkeypatch.setattr(config_sync, "warm_run_presentation", lambda _: None)
    monkeypatch.setattr(config_sync, "run_periodic_console_sync", paint)
    monkeypatch.setattr(config_sync, "settle_stopped_poll", lambda *_: None)
    monkeypatch.setattr(
        "tldw_chatbook.UI.Screens.chat_screen.request_console_heap_refreeze",
        lambda *_: None,
    )
    ChatScreen._start_console_transcript_sync_timer(screen)
    await callbacks[0.2]()
    if hidden:
        # ADR-385: the host restarts polling on show. Until then, don't spin.
        assert screen._console_reply_sync_timer is None
        assert screen._console_transcript_sync_timer is None
        assert store.pending_reply is not None
        runtime.host_presentation_hidden = False
        ChatScreen._start_console_transcript_sync_timer(screen)
    assert screen._console_reply_sync_timer is not None
    assert screen._console_transcript_sync_timer is not None
    await callbacks[0.2]()
    assert screen._console_reply_sync_timer is None
    assert screen._console_transcript_sync_timer is None


def test_worker_chunk_during_activation_survives_the_session_change():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    activated = threading.Event()
    attempted = threading.Event()
    lock = threading.RLock()

    class TracedLock:
        def __enter__(self):
            if activated.is_set():
                attempted.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    class Store(ConsoleChatStore):
        watch = None

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "active_session_id" and value and value == self.watch:
                activated.set()
                assert attempted.wait(5)

    store = Store()
    first = store.create_session(ephemeral=True)
    row = store.append_message(first.id, role=ConsoleMessageRole.ASSISTANT, content="")
    store.create_session(ephemeral=True)
    store._reply_lock = TracedLock()
    store.watch = first.id

    def write():
        assert activated.wait(5)
        try:
            store.append_stream_chunk(row.id, "arrived during activation")
        finally:
            attempted.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(write)
        store.switch_session(first.id)
        worker.result(timeout=5)
    assert store.pending_reply == (row.id, None)


@pytest.mark.parametrize("milestone", ["reply_stored", "transcript_published"])
def test_display_event_never_replaces_the_sends_failure_phase(milestone):
    """A later provider event can race the UI recording a previous round."""
    phases = []

    def collect(component, event, **fields):
        phases.append((fields["phase"], attempt.phase))
        if fields["phase"] == milestone:
            # Reproduce the interleaving without relying on thread timing.
            attempt.record("provider_entry")

    attempt = SendDiagnostic(SimpleNamespace(record_diagnostic=collect))
    attempt.record_reply(milestone)
    assert phases == [
        (milestone, "controller_submit"),
        ("provider_entry", "provider_entry"),
    ]
    assert attempt.phase == "provider_entry"
