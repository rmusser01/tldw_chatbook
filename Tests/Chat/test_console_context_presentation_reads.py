"""Presentation reads use captured lineage and leave send authority unchanged."""

import asyncio
from contextlib import asynccontextmanager
import sys
import threading
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_compaction_live_session import (
    _close_live_databases as _close_live_databases,
)
from Tests.Chat.test_console_first_send_atomicity import _controller
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.UI.Console_Modules import console_spend_projection as spend

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
async def test_context_presentation_batches_reads_off_ui_thread(tmp_path, monkeypatch):
    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        calls = []
        original = store.persistence.get_message_versions

        def versions(ids):
            calls.append(threading.get_ident())
            return original(ids)

        monkeypatch.setattr(store.persistence, "get_message_versions", versions)
        assert hasattr(
            spend, "ConsoleContextReadSnapshot"
        ), "finite presentation read owner is missing"
        snapshot = spend.ConsoleContextReadSnapshot()
        with snapshot.scope():
            await snapshot.warm(controller, "session-1")
            first = snapshot.inputs(controller, "session-1")
            assert snapshot.inputs(controller, "session-1") == first
            await snapshot.warm(controller, "session-1")
        assert calls == [calls[0]]
        assert calls[0] != threading.get_ident()
        # Other presentation callers reuse the same owner outside the tick.
        assert (
            await asyncio.create_task(_presentation_input(snapshot, controller))
            == first
        )
        assert len(calls) == 1
        # Explicit actions use the controller authority seam independently.
        controller.context_control_inputs("session-1")
        assert calls[-1] == threading.get_ident()
    finally:
        database.close()


async def _presentation_input(snapshot, controller):
    return snapshot.inputs(controller, "session-1")


def test_removed_presentation_session_preserves_key_error_contract(tmp_path):
    database, store, controller, _ = _controller(tmp_path)
    try:
        store.close_session("session-1")
        snapshot = spend.ConsoleContextReadSnapshot()
        with pytest.raises(KeyError, match="session-1"):
            snapshot.inputs(controller, "session-1")
    finally:
        database.close()


@pytest.mark.asyncio
async def test_cold_and_expired_presentation_never_fall_back_to_live_ui_reads(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    tasks, calls, live_reads = [], [], []
    live_read_code = controller.context_control_inputs.__func__.__code__
    previous_profile = sys.getprofile()

    def observe_live_read(frame, event, _argument):
        if event == "call" and frame.f_code is live_read_code:
            live_reads.append(threading.get_ident())

    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        original = store.persistence.get_message_versions

        def versions(ids):
            calls.append(threading.get_ident())
            return original(ids)

        def schedule(operation, **_kwargs):
            task = asyncio.create_task(operation)
            tasks.append(task)
            return task

        monkeypatch.setattr(store.persistence, "get_message_versions", versions)
        # Preserve the installed callback identity that selects the stock path.
        sys.setprofile(observe_live_read)
        snapshot = spend.ConsoleContextReadSnapshot(schedule=schedule)
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert calls == []
        await asyncio.gather(*tasks)
        first = snapshot.inputs(controller, "session-1")
        assert len(calls) == 1
        snapshot.at -= snapshot.max_age + 1
        for _ in range(6):
            assert snapshot.inputs(controller, "session-1") == first
        assert len(calls) == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2
        assert all(thread != threading.get_ident() for thread in calls)
        # A changed owner cannot display the previous memory while pending.
        store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="new", persist=True
        )
        assert snapshot.inputs(controller, "session-1")[2] is None
        await asyncio.gather(*tasks)
        assert len(calls) == 3
        assert not live_reads, "presentation fell back to live UI reads"
    finally:
        sys.setprofile(previous_profile)
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["refresh", "settings"])
async def test_overlapping_reads_publish_one_fill_once(first, tmp_path):
    """A refresh publishes the fill it waited for only if no one else did."""
    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        publications = []
        snapshot = spend.ConsoleContextReadSnapshot(
            publish=lambda: publications.append(snapshot.value)
        )
        key = snapshot._cache_key(controller, "session-1")
        # Opening Chat settings fills the snapshot without publishing it.
        holder = (
            snapshot._refresh(controller, "session-1", key)
            if first == "refresh"
            else snapshot.warm(controller, "session-1")
        )
        await asyncio.gather(holder, snapshot._refresh(controller, "session-1", key))
        assert snapshot.value is not None
        assert publications == [snapshot.value]
    finally:
        database.close()


@pytest.mark.asyncio
async def test_two_fills_on_one_clock_reading_are_both_published(tmp_path, monkeypatch):
    """Windows steps the monotonic clock about every 16 ms."""
    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        publications = []
        snapshot = spend.ConsoleContextReadSnapshot(
            publish=lambda: publications.append(snapshot.key)
        )
        monkeypatch.setattr(spend, "time", SimpleNamespace(monotonic=lambda: 1.0))
        for content in ("one", "two"):
            store.append_message(
                "session-1", role=ConsoleMessageRole.USER, content=content, persist=True
            )
            key = snapshot._cache_key(controller, "session-1")
            await snapshot._refresh(controller, "session-1", key)
            assert publications[-1:] == [key]
        assert len(publications) == 2
    finally:
        database.close()


@pytest.mark.asyncio
async def test_unchanged_presentation_reuses_one_read_across_refresh_ticks(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        calls = []
        original = store.persistence.get_message_versions

        def versions(ids):
            calls.append(threading.get_ident())
            return original(ids)

        monkeypatch.setattr(store.persistence, "get_message_versions", versions)
        snapshot = spend.ConsoleContextReadSnapshot()
        for _ in range(6):
            with snapshot.scope():
                assert await snapshot.warm(controller, "session-1")
                snapshot.inputs(controller, "session-1")
        assert len(calls) == 1
        # Payload changes within the run invalidate immediately.
        store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="new", persist=True
        )
        with snapshot.scope():
            assert await snapshot.warm(controller, "session-1")
        assert len(calls) == 2
    finally:
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["session", "workspace", "payload", "repaint"])
async def test_context_presentation_rejects_changed_owner_after_worker_read(
    tmp_path, monkeypatch, mutation
):
    database, store, controller, _ = _controller(tmp_path)
    release, entered = threading.Event(), threading.Event()
    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        original = store.persistence.get_message_versions

        def held(ids):
            entered.set()
            assert release.wait(5)
            return original(ids)

        monkeypatch.setattr(store.persistence, "get_message_versions", held)
        assert hasattr(
            spend, "ConsoleContextReadSnapshot"
        ), "finite presentation read owner is missing"
        snapshot = spend.ConsoleContextReadSnapshot()
        with snapshot.scope():
            # Scope ownership belongs to this task; a mutation task only changes
            # inputs while this task awaits its own warm/read.
            async def change():
                assert await asyncio.to_thread(entered.wait, 5)
                if mutation == "session":
                    store.create_session(session_id="session-2", title="other")
                    store.active_session_id = "session-2"
                elif mutation == "workspace":
                    store.sessions()[0].workspace_id = "other-workspace"
                elif mutation == "repaint":
                    # TASK-48907: only an explicit Settings open keeps this read.
                    before = store.display_projection_revision("session-1")
                    store.prepare_session_roleplay_projection_refresh(
                        "session-1", global_default=""
                    )
                    assert store.display_projection_revision("session-1") > before
                else:
                    store.append_message(
                        "session-1",
                        role=ConsoleMessageRole.USER,
                        content="new input",
                        persist=False,
                    )
                release.set()

            mutation_task = asyncio.create_task(change())
            assert await snapshot.warm(controller, "session-1") is False
            await mutation_task
            assert snapshot.value is None
    finally:
        release.set()
        database.close()


def _context_revision_facts(store, controller):
    """Facts that an actual held-send resume must leave unchanged at resolution."""
    owner = next(row for row in store.sessions() if row.id == "session-1")
    return (
        store.active_session_id,
        owner.persisted_conversation_id,
        owner.workspace_id,
        getattr(owner, "active_run_id", None),
        owner.context_policy_overrides,
        store.payload_revision(owner.id),
        store.display_projection_revision(owner.id),
        store.conversation_context_epoch(owner.id),
        store.session_settings_revision(owner.id),
        store.session_context_summary(owner.id),
        controller.run_state_for(owner.id).status,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["status", "run-id"])
async def test_stock_context_lifecycle_only_change_reuses_original_read(
    tmp_path, monkeypatch, change
):
    import time

    from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus

    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        original, calls = store.persistence.get_message_versions, []

        def versions(ids):
            result = original(ids)
            calls.append(tuple(ids))
            return result

        monkeypatch.setattr(store.persistence, "get_message_versions", versions)
        snapshot = spend.ConsoleContextReadSnapshot()
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert len(calls) == 1 and calls[0]
        assert controller._held_send_echo_id("session-1") is None
        if change == "status":
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING), session_id="session-1"
            )
        else:
            next(
                row for row in store.sessions() if row.id == "session-1"
            ).active_run_id = "new-display-run"
        assert time.monotonic() - snapshot.at < snapshot.max_age
        assert await snapshot.warm(controller, "session-1")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(calls) == 1
    finally:
        database.close()


@asynccontextmanager
async def _real_compaction_resume(tmp_path, monkeypatch):
    """Keep the actual resumed send at its original provider-resolution await."""
    from Tests.Chat.test_console_compaction_ask_hold import _ASK, _send_until_held
    from Tests.Chat.test_console_compaction_live_session import _live_controller
    from tldw_chatbook.Chat.console_turn_preparation import (
        ConsolePreparationPauseKind,
        ConsoleTurnPreparationState,
    )

    _database, store, controller, gateway = _live_controller(tmp_path, overrides=_ASK)
    _draft, result = await _send_until_held(controller, gateway)
    preparation = store.preparation_for_session("session-1")
    assert (
        preparation is not None and preparation.preparation_id == result.preparation_id
    )
    assert preparation.state is ConsoleTurnPreparationState.PAUSED
    assert preparation.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
    echo = controller._held_send_echo_id("session-1")
    assert echo is not None and store.get_message(echo).persisted_message_id is None
    # A real memory makes presentation capture versions instead of taking the
    # no-memory fast path. Capture all resume facts after this fixture setup.
    boundary = next(
        message.id
        for message in store.messages_for_session("session-1")
        if message.persisted_message_id is not None
    )
    store.set_session_context_summary("session-1", "Earlier context", boundary)
    original = gateway.resolve_for_send
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_resolution(selection):
        resolution = await original(selection)
        entered.set()
        await asyncio.wait_for(release.wait(), 5.0)
        return resolution

    monkeypatch.setattr(gateway, "resolve_for_send", held_resolution)
    case = SimpleNamespace(
        store=store,
        controller=controller,
        preparation=preparation,
        echo=echo,
        entered=entered,
        release=release,
        resume=None,
        before=_context_revision_facts(store, controller),
    )
    try:
        yield case
    finally:
        release.set()
        if case.resume is not None:
            await asyncio.wait_for(
                asyncio.gather(case.resume, return_exceptions=True), 5.0
            )
        # The imported live-controller fixture closes its actual database.


async def _resume_to_resolution(case):
    from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState

    case.resume = asyncio.create_task(
        case.controller.send_without_compacting(case.preparation.preparation_id)
    )
    await asyncio.wait_for(case.entered.wait(), 5.0)
    current = case.store.preparation_for_session("session-1")
    assert current.preparation_id == case.preparation.preparation_id
    assert current.state is ConsoleTurnPreparationState.READY
    assert current.transient_user_message_id == case.echo
    assert case.controller._held_send_echo_id("session-1") is None
    assert _context_revision_facts(case.store, case.controller) == case.before
    assert not case.resume.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [False, True])
async def test_actual_compaction_resume_invalidates_context_echo(
    tmp_path, monkeypatch, in_flight
):
    import time

    async with _real_compaction_resume(tmp_path, monkeypatch) as case:
        original = case.store.persistence.get_message_versions
        calls, entered, release = [], threading.Event(), threading.Event()
        read_task = None

        def versions(ids):
            result = original(ids)
            calls.append(tuple(ids))
            if in_flight and len(calls) == 1:
                entered.set()
                assert release.wait(5.0)
            return result

        monkeypatch.setattr(case.store.persistence, "get_message_versions", versions)
        snapshot = spend.ConsoleContextReadSnapshot()
        try:
            if in_flight:
                read_task = asyncio.create_task(
                    snapshot.warm(case.controller, "session-1")
                )
                assert await asyncio.to_thread(entered.wait, 5.0)
                assert calls and calls[0]
                await _resume_to_resolution(case)
                release.set()
                assert await asyncio.wait_for(read_task, 5.0) is False
                assert snapshot.value is None and snapshot.key is None
            else:
                assert await snapshot.warm(case.controller, "session-1")
                assert len(calls) == 1 and calls[0]
                await _resume_to_resolution(case)
                assert time.monotonic() - snapshot.at < snapshot.max_age
            assert await snapshot.warm(case.controller, "session-1")
            assert len(calls) == 2
        finally:
            # Physical version-reading work must return before resume/database teardown.
            release.set()
            if read_task is not None:
                await asyncio.wait_for(
                    asyncio.gather(read_task, return_exceptions=True), 5.0
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("custom", ["reader", "echo-getter"])
@pytest.mark.parametrize("installed", ["before-warm", "after-warm"])
async def test_custom_context_callback_keeps_conservative_lifecycle(
    tmp_path, monkeypatch, custom, installed
):
    import time

    from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus

    database, store, controller, _ = _controller(tmp_path)
    try:
        store.active_session_id = "session-1"
        message = store.append_message(
            "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
        )
        # Current dev skips lineage/version IO when no memory can apply. Seed
        # real legacy memory so this control reaches the owned version reader.
        store.set_session_context_summary("session-1", "Earlier context", message.id)
        original, calls = store.persistence.get_message_versions, []
        custom_calls = []

        def versions(ids):
            result = original(ids)
            calls.append(tuple(ids))
            return result

        reader = controller.context_control_presentation_inputs
        getter = controller._held_send_echo_id

        async def custom_reader(*args, **kwargs):
            custom_calls.append("reader")
            return await reader(*args, **kwargs)

        def custom_getter(session_id):
            custom_calls.append("echo-getter")
            return getter(session_id)

        def install():
            monkeypatch.setattr(
                controller,
                "context_control_presentation_inputs"
                if custom == "reader"
                else "_held_send_echo_id",
                custom_reader if custom == "reader" else custom_getter,
            )

        monkeypatch.setattr(store.persistence, "get_message_versions", versions)
        if installed == "before-warm":
            install()
        snapshot = spend.ConsoleContextReadSnapshot()
        assert await snapshot.warm(controller, "session-1")
        assert len(calls) == 1 and calls[0]
        if installed == "after-warm":
            # Source drift alone cannot reuse the preceding stock result.
            install()
        else:
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING), session_id="session-1"
            )
            next(
                row for row in store.sessions() if row.id == "session-1"
            ).active_run_id = "custom-lifecycle-run"
        assert time.monotonic() - snapshot.at < snapshot.max_age
        assert await snapshot.warm(controller, "session-1")
        assert len(calls) == 2
        assert custom_calls
    finally:
        database.close()


# --- TASK-46217: streamed text and the store's display token -----------------
#
# Every streamed chunk moves the store's display token. The memo keeps that
# token out of its key (a chunk cannot change policy, and changes memory only
# while a message inside a memory's covered prefix is regenerated) and still
# re-reads for it: at once with no live run poll, and when the memo is due
# while the poll's ticks keep asking about the viewed chat.

#: Far above any test's run time: only a test that moves ``snapshot.at`` ages
#: the memo, however slow the machine.
_NO_AGE_LIMIT = 60.0


class _PollingScreen:
    """What the reader reads of a Console screen: its run poll."""

    def __init__(self, controller, *, ticking=True, needed=True):
        self._console_chat_controller = controller
        self._console_transcript_sync_timer = object() if ticking else None
        self.needed = needed
        self.asked = 0

    def _console_transcript_poll_needed(self):
        return self.needed

    def _start_console_transcript_sync_timer(self):
        # With a timer already ticking the real one only records the ask.
        self.asked += 1


def _scheduler(tasks):
    def schedule(operation, **_kwargs):
        task = asyncio.create_task(operation)
        tasks.append(task)
        return task

    return schedule


def _aged(snapshot):
    snapshot.at -= snapshot.max_age + 1


def _memory_chat_with_a_streaming_reply(store, monkeypatch):
    """Seed a legacy memory, count version reads and start an assistant reply."""
    store.active_session_id = "session-1"
    user = store.append_message(
        "session-1", role=ConsoleMessageRole.USER, content="hello", persist=True
    )
    # Current dev skips lineage/version IO when no memory can apply. Seed
    # real legacy memory so each read reaches the owned version reader.
    store.set_session_context_summary("session-1", "Earlier context", user.id)
    reply = store.append_message(
        "session-1", role=ConsoleMessageRole.ASSISTANT, content="", persist=False
    )
    calls = []
    original = store.persistence.get_message_versions

    def versions(ids):
        calls.append(tuple(ids))
        return original(ids)

    monkeypatch.setattr(store.persistence, "get_message_versions", versions)
    return user, reply, calls


@pytest.mark.asyncio
async def test_streamed_text_reuses_the_read_while_the_run_poll_is_live(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Chat.console_context_compaction import EffectiveMemoryKind

    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    try:
        _, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        screen = _PollingScreen(controller)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=screen,
            publish=lambda: published.append(1),
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2].kind is EffectiveMemoryKind.LEGACY_PREFIX
        assert screen.asked == 0
        for count, word in enumerate(("streamed ", "text ", "alone "), 1):
            store.append_stream_chunk(reply.id, word)
            # Never the no-memory fallback: this is still the same chat.
            assert snapshot.inputs(controller, "session-1") == value
            # The call that waited asked the poll, so its tick is not the last.
            assert screen.asked == count
        assert not tasks and len(calls) == 1
        # The poll's next ticks find the memo due and re-read it once. The
        # value did not change, so nothing is published to the projection.
        _aged(snapshot)
        for _ in range(3):
            assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2 and not published
        # That read folded the streamed text, which repainted under it. It
        # agrees with the value held, which stays and waits for the age limit
        # again, so the poll's ticks do not re-read it on every tick.
        assert snapshot.display != store.display_projection_revision("session-1")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "poll", ["no-screen", "stopped", "not-needed", "other-chat", "other-controller"]
)
async def test_streamed_text_is_re_read_at_once_without_a_live_run_poll(
    tmp_path, monkeypatch, poll
):
    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    screen = {
        "no-screen": None,
        "stopped": _PollingScreen(controller, ticking=False),
        "not-needed": _PollingScreen(controller, needed=False),
        # The poll's ticks ask about the viewed chat with the screen's own
        # controller; for any other they promise nothing.
        "other-chat": _PollingScreen(controller),
        "other-controller": _PollingScreen(object()),
    }[poll]
    try:
        _, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        if poll == "other-chat":
            store.create_session(session_id="other")
            store.active_session_id = "other"
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=screen,
            publish=lambda: published.append(1),
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2] is not None
        store.append_stream_chunk(reply.id, "streamed ")
        # Nothing promises another call, so the re-read starts now; until it
        # lands the reader shows what it last read for this same chat.
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2 and not published
        # That read folded the pending chunk into its message, which moves
        # the display token once more: one confirming read, then quiet.
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 2
        await asyncio.gather(*tasks)
        assert len(calls) == 3 and not published
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 2
        assert getattr(screen, "asked", 0) == 0
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
async def test_a_waiting_display_change_is_read_on_the_tick_that_may_end_the_poll(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    screen = _PollingScreen(controller)
    try:
        _, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT, schedule=_scheduler(tasks), screen=screen
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        store.append_stream_chunk(reply.id, "streamed ")
        assert snapshot.inputs(controller, "session-1") == value and not tasks
        assert screen.asked == 1
        # A tick that begins with no live work may be the poll's last one.
        screen.needed = False
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1 and screen.asked == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


def _hold_version_reads(store, monkeypatch):
    """Park each version read in its worker until released."""
    release, entered = threading.Event(), threading.Event()
    counted = store.persistence.get_message_versions

    def held(ids):
        entered.set()
        assert release.wait(30)
        return counted(ids)

    monkeypatch.setattr(store.persistence, "get_message_versions", held)
    return release, entered


@pytest.mark.asyncio
@pytest.mark.parametrize("poll", ["none", "ticking"])
async def test_a_first_read_text_streamed_under_is_refused(
    tmp_path, monkeypatch, poll
):
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    release = threading.Event()
    try:
        _, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        release, entered = _hold_version_reads(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=_PollingScreen(controller) if poll == "ticking" else None,
        )
        warming = asyncio.create_task(snapshot.warm(controller, "session-1"))
        assert await asyncio.to_thread(entered.wait, 30)
        store.append_stream_chunk(reply.id, "landed mid-read ")
        release.set()
        # TASK-48907: with no value held to agree with, a passive read the
        # chat repainted under is refused.
        assert await asyncio.wait_for(warming, 30.0) is False
        assert snapshot.value is None
        # The reader shows no memory and reads again at once, poll or not.
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert len(tasks) == 1
        for _ in range(5):
            await asyncio.gather(*tasks)
            scheduled = len(tasks)
            shown = snapshot.inputs(controller, "session-1")
            if len(tasks) == scheduled:
                break
        # The read that folded the streamed chunk was refused too; the next
        # one found nothing more to fold and stands.
        assert shown[2] is not None
        assert snapshot.display == store.display_projection_revision("session-1")
        assert len(calls) <= 4
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
async def test_a_display_change_during_a_pending_read_gets_its_own_read(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    release = threading.Event()
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT, schedule=_scheduler(tasks)
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        release, entered = _hold_version_reads(store, monkeypatch)
        store.append_stream_chunk(reply.id, "first ")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        assert await asyncio.to_thread(entered.wait, 30)
        # The pending read has already taken what it reads from the store.
        store.append_stream_chunk(reply.id, "second ")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 2
        release.set()
        for _ in range(5):
            await asyncio.gather(*tasks)
            scheduled = len(tasks)
            assert snapshot.inputs(controller, "session-1") == value
            if len(tasks) == scheduled:
                break
        # Quiet only once a read began at the store's current token.
        assert snapshot.display == store.display_projection_revision("session-1")
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("poll", ["none", "ticking"])
async def test_a_display_only_change_that_moves_the_value_is_published(
    tmp_path, monkeypatch, poll
):
    from tldw_chatbook.Chat.console_context_compaction import EffectiveMemoryKind

    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=_PollingScreen(controller) if poll == "ticking" else None,
            publish=lambda: published.append(1),
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2].kind is EffectiveMemoryKind.LEGACY_PREFIX
        # The next read cannot prove the lineage: no memory applies any more.
        monkeypatch.setattr(store.persistence, "get_message_versions", lambda ids: {})
        store.append_stream_chunk(reply.id, "streamed ")
        assert snapshot.inputs(controller, "session-1") == value
        if poll == "ticking":
            # Left to the poll: the tick that finds the memo due reads it.
            assert not tasks
            _aged(snapshot)
            assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        # That read folded the chunk, so the token moved under it, and it
        # disagrees with the value held: neither stands, and the screen is
        # told, so it does not go on showing the value withdrawn. As before
        # the change, the next call shows no memory and reads at once.
        assert published == [1]
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert len(tasks) == 2
        await asyncio.gather(*tasks)
        assert published == [1, 1]
        assert (
            snapshot.inputs(controller, "session-1")[2].kind is EffectiveMemoryKind.RAW
        )
        assert len(tasks) == 2
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("due", ["display-moved", "aged-only"])
async def test_a_failed_re_read_keeps_a_value_only_if_the_store_has_not_moved(
    tmp_path, monkeypatch, due
):
    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            publish=lambda: published.append(1),
        )
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2] is not None

        # The read's own owner check refuses a chat that is closing, which
        # the memo's key does not see.
        monkeypatch.setitem(controller._session_close_generations, "session-1", 1)
        if due == "display-moved":
            store.append_stream_chunk(reply.id, "streamed ")
        else:
            _aged(snapshot)
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        shown = snapshot.inputs(controller, "session-1")
        if due == "display-moved":
            # The store moved and nothing confirmed the value: none is
            # shown, and the screen was told once. The cold read that
            # follows fails too and announces nothing (no loop).
            assert shown[2] is None
            assert published == [1]
            assert len(tasks) == 2
            await asyncio.gather(*tasks)
            assert published == [1]
        else:
            assert shown == value
            assert not published
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["complete", "stopped", "failed", "edit", "append", "delete", "leaf"]
)
async def test_owner_changes_still_hide_the_previous_read_under_a_live_poll(
    tmp_path, monkeypatch, change
):
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    try:
        user, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=_PollingScreen(controller),
        )
        if change == "delete":
            # A reply cannot be deleted while it streams: finish it first.
            store.mark_message_complete(reply.id)
        assert await snapshot.warm(controller, "session-1")
        assert snapshot.inputs(controller, "session-1")[2] is not None
        if change != "delete":
            store.append_stream_chunk(reply.id, "streamed ")
            held = snapshot.inputs(controller, "session-1")
            assert held[2] is not None and not tasks
        if change == "complete":
            store.mark_message_complete(reply.id)
        elif change == "stopped":
            store.mark_message_stopped(reply.id)
        elif change == "failed":
            store.mark_message_failed(reply.id)
        elif change == "edit":
            store.update_message_content(user.id, "hello again")
        elif change == "append":
            store.append_message(
                "session-1", role=ConsoleMessageRole.USER, content="next", persist=True
            )
        elif change == "delete":
            store.delete_message(reply.id)
        else:
            store.set_active_leaf("session-1", user.id)
        # A changed owner cannot display the previous memory while pending,
        # and its read does not wait for the memo's age limit.
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


def test_a_chunk_moves_the_display_token_and_not_the_memo_key(tmp_path, monkeypatch):
    database, store, controller, _ = _controller(tmp_path)
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot()
        fence = snapshot._key(controller, "session-1")
        memo = snapshot._cache_key(controller, "session-1")
        assert fence is not None and memo is not None
        store.append_stream_chunk(reply.id, "streamed ")
        moved = snapshot._key(controller, "session-1")
        # ``_key`` leads with the display token, which the chunk moved, and
        # nothing else in it moved.
        assert moved[0] != fence[0] and moved[1:] == fence[1:]
        assert snapshot._cache_key(controller, "session-1") == memo
    finally:
        database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["settings", "epoch", "summary", "workspace", "overrides"]
)
async def test_owner_facts_besides_messages_still_hide_the_previous_read_under_a_live_poll(
    tmp_path, monkeypatch, change
):
    """Every part of ``_key`` but the display token stays in the memo's key."""
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    try:
        user, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=_PollingScreen(controller),
        )
        assert await snapshot.warm(controller, "session-1")
        store.append_stream_chunk(reply.id, "streamed ")
        assert snapshot.inputs(controller, "session-1")[2] is not None
        assert not tasks
        owner = next(item for item in store.sessions() if item.id == "session-1")
        if change == "settings":
            owner.settings_revision += 1
        elif change == "epoch":
            store._bump_conversation_context_epoch("session-1")
        elif change == "summary":
            store.set_session_context_summary("session-1", "Other context", user.id)
        elif change == "workspace":
            owner.workspace_id = "other-workspace"
        else:
            owner.context_policy_overrides = None
        # Not a display-only change: no previous memory, and a read at once
        # although the poll is live and the memo is new.
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert len(tasks) == 1
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
async def test_a_message_leaving_the_path_is_a_changed_owner_under_a_live_poll(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    tasks = []
    try:
        user, reply, calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            screen=_PollingScreen(controller),
        )
        assert await snapshot.warm(controller, "session-1")
        assert snapshot.inputs(controller, "session-1")[2] is not None
        payload = store.payload_revision("session-1")
        display = store.display_projection_revision("session-1")
        # A rolled-back append moves the display token and not the payload.
        store._rollback_unpersisted_terminal_append("session-1", reply.id, user.id)
        assert store.payload_revision("session-1") == payload
        assert store.display_projection_revision("session-1") != display
        assert reply.id not in store.active_path_message_ids("session-1")
        # Not streamed text: no previous memory while pending, read at once.
        assert snapshot.inputs(controller, "session-1")[2] is None
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        assert len(calls) == 2
        assert snapshot.inputs(controller, "session-1")[2] is not None
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
async def test_a_value_restored_after_a_withdrawal_is_announced(tmp_path, monkeypatch):
    """Two reads queued for one chat: the first fails, the second restores."""
    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            publish=lambda: published.append(1),
        )
        real = controller.context_control_presentation_inputs
        failures = []

        async def read(session_id, **kwargs):
            if failures:
                # Yield first, so the second read is queued behind this one
                # with the value still held.
                await asyncio.sleep(0)
                raise failures.pop()
            return await real(session_id, **kwargs)

        # Before the first read: the memo's key names the reader function.
        monkeypatch.setattr(controller, "context_control_presentation_inputs", read)
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2] is not None
        failures.append(RuntimeError("transient"))
        store.append_stream_chunk(reply.id, "one ")
        store.messages_for_session("session-1")  # A paint folds it.
        assert snapshot.inputs(controller, "session-1") == value
        store.append_stream_chunk(reply.id, "two ")
        store.messages_for_session("session-1")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 2
        await asyncio.gather(*tasks)
        # The first read failed after the store moved: the value was
        # withdrawn and the screen told. The second found no value, read the
        # same one again and tells the screen too, or it would go on showing
        # none while the memo holds one.
        assert not failures
        assert published == [1, 1]
        assert snapshot.inputs(controller, "session-1") == value
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()


@pytest.mark.asyncio
async def test_a_withdrawal_on_a_disposed_controller_is_not_announced(
    tmp_path, monkeypatch
):
    database, store, controller, _ = _controller(tmp_path)
    tasks, published = [], []
    try:
        _, reply, _calls = _memory_chat_with_a_streaming_reply(store, monkeypatch)
        snapshot = spend.ConsoleContextReadSnapshot(
            max_age=_NO_AGE_LIMIT,
            schedule=_scheduler(tasks),
            publish=lambda: published.append(1),
        )
        real = controller.context_control_presentation_inputs
        closing = []

        async def read(session_id, **kwargs):
            if closing:
                # The owner goes away while the read runs, and the read fails.
                monkeypatch.setattr(controller, "_disposed", True, raising=False)
                raise RuntimeError("Console context display owner changed.")
            return await real(session_id, **kwargs)

        # Before the first read: the memo's key names the reader function.
        monkeypatch.setattr(controller, "context_control_presentation_inputs", read)
        assert await snapshot.warm(controller, "session-1")
        value = snapshot.inputs(controller, "session-1")
        assert value[2] is not None
        closing.append(1)
        store.append_stream_chunk(reply.id, "streamed ")
        assert snapshot.inputs(controller, "session-1") == value
        assert len(tasks) == 1
        await asyncio.gather(*tasks)
        # No publication ever followed a read that ended on a closed owner.
        assert snapshot.value is None
        assert not published
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        database.close()
