"""Enter acknowledges a Console send before its admission work (TASK-33620.5).

Measured on dev 7d155170dc (live, 160x45, Anthropic haiku through the review
proxy): after Enter nothing changed for 0.46-0.95 s, then the composer cleared
to "Send disabled: type a message" under an idle "Ready" header, and the user
row, tab dot, Run chip and running header only appeared 1.7-3.1 s after Enter.
Two causes: Enter's send ran its synchronous admission (``_build_console_turn_
execution_context``) on the UI pump before anything was painted, and the row
and status surfaces only reached the screen through the 0.2 s whole-screen
sync tick.

These tests drive the real ChatScreen send path (driver-delivered Enter, the
app's eager task factory, a real in-memory ChaChaNotes store and runtime) and
record active-screen compositor commits (headless, without terminal writes). The ordering test
holds nothing before admission: the send runs its real awaited steps, and the
frame on screen is read at the instant the synchronous admission starts --
the frame the user looks at for the whole block. Provider validation, which
comes after admission, is held open.

This file is the lean core that the UI PR gate runs: the ordering test at
80x24 plus the acknowledgement's own rules, well inside the lane's 60 s
per-file rule. The mounted variants (the wider sizes, the failure paths,
the repeated Enter, the PR #3022 review cases) are in
``test_console_send_acknowledgement_extended.py``. They hold the send's
hook-permission snapshot only to get a deterministic moment to look at.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
from dataclasses import dataclass

import pytest
from textual import events

from Tests.UI.test_console_native_chat_flow import (
    _ReadyResolutionGateway,
    _build_console_send_test_app,
    _select_llamacpp_console,
    _wait_for_selector,
)
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile

DRAFT = "acknowledge this send"
REPLY = "acknowledged reply"
REFUSAL = "Hook admission refused for this test."


@dataclass(frozen=True)
class Paint:
    """The send-relevant facts of one painted frame."""

    user_row: bool
    draft_in_composer: bool
    sending: bool
    header_idle: bool
    tab_running: bool
    run_chip: bool
    empty_state: bool
    empty_draft_reason: bool


def _painted_lines(host) -> list[str]:
    return [strip.text for strip in host.screen._compositor.render_strips()]


def paint_state(host) -> Paint:
    """Classify the current compositor state."""
    lines = _painted_lines(host)
    composer = [line for line in lines if "Composer" in line and "Menu" in line]
    others = [line for line in lines if line not in composer]
    header = next((line for line in lines if "Console — Chat" in line), "")
    tabs = [line for line in lines if "✕" in line]
    text = "\n".join(lines)
    return Paint(
        user_row=any(DRAFT in line for line in others),
        draft_in_composer=any(DRAFT in line for line in composer),
        sending="Sending" in text,
        header_idle="Ready" in header,
        tab_running=any("●" in line for line in tabs),
        run_chip="Run:" in text,
        # Joined across lines: at 80x24 the empty state wraps "type a" /
        # "message to begin." and a per-line match never saw it (TASK-38948).
        empty_state="No messages yet." in text
        or "type a message to begin" in " ".join(line.strip() for line in lines),
        empty_draft_reason="Send disabled: type a message" in text,
    )


class Timeline:
    """One ordered record of painted frames and send-path events."""

    def __init__(self, host) -> None:
        self.host = host
        self.entries: list[tuple[str, object]] = []
        self.gap_context: dict[int, dict] = {}
        self._display = None

    def install(self) -> None:
        original = self.host._display

        def display(screen, renderable) -> None:
            original(screen, renderable)
            if screen is self.host.screen and renderable is not None:
                paint = paint_state(self.host)
                self.entries.append(("paint", paint))
                if not paint.user_row:
                    transcript = screen.query_one("#console-native-transcript")
                    ack = getattr(screen, "_console_send_ack", None)
                    self.gap_context[len(self.entries) - 1] = {
                        "time": asyncio.get_running_loop().time(),
                        "screen": type(screen).__name__,
                        "update": type(renderable).__name__,
                        "ack_active": bool(
                            ack and ack.active_for(transcript._session_identity)
                        ),
                        "supplied_ids": [
                            message.id for message in transcript._messages
                        ],
                        "refresh_locked": transcript._refresh_lock.locked(),
                        "rows": [
                            (row.id, row.is_attached, tuple(row.region))
                            for row in transcript.query(".console-transcript-message")
                        ],
                    }

        self._display = original
        self.host._display = display

    def uninstall(self) -> None:
        if self._display is not None:
            self.host._display = self._display

    def mark(self, name: str) -> None:
        self.entries.append(("event", name))

    def index(self, name: str) -> int:
        return next(
            i
            for i, (kind, value) in enumerate(self.entries)
            if kind == "event" and value == name
        )

    def paints_between(self, start: str, end: str) -> list[tuple[int, Paint]]:
        lo, hi = self.index(start), self.index(end)
        return [
            (i, value)
            for i, (kind, value) in enumerate(self.entries)
            if kind == "paint" and lo < i < hi
        ]


class HeldGateway(_ReadyResolutionGateway):
    """Holds provider validation open and counts provider stream calls."""

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.validation_started = asyncio.Event()
        self.validation_release = asyncio.Event()
        self.stream_calls = 0

    def cached_context_window(self, settings):
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        return resolve_context_window(settings.provider, settings.model or "")

    async def resolve_context_window(self, settings):
        return self.cached_context_window(settings)

    async def resolve_for_send(self, selection):
        self.timeline.mark("validation")
        self.validation_started.set()
        await self.validation_release.wait()
        return await super().resolve_for_send(selection)

    async def stream_chat(self, resolution, messages, **kwargs):
        self.stream_calls += 1
        self.timeline.mark("provider")
        yield REPLY


class HeldAdmission:
    """Holds the Send's hook-permission snapshot: the dispatch's first await.

    It runs in ``asyncio.to_thread``, so the pumps stay free to paint while
    the send cannot reach admission.
    """

    def __init__(self, console) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.armed = True
        real = console._hooks._permissions
        gate = self

        class _Owner:
            def __init__(self, owner) -> None:
                self._owner = owner

            def snapshot(self):
                if gate.armed:
                    gate.armed = False
                    gate.entered.set()
                    gate.release.wait(timeout=30)
                return self._owner.snapshot()

            def __getattr__(self, name):
                return getattr(self._owner, name)

        # One wrapper per real owner, as the real accessor returns one owner:
        # a Send refuses when the owner its snapshot came from is replaced.
        wrapped: list = [None, None]

        def permissions():
            owner = real()
            if wrapped[0] is not owner:
                wrapped[:] = [owner, _Owner(owner)]
            return wrapped[1]

        console._hooks._permissions = permissions


@contextlib.contextmanager
def mark_admission(console, timeline: Timeline):
    """Observe the actual received intake without replacing its context builder."""
    from tldw_chatbook.UI.Console_Modules.wiring import receive_console_visible_intent

    shown: list[Paint | None] = []
    previous = sys.getprofile()
    intake = receive_console_visible_intent.__code__

    def observe(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is intake and frame.f_locals["screen"] is console:
            timeline.mark("admission")
            paints = [value for kind, value in timeline.entries if kind == "paint"]
            shown.append(paints[-1] if paints else None)

    sys.setprofile(observe)
    try:
        yield shown
    finally:
        sys.setprofile(previous)


def mark_send_start(console, timeline: Timeline) -> list[Paint | None]:
    """Record the last compositor commit when the send starts.

    The send's own steps before admission are not a promise to yield: live,
    with the hand-off right after the paint, the frame on screen through the
    admission block had the row and Run chip but not the tab dot (80x24,
    first and warm sends). So the acknowledgement must already be out when
    the send begins, whatever the send does next.
    """
    shown: list[Paint | None] = []
    real = console._send_console_message_from_visible_action

    async def recording_send(**kwargs):
        timeline.mark("send")
        paints = [value for kind, value in timeline.entries if kind == "paint"]
        shown.append(paints[-1] if paints else None)
        return await real(**kwargs)

    console._send_console_message_from_visible_action = recording_send
    return shown


def press(host, key: str, char: str | None = None) -> None:
    """Deliver a key the way the terminal driver does (no Pilot idle wait)."""
    event = events.Key(key, char)
    event.set_sender(host)
    host._driver.send_message(event)


async def until(predicate, *, timeout: float = 15.0, pending=None) -> None:
    """Poll ``predicate``; on a timeout, report what ``pending()`` says."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            detail = "" if pending is None else f"; pending: {pending()}"
            raise AssertionError(f"timed out waiting for {predicate}{detail}")
        await asyncio.sleep(0.01)


@contextlib.contextmanager
def eager_tasks():
    """``App.run_async`` installs the eager task factory; ``run_test`` does not."""
    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        yield
    finally:
        loop.set_task_factory(previous)


def attach_pending(console) -> str:
    """What a Console that has not finished attaching still owes (TASK-48991).

    One CI run stalled here for 30 s and its log could not say why. With the
    first sync complete, ``exhausted`` means an exception ended the attach
    until the next screen resume. With it incomplete, the attach is waiting for
    a full sync to complete, and any non-zero ``refusals`` means those syncs
    are meeting a busy or changing config (the count restarts at 1).
    """
    return (
        f"{console.console_pending_startup_work()}, "
        f"reconcile running={console._console_attach_reconcile_running}, "
        f"first sync complete={console._console_attach_sync_complete}, "
        f"retries={console._console_attach_reconcile_retry_count}, "
        f"exhausted={console._console_attach_reconcile_retry_exhausted}, "
        f"refusals={getattr(console, '_console_warm_refusals', 0)}"
    )


async def ready_console(host, pilot, gateway):
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, "#console-native-composer")
    # Until the attach reconcile ends, a send can be refused as "Workspace
    # activity is busy" (red in CI on 2026-12-24, on a slow start).
    await until(
        lambda: console._console_attach_reconciled,
        timeout=30,
        pending=lambda: attach_pending(console),
    )
    await _select_llamacpp_console(console)
    await pilot.pause(0.3)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    composer.focus()
    composer.load_draft(DRAFT)
    await pilot.pause()
    assert paint_state(host).draft_in_composer
    return console, composer


def build() -> tuple:
    """A send-ready Console harness whose gateway holds validation."""
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    host = ConsoleHarness(app)
    timeline = Timeline(host)
    gateway = HeldGateway(timeline)
    app.console_provider_gateway_factory = lambda: gateway
    return host, gateway, timeline


@pytest.mark.asyncio
async def test_a_stalled_attach_wait_names_what_is_pending(monkeypatch):
    """TASK-48991: the shared start-up wait must say why it ran out."""
    host, gateway, _ = build()
    async with host.run_test(size=(160, 45)) as pilot:
        console = host.screen_stack[-1]
        real_until, attached = until, []

        async def until_now(predicate, *, timeout, pending):
            # Never quit mid-attach.
            await real_until(predicate, timeout=timeout, pending=pending)
            attached.append(True)
            console._console_attach_reconciled = False
            console._console_attach_reconcile_retry_exhausted = True
            await real_until(lambda: False, timeout=-1, pending=pending)

        monkeypatch.setitem(globals(), "until", until_now)
        with pytest.raises(AssertionError) as stalled:
            await ready_console(host, pilot, gateway)
    assert attached, stalled.value  # The real attach stalled: show why.
    for detail in (
        "attach not reconciled",
        "reconcile running=",
        "first sync complete=",
        "retries=",
        "exhausted=True",
        "refusals=",
    ):
        assert detail in str(stalled.value)


@pytest.mark.asyncio
async def test_enter_paints_a_sending_row_before_admission_and_validation():
    """AC#1/#2/#5/#6 at 80x24; the extended file runs 160x45 and 235x52."""
    await check_sending_row_before_admission((80, 24))


async def check_sending_row_before_admission(size: tuple[int, int]) -> None:
    """The frame on screen when the send starts is the acknowledgement.

    Nothing is held before admission. The frame is read twice: when the send
    starts (its first synchronous stretch can be the admission itself, so
    the acknowledgement must already be out) and when admission starts (what
    the user looks at through the block). Holding the send before admission
    instead, as this test first did, made every hand-off pass. Negative
    controls (mounted, TASK-33620.5 review): with
    the paint removed, or with the send handed off straight after the paint,
    nothing is written before the send starts; with admission not marked on
    the acknowledgement, the row is gone for several frames before the echo.

    Args:
        size: The terminal size the Console runs at.
    """
    host, gateway, timeline = build()
    async with host.run_test(size=size) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            at_send = mark_send_start(console, timeline)
            timeline.install()
            try:
                with mark_admission(console, timeline) as at_admission:
                    timeline.mark("enter")
                    press(host, "enter", "\r")
                    await until(gateway.validation_started.is_set)
                # The frame on screen when the send starts, and so through
                # its synchronous admission, is the whole acknowledgement.
                assert len(at_send) == 1 and len(at_admission) == 1
                for shown in (at_send[0], at_admission[0]):
                    assert shown is not None, "nothing was written before the send"
                    assert shown.user_row and shown.sending, shown
                    assert shown.tab_running and shown.run_chip, shown
                    assert not shown.header_idle, shown
                    assert not shown.empty_state, shown
                    assert not shown.empty_draft_reason, shown
                validating = paint_state(host)
                assert validating.run_chip, validating
                assert not validating.header_idle, validating
                assert not validating.empty_draft_reason, validating
                assert not validating.empty_state, validating
                assert gateway.stream_calls == 0
            finally:
                gateway.validation_release.set()
            await until(lambda: gateway.stream_calls == 1)
            await until(lambda: REPLY in "\n".join(_painted_lines(host)))
            timeline.uninstall()

    enter = timeline.index("enter")
    admission = timeline.index("admission")
    acknowledged = next(
        i
        for i, (kind, value) in enumerate(timeline.entries)
        if kind == "paint"
        and i > enter
        and value.user_row
        and value.sending
        and not value.header_idle
    )
    send = timeline.index("send")
    assert enter < acknowledged < send < admission < timeline.index("validation")
    assert timeline.index("validation") < timeline.index("provider")
    pending = timeline.paints_between("enter", "provider")
    # AC#6 in the harness: never an empty composer under an idle header with
    # no user row; AC#2: never the empty-draft reason or the empty state.
    assert not [
        i
        for i, paint in pending
        if not paint.draft_in_composer and not paint.user_row and paint.header_idle
    ]
    assert not [i for i, paint in pending if paint.empty_draft_reason]
    assert not [i for i, paint in pending if i > acknowledged and paint.empty_state]
    # Once acknowledged, the message stays until the store echo replaces it.
    # TASK-37145 batches the native remove/mount repaint; the old observation
    # of at most one missing commit was never a native teardown guarantee.
    # Keep the original allowance as an end-to-end gate, independent of the
    # controlled held-Unmount regression's stricter continuity assertion.
    after = [paint for i, paint in pending if i > acknowledged]
    gaps = [i for i, paint in enumerate(after) if not paint.user_row]
    assert len(gaps) <= 1, {"gaps": gaps, "context": timeline.gap_context}


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (160, 45)])
async def test_sending_paints_a_frame_before_the_row_and_the_send_waits_for_it(size):
    """TASK-38948 (owner ruling 2026-11-10): "Sending…" leads the row by a frame.

    The status line, composer and header show the send first, in a frame of
    their own; the user row mounts after that frame. Painting both in one
    frame made the Sending frame a full first-message reflow and render
    (Sending loop CPU median 56 ms, against 30 ms with the row a frame
    later). The send still starts only once the row is on screen.
    """
    host, gateway, timeline = build()
    async with host.run_test(size=size) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            at_send = mark_send_start(console, timeline)
            timeline.install()
            try:
                timeline.mark("enter")
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
            finally:
                gateway.validation_release.set()
            await until(lambda: gateway.stream_calls == 1)
            timeline.uninstall()

    enter, send = timeline.index("enter"), timeline.index("send")
    paints = [
        (i, value)
        for i, (kind, value) in enumerate(timeline.entries)
        if kind == "paint" and i > enter
    ]
    sending = next(i for i, paint in paints if paint.run_chip and not paint.header_idle)
    row = next(i for i, paint in paints if paint.user_row)
    assert sending < row, ("Sending and the row painted in one frame", paints)
    first = dict(paints)[sending]
    assert first.draft_in_composer and not first.empty_draft_reason, first
    # Owner ruling 2026-11-12 ("Accept the frame"): in a fresh chat the
    # "Sending…"-only frame still shows the empty transcript, an exception to
    # TASK-33620.5 AC#2 for that one frame. Clearing it there would put back
    # much of the CPU the reorder removed. Pinned so a change is deliberate.
    assert first.empty_state, ("the Sending frame no longer shows the empty state", first)
    assert not dict(paints)[row].empty_state, ("the row's frame shows the empty state", paints)
    assert row < send, ("the send started before the row's frame", paints)
    assert at_send and at_send[0] is not None and at_send[0].user_row, at_send


@pytest.mark.asyncio
async def test_a_batch_holding_the_sending_frame_still_draws_it_before_the_row(
    monkeypatch,
):
    """TASK-38948 review r13n-rev3: the deferred mount waits for the draw.

    Textual 8 runs the screen's after-refresh callbacks on an update tick
    even while a batch holds the frame back, so the row's mount could run
    before "Sending…" was drawn. Only the draw-flag check
    (``_sending_frame_pending``) keeps them apart here: a batch open from
    the paint until 50 ms after it.
    """
    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    real_paint = module.paint_acknowledgement
    host, gateway, timeline = build()

    async def paint_in_a_batch(screen, session_id):
        host._begin_batch()
        try:
            return await real_paint(screen, session_id)
        finally:
            asyncio.get_running_loop().call_later(0.05, host._end_batch)

    monkeypatch.setattr(module, "paint_acknowledgement", paint_in_a_batch)
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            timeline.install()
            try:
                timeline.mark("enter")
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
            finally:
                gateway.validation_release.set()
            await until(lambda: gateway.stream_calls == 1)
            timeline.uninstall()

    enter = timeline.index("enter")
    paints = [
        (i, value)
        for i, (kind, value) in enumerate(timeline.entries)
        if kind == "paint" and i > enter
    ]
    sending = next(i for i, paint in paints if paint.run_chip and not paint.header_idle)
    row = next(i for i, paint in paints if paint.user_row)
    assert sending < row, ("Sending and the row painted in one frame", paints)


@pytest.mark.asyncio
async def test_a_whole_sync_before_the_rows_frame_does_not_mount_the_row(monkeypatch):
    """TASK-38948: the row stays out of every projection until its own mount.

    A whole sync that ran between the paint and the row's deferred mount
    (2 of 24 received-intent sends) projected the pending row and mounted it
    before "Sending…" was drawn, so both shared one frame again.
    """
    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    mounted_by_sync: list[bool] = []
    real_paint = module.paint_acknowledgement

    async def paint_then_whole_sync(screen, session_id):
        mount = await real_paint(screen, session_id)
        await screen._sync_native_console_chat_ui()
        row_id = module.acknowledgement_for(screen).pending_row_id(session_id)
        mounted_by_sync.append(
            bool(row_id and list(screen.query(f"#console-message-{row_id}")))
        )
        return mount  # The hand-off still waits for the row's own mount.

    monkeypatch.setattr(module, "paint_acknowledgement", paint_then_whole_sync)
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            try:
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
            finally:
                gateway.validation_release.set()
            await until(lambda: gateway.stream_calls == 1)
            await pilot.pause()
            assert DRAFT in "\n".join(_painted_lines(host))
    assert mounted_by_sync == [False]


@pytest.mark.asyncio
async def test_an_acknowledged_enter_dispatches_once_its_status_line_is_laid_out(
    monkeypatch,
):
    """TASK-38718 review: the send waits for its acknowledgement, not every hop.

    ``_acknowledgement_laid_out`` looked for the run chip TASK-35160 retired,
    always missed it, and so every acknowledged Enter waited out all
    ``_PAINT_HOPS`` frame-length hops before it dispatched. It now reads the
    status line's run segment.
    """
    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    checks: list[tuple[int, bool]] = []
    laid_out = module._acknowledgement_laid_out
    hop = module._dispatch_once_laid_out

    def counted_hop(screen, session_id, dispatch, hops):
        checks.append((hops, laid_out(screen, session_id)))
        return hop(screen, session_id, dispatch, hops)

    monkeypatch.setattr(module, "_dispatch_once_laid_out", counted_hop)
    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            _console, _composer = await ready_console(host, pilot, gateway)
            try:
                press(host, "enter", "\r")
                await until(gateway.validation_started.is_set)
            finally:
                gateway.validation_release.set()
            await until(lambda: gateway.stream_calls == 1)
            await pilot.pause()
    assert checks, "the send never waited for its acknowledgement's layout"
    hops, shown = checks[-1]
    assert shown and hops < module._PAINT_HOPS, checks


# -- the acknowledgement's own rules (no app) ---------------------------------


def _ack(transcript: dict[str, list[str]] | None = None):
    """An acknowledgement over ``transcript`` (session id -> message ids)."""
    from tldw_chatbook.UI.Console_Modules.send_acknowledgement import (
        ConsoleSendAcknowledgement,
    )

    released: list[int] = []
    ids = {} if transcript is None else transcript
    ack = ConsoleSendAcknowledgement(
        lambda: released.append(1), lambda session_id: list(ids.get(session_id, ()))
    )
    return ack, released


def _admit(ack, token, session_id: str = "s1"):
    """Hand ``token``'s turn to the runtime the way the admission does."""
    with ack.dispatching(token):
        callback = ack.custody_callback(session_id)
        ack.mark_admitted(session_id)
    return callback


def _message(role, message_id: str):
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage

    return ConsoleChatMessage(role=role, content="x", id=message_id)


def test_acknowledgement_row_stands_in_until_the_store_echo_lands():
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole as Role

    ack, released = _ack({"s1": ["old-user"]})
    old = _message(Role.USER, "old-user")
    token = ack.begin("s1", DRAFT)
    assert token is not None
    assert ack.begin("s1", "second") is None  # one per session
    other = ack.begin("s2", "another tab")  # never blocked by s1's turn
    assert other is not None and ack.active_for("s2")
    ack.release(other)
    released.clear()

    pending = ack.project("s1", [old])
    assert [row.id for row in pending][0] == "old-user"
    assert pending[-1].content == DRAFT and pending[-1].status == "pending"
    assert ack.project("other-session", [old]) == [old]
    assert ack.active_for("s1") and not ack.active_for("other-session")
    assert ack.run_copy("s1") == "Sending…"

    _admit(ack, token)
    echo = _message(Role.USER, "echo")
    # TASK-33620.15.20: the echo alone releases the send (Send, the Run chip
    # and the tab read the turn's own state), but its row stands in for the
    # echo until the turn writes its next row, so both land in one layout.
    assert ack.project("s1", [old, echo]) == [old, pending[-1]]
    assert not ack.active_for("s1")
    assert released == []  # nothing is owed: the projection renders it
    reply = _message(Role.ASSISTANT, "reply")
    assert ack.project("s1", [old, echo, reply]) == [old, echo, reply]
    assert ack.project("s1", [old, echo]) == [old, echo]  # it stood in once
    assert released == []


def test_only_the_sends_own_echo_releases_its_row():
    """A USER row another action adds is never taken for the echo.

    PR #3022 review: an Edit & resend sibling landing while the Enter awaits
    admission released the row, as any new USER id did. The echo is written
    only by the turn the runtime admits, so it is the first USER row the
    session gains after that hand-off.
    """
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole as Role

    transcript = {"s1": ["old-user"]}
    ack, released = _ack(transcript)
    sibling = _message(Role.USER, "edit-resend-sibling")
    token = ack.begin("s1", DRAFT)
    assert ack.project("s1", [sibling])[-1].status == "pending"
    assert ack.active_for("s1")
    transcript["s1"] = ["edit-resend-sibling"]
    _admit(ack, token)
    # Admitted, its echo not written yet: the sibling is still not it.
    assert ack.project("s1", [sibling])[-1].status == "pending"
    echo = _message(Role.USER, "echo")
    reply = _message(Role.ASSISTANT, "reply")
    assert ack.project("s1", [sibling, echo, reply]) == [sibling, echo, reply]
    assert not ack.active_for("s1") and released == []


def test_a_standing_in_row_leaves_when_its_echo_fails_goes_or_custody_ends():
    """TASK-33620.15.20: the stand-in never outlives what it stands in for.

    It goes once the echo is no longer a plain row (a send-blocked echo shows
    at once), once the echo is gone, and once the turn's custody ends with
    the echo still alone (a refusal after the echo); only that last release
    is outside a projection, so only it asks for a repaint.
    """
    from dataclasses import replace

    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole as Role

    old = _message(Role.USER, "old-user")
    echo = _message(Role.USER, "echo")

    def standing_in():
        ack, released = _ack({"s1": ["old-user"]})
        token = ack.begin("s1", DRAFT)
        callback = _admit(ack, token)
        stand_in = ack.project("s1", [old, echo])[-1]
        assert stand_in.status == "pending" and stand_in.content == DRAFT
        return ack, released, callback

    ack, released, _ = standing_in()
    failed = replace(echo, status="failed")
    assert ack.project("s1", [old, failed]) == [old, failed]
    assert ack.project("s1", [old, echo]) == [old, echo] and released == []

    ack, released, _ = standing_in()
    assert ack.project("s1", [old]) == [old]
    assert ack.project("s1", [old, echo]) == [old, echo] and released == []

    ack, released, callback = standing_in()
    assert ack.project("other-session", [old, echo]) == [old, echo]
    callback(False)
    assert released == [1]
    assert ack.project("s1", [old, echo]) == [old, echo]
    callback(False)
    assert released == [1]  # a stale token releases nothing


def test_acknowledgement_released_when_custody_ends_without_an_echo():
    ack, released = _ack()
    token = ack.begin("s1", DRAFT)
    with ack.dispatching(token):
        callback = ack.custody_callback("s1")
        assert ack.custody_callback("other-session") is None
        ack.mark_admitted("s1")
    assert callback is not None
    ack.dispatch_finished(token)  # admitted: the turn still owns the row
    assert ack.active_for("s1") and released == []
    callback(False)  # e.g. durable commit failed, turn refused
    assert not ack.active_for("s1") and released == [1]
    callback(False)
    assert released == [1]  # a stale token never releases a newer send


def test_admission_binds_only_to_the_enter_whose_send_is_running():
    """An admission made for an earlier Enter never claims a newer one's row.

    A hook review's worker admits its turn later, with the Enter that started
    it (whose row was released when the review opened) still bound; a newer
    Enter's row in the same tab must not become "admitted" by it, or that row
    would outlive a refused send.
    """
    ack, released = _ack()
    earlier = ack.begin("s1", DRAFT)
    ack.dispatch_finished(earlier)  # the review opened: no turn admitted yet
    newer = ack.begin("s1", "a newer draft")
    with ack.dispatching(earlier):  # the review worker admits its own turn
        assert ack.custody_callback("s1") is None
        ack.mark_admitted("s1")
    assert ack.custody_callback("s1") is None  # outside any dispatch
    ack.dispatch_finished(newer)  # the newer send was refused
    assert not ack.active_for("s1") and released == [1, 1]


def test_acknowledgement_released_when_dispatch_admits_no_turn():
    ack, released = _ack()
    token = ack.begin("s1", DRAFT)
    ack.dispatch_finished(token)
    assert not ack.active_for("s1") and released == [1]
    newer = ack.begin("s1", DRAFT)
    ack.release(token)
    assert ack.active_for("s1")
    ack.release(newer)
    assert released == [1, 1]


def test_a_release_reopens_the_transcript_gate_the_paint_went_past():
    """TASK-38994: a refusal that writes no store row still repaints.

    The paint pushes the pending row straight to the transcript, so the tick
    gate can still hold its token from before Enter. A release that changes
    nothing else the gate compares (``accept_turn`` raising, a hook refusal)
    matched that token, and "Sending…" stayed painted on an idle Console.
    """
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    screen = SimpleNamespace(
        _console_transcript_sync_token=("the gate's token from before Enter",),
        _last_native_transcript_refresh_key=("refresh key",),
        _console_sync_in_progress=True,  # a running pass is re-armed
        _console_sync_requested=False,
    )
    module._resync(screen)
    assert screen._console_transcript_sync_token is None
    assert screen._last_native_transcript_refresh_key is None
    assert screen._console_sync_requested


def test_a_release_forgets_the_pushed_controls_the_paint_went_past():
    """TASK-33621.59: a send that ends where it began repaints the header.

    The paint pushes "running" straight to the Workbench header, past the
    push cache (``_push_console_control_state_if_changed``). Live, Stop
    pressed during a held durable commit that then failed put the message
    back in the draft. No whole sync had run during the send, so the
    release's sync derived exactly the state pushed before Enter, skipped
    the push, and the header read "Running" on an idle Console until the
    next send.
    """
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    screen = SimpleNamespace(
        _console_transcript_sync_token=("the gate's token from before Enter",),
        _last_native_transcript_refresh_key=("refresh key",),
        _last_console_workbench_state="the Workbench state pushed before Enter",
        _console_sync_in_progress=True,  # a running pass is re-armed
        _console_sync_requested=False,
    )
    module._resync(screen)
    assert screen._last_console_workbench_state is None
    assert screen._console_sync_requested


def test_acknowledgement_marks_its_tab_running_but_keeps_approval():
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunMarker as Marker

    ack, _released = _ack()
    assert ack.overlay_run_markers({"s1": Marker.NONE}) == {"s1": Marker.NONE}
    ack.begin("s1", DRAFT)
    assert ack.overlay_run_markers({"s1": Marker.NONE}) == {"s1": Marker.RUNNING}
    assert ack.overlay_run_markers({"s1": Marker.NEEDS_APPROVAL}) == {
        "s1": Marker.NEEDS_APPROVAL
    }
    assert ack.overlay_run_markers(None) is None


def test_sending_presentation_replaces_the_empty_draft_reason():
    """AC#2 at the derivation: Sending refuses with the queue reason."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleControllerActivity
    from tldw_chatbook.Chat.console_display_state import (
        QUEUE_REASON_PREPARING,
        SEND_LABEL_SENDING,
        build_console_disabled_reason,
    )
    from tldw_chatbook.Chat.console_prompt_queue import ConsolePromptQueueRegistry
    from tldw_chatbook.UI.Console_Modules.prompt_queue import (
        derive_prompt_queue_presentation,
    )

    def activity(*, occupies: bool) -> ConsoleControllerActivity:
        return ConsoleControllerActivity(
            session_id="s1",
            occupies_slot=occupies,
            preparing_before_acceptance=occupies,
            accepted_live_turn=False,
            needs_approval=False,
            queued_count=0,
            queue_paused=False,
            terminal_notification_eligible=False,
        )

    empty = ConsolePromptQueueRegistry().snapshot("s1")
    idle = derive_prompt_queue_presentation(empty, activity(occupies=False))
    assert idle.send_label == "Send" and idle.send_enabled
    sending = derive_prompt_queue_presentation(
        empty, activity(occupies=False), sending=True
    )
    assert sending.send_label == SEND_LABEL_SENDING
    assert sending.send_enabled is False
    assert sending.send_tooltip == QUEUE_REASON_PREPARING
    validating = derive_prompt_queue_presentation(
        empty, activity(occupies=True), sending=True
    )
    assert validating.send_label == "Preparing..."
    reason = build_console_disabled_reason(
        action_id="send",
        has_draft=False,
        send_blocked=True,
        send_label=sending.send_label,
        queue_blocked_reason=sending.send_tooltip,
    )
    assert reason == QUEUE_REASON_PREPARING


def _stash(text: str, *, typed_raw: bool = False, pasted: bool = False):
    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleDraftStash

    return ConsoleDraftStash(
        segments=[], text=text, has_paste=pasted, raw_cli_prefix_typed=typed_raw
    )


class _Controller:
    """An idle (or busy) Console controller, as the acknowledgement reads it."""

    def __init__(self, **activity) -> None:
        from types import SimpleNamespace

        from tldw_chatbook.Chat.console_chat_models import (
            ConsoleControllerActivity,
            ConsoleRunStatus,
        )

        fields = {
            "session_id": "s1",
            "occupies_slot": False,
            "preparing_before_acceptance": False,
            "accepted_live_turn": False,
            "needs_approval": False,
            "queued_count": 0,
            "queue_paused": False,
            "terminal_notification_eligible": False,
        }
        self._activity = ConsoleControllerActivity(**{**fields, **activity})
        self.run_state = SimpleNamespace(status=ConsoleRunStatus.IDLE)

    def activity_for(self, _session_id):
        return self._activity

    def run_state_for(self, _session_id):
        from types import SimpleNamespace

        return SimpleNamespace(is_stop_allowed=False)

    def trace_call_recovery_preparation(self):
        return None


def test_only_an_idle_chat_draft_is_acknowledged(monkeypatch):
    """A typed ``! `` local command is skipped; any other ``!`` text is chat."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    def text_for(stash, controller=None):
        screen = SimpleNamespace(_console_chat_controller=controller or _Controller())
        return module._acknowledged_text(screen, stash, "s1")

    assert text_for(_stash(DRAFT)) == DRAFT
    assert text_for(_stash("! ls", typed_raw=True)) is None
    assert text_for(_stash("! ls", pasted=True)) == "! ls"
    assert text_for(_stash("!important: read this")) == "!important: read this"
    # An escaped local command is chat, sent (and echoed) without the escape.
    assert text_for(_stash(r"\! ls", typed_raw=True)) == "! ls"
    assert text_for(_stash("/help")) is None
    assert text_for(_stash("   ")) is None
    assert text_for(None) is None
    assert text_for(_stash(DRAFT), _Controller(queued_count=1)) is None
    assert text_for(_stash(DRAFT), _Controller(occupies_slot=True)) is None
    assert text_for(_stash(DRAFT), _Controller(accepted_live_turn=True)) is None
    # TASK-33621.2: behind a Blocked turn the send is refused, never sent.
    monkeypatch.setattr(
        module, "blocked_turn_reason", lambda _controller: "trace capture blocked"
    )
    assert text_for(_stash(DRAFT)) is None


@pytest.mark.parametrize("prior_ack", [False, True])
@pytest.mark.parametrize(
    "activity",
    [
        {"queued_count": 10},
        {"occupies_slot": True},
        {"occupies_slot": True, "preparing_before_acceptance": True},
    ],
    ids=["queue-full", "run-hold", "another-preparing"],
)
def test_refused_press_never_owns_the_composer_height(activity, prior_ack):
    """A refused edited capture cannot replace an earlier send's geometry owner."""
    from dataclasses import replace
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules import send_acknowledgement as module

    marked = []
    callbacks = []
    composer = SimpleNamespace(note_draft_sending=marked.append)

    def enqueue(*args):
        callbacks.append(args)
        return True

    async def send(**_kwargs):
        return False

    screen = SimpleNamespace(
        _console_chat_controller=_Controller(),
        _console_composer_or_none=lambda: composer,
        _send_console_message_from_visible_action=send,
        call_later=enqueue,
        app=SimpleNamespace(call_later=enqueue),
    )
    original = _stash(DRAFT)
    if prior_ack:
        module._schedule(
            screen, module._SendFlight(), module._Request("s1", original, None)
        )
        assert marked == [original], "an acknowledged send must hold its own draft"
    previous = list(marked)
    ack = module.acknowledgement_for(screen)
    previous_row = ack.pending_row_id("s1")
    screen._console_chat_controller = _Controller(**activity)
    newer = replace(
        original, text="New unsent draft", edit_serial=original.edit_serial + 1
    )
    module._schedule(screen, module._SendFlight(), module._Request("s1", newer, None))
    assert callbacks, "the refused press must still follow normal dispatch"
    assert ack.pending_row_id("s1") == previous_row
    assert (
        marked == previous
    ), "a refused capture replaced the actual send's height owner"

@pytest.mark.asyncio
async def test_a_refused_acknowledged_enter_repaints_its_refusal(
    tmp_path, monkeypatch
):
    """TASK-33620.1: a dispatch refusal must not leave "Sending…" painted.

    The transcript tick gate keyed the acknowledgement on the object existing,
    so releasing a refused send's row changed nothing it compared; with no run
    ticking, an idle Console kept painting "Sending…" and never painted the
    refusal row the dispatch had stored. Any dispatch refusal shows it (here
    the archive-in-progress reason; live, the emergency stop's).
    """
    from textual.widgets import Static

    from Tests.UI.test_console_visible_turn_attention import (
        _console_app,
        _reach_console,
    )
    from tldw_chatbook.Chat.console_display_state import ConsoleBlockedReason, CONSOLE_BLOCKER_ARCHIVE_INFLIGHT

    refusal = "Archive change in progress. Your draft is preserved."
    app, gateway = _console_app(tmp_path)
    async with app.run_test(size=(160, 45), notifications=True) as pilot:
        chat = await _reach_console(app, pilot, "explore_home")
        await until(lambda: chat._console_attach_reconciled and not chat._console_attach_reconcile_running)
        # TASK-41643 (ADR-356 rule 4): the received route treats a replaced
        # class method as stock (it computes the gate's answer itself), so the
        # custom gate goes on this screen, which sends it the ordinary way.
        monkeypatch.setattr(
            chat, "_console_send_gate", lambda: ConsoleBlockedReason(refusal, code=CONSOLE_BLOCKER_ARCHIVE_INFLIGHT)
        )
        composer = chat.query_one("#console-native-composer", ConsoleComposerBar)
        assert chat._hooks._permissions().snapshot().ready
        composer.focus()
        await pilot.pause(0.2)
        composer.load_draft("say refused")
        await pilot.pause(0.1)
        await pilot.press("enter")

        def painted() -> list[str]:
            transcript = chat.query_one("#console-native-transcript")
            return [str(widget.content) for widget in transcript.query(Static)]

        for _ in range(60):
            if any(refusal in text for text in painted()):
                break
            await pilot.pause(0.05)
        assert gateway.payloads == []
        assert any(refusal in text for text in painted()), painted()
        assert not any("Sending…" in text for text in painted()), painted()
