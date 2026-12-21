"""The Console re-freezes its long-lived heap only at idle points (TASK-33620.15.3).

Live profiling (2026-10-10) found ~70 ms of main-thread generation-2
collection in every send window: ADR-198 froze only the boot heap, so each
pass rescanned everything the Console built after boot. The Console now asks
the process's ``IdleHeapRefreezer`` for a re-freeze when its transcript shows
a different conversation and when a run settles (the transcript poll's stop
edge), and the request is dropped while a send is in flight.

This drives the real ChatScreen send path (the send-acknowledgement harness:
driver-delivered Enter, an in-memory ChaChaNotes store, a provider gateway
that holds validation open) with a recording refreezer in place of the real
collector calls.
"""

from __future__ import annotations

import asyncio
import contextvars
import gc
import threading
import weakref
from functools import partial
from types import SimpleNamespace

import pytest
from textual.screen import Screen

from Tests.UI.test_console_send_acknowledgement import (
    REPLY,
    HeldAdmission,
    _painted_lines,
    build,
    eager_tasks,
    press,
    ready_console,
    until,
)
from tldw_chatbook.UI.Console_Modules import transcript as console_transcript
from tldw_chatbook.Utils import ui_responsiveness
from tldw_chatbook.Utils.ui_responsiveness import IdleHeapRefreezer

pytestmark = pytest.mark.bootstrap_profile


class BusySampler:
    """Observe every actual loop turn without scheduling additional turns."""

    _MISSING = object()

    def __init__(self, console) -> None:
        self.samples: list[bool] = []
        self._loop = asyncio.get_running_loop()
        self._previous = self._loop.__dict__.get("_run_once", self._MISSING)
        original = self._loop._run_once
        context = contextvars.copy_context()
        self._active = True

        def sample():
            self.samples.append(console_transcript._console_heap_busy(console))

        def observe():
            if self._active:
                context.run(sample)
            original()

        self._observe = observe
        sample()
        self._loop._run_once = observe

    def stop(self) -> None:
        self._active = False
        if self._loop._run_once is self._observe:
            if self._previous is self._MISSING:
                del self._loop._run_once
            else:
                self._loop._run_once = self._previous


async def test_busy_sampler_detects_a_single_event_loop_turn_gap() -> None:
    """Observing real loop turns must still detect a one-turn custody gap."""
    console = BusyScreen()
    console._console_send_flight.tasks.add(object())
    loop = asyncio.get_running_loop()
    previous_override = vars(loop).get("_run_once")
    sampler = BusySampler(console)
    try:
        await asyncio.sleep(0)
        console._console_send_flight.tasks.clear()
        await asyncio.sleep(0)
        console._console_send_flight.tasks.add(object())
        await asyncio.sleep(0)
    finally:
        sampler.stop()
        sampler.stop()
    assert vars(loop).get("_run_once") is previous_override
    assert sampler.samples[0] is True
    assert False in sampler.samples
    assert sampler.samples[-1] is True


async def test_the_busy_sampler_lets_an_idle_loop_sleep() -> None:
    """The sampler reads every loop turn but adds no turns of its own.

    A sampler that re-queued itself with ``sleep(0)`` never let the loop block
    in its selector. On CI's Linux runners the loop thread then kept taking
    the GIL back, and the send's worker-thread steps starved until the
    mounted test's 15 s wait gave up and stopped the sampler (TASK-40334).
    """
    sampler = BusySampler(BusyScreen())
    try:
        await asyncio.sleep(0.2)  # one timer: an idle loop sleeps through it
    finally:
        sampler.stop()
    # One sample at start, then one per turn: more than one proves the
    # observer fired; a spinning sampler makes hundreds of turns here.
    assert 1 < len(sampler.samples) <= 20, (
        f"the sampler turned an idle loop {len(sampler.samples)} times in 0.2 s"
    )


def sending(console) -> bool:
    """Whether the Console has a visible send in flight (its Enter was handled)."""
    flight = getattr(console, "_console_send_flight", None)
    return flight is not None and bool(flight.tasks)


def recording_refreezer(timeline) -> tuple[IdleHeapRefreezer, list[str]]:
    """A refreezer that marks the harness timeline instead of freezing."""
    reasons: list[str] = []

    def refreeze(reason: str) -> int:
        reasons.append(reason)
        timeline.mark(f"refreeze:{reason}")
        return 0

    refreezer = IdleHeapRefreezer(
        quiet_seconds=0.05,
        compaction_quiet_seconds=0.05,
        enabled=lambda: True,
        refreeze=refreeze,
        compact=lambda reason: refreeze(reason) or 1_000_000,
        freeze_count=lambda: 1_000_000,
    )
    return refreezer, reasons


async def test_console_refreezes_after_painting_a_conversation_and_after_a_run_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC#4/#5: re-freezes at the paint and the settle, never from Enter to the provider.

    Args:
        monkeypatch: Installs the recording refreezer as the process's.
    """
    host, gateway, timeline = build()
    refreezer, reasons = recording_refreezer(timeline)
    monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            await until(lambda: "conversation_painted" in reasons)

            held = HeldAdmission(console)
            sampler = None
            try:
                timeline.mark("enter")
                press(host, "enter", "\r")
                await until(lambda: sending(console))
                sampler = BusySampler(console)
                # Before acceptance: only the send's own flight marks it.
                await until(held.entered.is_set)
                busy_in_admission = console_transcript._console_heap_busy(console)
                console_transcript.request_console_heap_refreeze(
                    console, "admission_probe"
                )
                await asyncio.sleep(0.3)  # well past the quiet period
                held.release.set()
                # Accepted, provider not yet called: the turn's custody marks it.
                await until(gateway.validation_started.is_set)
                busy_mid_send = console_transcript._console_heap_busy(console)
                console_transcript.request_console_heap_refreeze(
                    console, "mid_send_probe"
                )
                await asyncio.sleep(0.3)
                gateway.validation_release.set()
                await until(lambda: gateway.stream_calls == 1)
                sampler.stop()
                await until(lambda: REPLY in "\n".join(_painted_lines(host)))
                await until(lambda: "run_settled" in reasons, timeout=20)
                idle_after_the_run = console_transcript._console_heap_busy(console)

                await host.push_screen(Screen())
                await pilot.pause()
                busy_under_another_screen = console_transcript._console_heap_busy(
                    console
                )
            finally:
                held.release.set()
                gateway.validation_release.set()
                if sampler is not None:
                    sampler.stop()

    assert busy_in_admission, "a send being admitted did not hold the re-freeze off"
    assert busy_mid_send, "an accepted send did not hold the re-freeze off"
    assert len(sampler.samples) > 20, sampler.samples
    gaps = [index for index, busy in enumerate(sampler.samples) if not busy]
    assert gaps == [], (
        f"the Console read idle on {len(gaps)} of {len(sampler.samples)} loop "
        "turns between Enter and the provider call"
    )
    assert "admission_probe" not in reasons
    assert "mid_send_probe" not in reasons
    assert not idle_after_the_run
    assert busy_under_another_screen
    enter, provider = timeline.index("enter"), timeline.index("provider")
    inside = [
        value
        for index, (kind, value) in enumerate(timeline.entries)
        if kind == "event"
        and str(value).startswith("refreeze:")
        and enter < index < provider
    ]
    assert inside == []
    assert timeline.index("refreeze:run_settled") > provider


async def test_console_asks_for_a_refreeze_when_it_is_shown_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-40608 (ADR-198, 2026-11-26): coming back to the Console is an idle point too.

    Another screen's widgets are garbage once it is gone, and nothing asked for
    maintenance on the way back, so the next turn's full collections rescanned
    them. The request is made when the Console is on top again, never while it
    is covered and not for the mount's own resume.

    Args:
        monkeypatch: Installs the recording refreezer as the process's.
    """
    host, gateway, timeline = build()
    refreezer, reasons = recording_refreezer(timeline)
    monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, _composer = await ready_console(host, pilot, gateway)
            # Paint can precede the deferred mount resume. Covering the Console
            # then would make the return consume the mount's one-shot token.
            await until(
                lambda: (
                    "conversation_painted" in reasons
                    and console._console_attach_reconciled
                    and not console._console_mount_visit_refreshed
                )
            )
            at_first_sight = reasons.count("console_resumed")

            await host.push_screen(Screen())
            await pilot.pause()
            await asyncio.sleep(0.3)  # well past the quiet period
            while_covered = reasons.count("console_resumed")
            covered = console_transcript._console_heap_busy(console)

            await host.pop_screen()
            await until(lambda: reasons.count("console_resumed") > while_covered)
            idle_again = not console_transcript._console_heap_busy(console)

    assert at_first_sight == 0, "the mount's own resume asked for a re-freeze"
    assert covered and while_covered == 0, "a re-freeze ran under another screen"
    assert idle_again
    assert reasons.count("console_resumed") == 1


class BusyScreen:
    """Only what the busy check reads, every part idle until a case sets one."""

    def __init__(self) -> None:
        self._closing = False
        self._closed = False
        self.app_instance = None
        self.app = SimpleNamespace(screen=self)
        self._console_send_flight = SimpleNamespace(tasks=set(), deferred=None)
        self._console_pending_send = None
        self._console_transcript_sync_timer = None
        self.poll_needed = False

    def _console_transcript_poll_needed(self) -> bool:
        return self.poll_needed


def _closing(screen: BusyScreen) -> None:
    screen._closing = True


def _covered(screen: BusyScreen) -> None:
    screen.app.screen = object()  # a modal or another screen on top


def _pressed(screen: BusyScreen) -> None:
    screen._console_send_flight.tasks.add(object())


def _deferred(screen: BusyScreen) -> None:
    screen._console_send_flight.deferred = object()


def _pending(screen: BusyScreen) -> None:
    screen._console_pending_send = object()


def _polling(screen: BusyScreen) -> None:
    screen._console_transcript_sync_timer = object()


def _live_before_the_poll(screen: BusyScreen) -> None:
    screen.poll_needed = True


@pytest.mark.parametrize("owner", ["admitted", "lock", "custody", "shutdown"])
async def test_global_foreground_owners_hold_idle_maintenance_before_controller(owner):
    """Navigation admission/lock and early runtime custody are independent owners."""
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.app_navigation import NavigationMixin
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    class Host(NavigationMixin):
        _screen_navigation_in_progress = TldwCli._screen_navigation_in_progress

    screen = BusyScreen()
    app = Host()
    app.screen = screen
    app.console_runtime = ConsoleRuntime(app, canvas_enabled_reader=lambda: False)
    screen.app = app
    assert not console_transcript._console_heap_busy(screen)
    if owner == "admitted":
        # Real admission queues behind a lock owned by another operation.
        await app._screen_navigation_lock().acquire()
        message = SimpleNamespace(
            target_ownership_committed=False, report_completion=lambda _: None
        )
        task = asyncio.create_task(app._run_admitted_screen_navigation(message))
        await asyncio.sleep(0)
        assert app._screen_navigation_calls
        app._screen_navigation_lock().release()
        # The call remains admitted until its task's finally runs, even now
        # that the FIFO lock reads free.
        assert not app._screen_navigation_in_progress()
    elif owner == "lock":
        await app._screen_navigation_lock().acquire()
    elif owner == "custody":
        app.console_runtime._register_custody(
            None, received_intent=SimpleNamespace(turn_id="early", session_id="other")
        )
        assert app.console_runtime._chat_controller is None
    else:
        app._shutting_down = True
    try:
        assert console_transcript._console_heap_busy(screen), owner
    finally:
        if owner == "admitted":
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        elif owner == "lock":
            app._screen_navigation_lock().release()
        elif owner == "custody":
            app.console_runtime._release_custody("early")
        await app.console_runtime.dispose()


async def test_mounted_received_custody_blocks_completion_and_idle_timer_reclaims(
    monkeypatch,
):
    """A real received read owns the loop; the later real timer collects cycles."""
    from Tests.UI.test_console_received_intent_feedback import (
        _held_received_record,
        _received_console_case,
        _send,
    )

    class Cycle:
        pass

    gc.unfreeze()
    try:
        async with _received_console_case(monkeypatch, "warmup-idle") as case:
            refreezer = IdleHeapRefreezer(
                quiet_seconds=0.05,
                compaction_quiet_seconds=0.1,
                enabled=lambda: True,
                min_growth=10_000_000,
            )
            monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
            _send(case, "enter")
            record = await _held_received_record(case)
            assert record.request is None and record.task is not None
            await asyncio.to_thread(
                case.host.call_from_thread,
                case.host.app_instance._finish_first_send_warmup,
            )
            await asyncio.sleep(0.15)
            assert not refreezer.actions, (
                "maintenance ran during actual received custody"
            )
            case.probe.release.set()
            await until(lambda: not case.runtime.has_custodied_turns(), timeout=20)
            await until(
                lambda: not console_transcript._console_heap_busy(case.console),
                timeout=20,
            )
            cycle = Cycle()
            cycle.self = cycle
            reference = weakref.ref(cycle)
            gc.collect(2)
            del cycle
            # No explicit collect after retirement: the mounted Console's
            # actual timer and real IdleHeapRefreezer must reclaim it.
            await asyncio.to_thread(
                case.host.call_from_thread,
                case.host.app_instance._finish_first_send_warmup,
            )
            # A prior run-settled timer can reclaim the cycle before this
            # warmup request fires. Observe both outcomes within the same bound.
            await until(
                lambda: (
                    reference() is None
                    and ("refreeze", "first_send_preimport") in refreezer.actions
                ),
                timeout=10,
            )
            assert ("refreeze", "first_send_preimport") in refreezer.actions
    finally:
        gc.unfreeze()


@pytest.mark.parametrize(
    "hold",
    [
        _closing,
        _covered,
        _pressed,
        _deferred,
        _pending,
        _polling,
        _live_before_the_poll,
    ],
    ids=lambda hold: hold.__name__.strip("_"),
)
def test_each_part_of_the_send_window_alone_holds_the_refreeze_off(hold) -> None:
    """AC#4: every state from Enter to a settled run reads busy on its own.

    The mounted test above walks one send, where several parts overlap, so a
    part that only one path relies on (a run still live before its transcript
    poll starts, a fleet wake delivering, a change review pending) could be
    dropped with that test still green. Each case sets one part alone.

    Args:
        hold: Sets one part of the busy state on an otherwise idle screen.
    """
    idle = BusyScreen()
    assert not console_transcript._console_heap_busy(idle), "the idle screen read busy"
    screen = BusyScreen()
    hold(screen)
    assert console_transcript._console_heap_busy(screen)


class PaintedScreen:
    """Only what the paint policy reads: the (session, conversation) shown."""

    def __init__(self) -> None:
        self._console_chat_store = SimpleNamespace(active_session_id="s1")
        self.conversation = "c1"
        self.timers: list[tuple[float, object]] = []

    def _current_console_conversation_id(self) -> str:
        return self.conversation

    def set_timer(self, delay: float, callback) -> None:
        self.timers.append((delay, callback))


def test_switching_away_from_a_transcript_frozen_while_shown_owes_a_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Console notes stranded garbage only when the outgoing rows were frozen.

    The transcript is rebuilt on every switch, so rows a freeze caught while
    shown become garbage no collection reaches. Rows replaced before any
    freeze are ordinary garbage, which the re-freeze's own full collection
    reclaims.

    Args:
        monkeypatch: Installs a recording refreezer and a settable freeze epoch.
    """
    epoch = [0]
    monkeypatch.setattr(console_transcript, "heap_freeze_epoch", lambda: epoch[0])
    refreezer = IdleHeapRefreezer(
        enabled=lambda: True,
        refreeze=lambda reason: 0,
        compact=lambda reason: 1_000_000,
        freeze_count=lambda: 1_000_000,
        min_growth=10_000_000,
    )
    monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
    screen = PaintedScreen()

    console_transcript.note_console_conversation_painted(screen)
    assert len(screen.timers) == 1, "the first paint asked for no re-freeze"
    console_transcript.note_console_conversation_painted(screen)
    assert len(screen.timers) == 1, "a repaint of the same conversation asked again"

    screen.conversation = "c2"  # switched before anything froze c1's rows
    console_transcript.note_console_conversation_painted(screen)
    assert len(screen.timers) == 2
    assert not refreezer.compaction_due(), "unfrozen rows were reported stranded"

    epoch[0] += 1  # a re-freeze ran while c2 was shown
    screen._console_chat_store.active_session_id = "s2"  # another tab
    console_transcript.note_console_conversation_painted(screen)
    assert len(screen.timers) == 3
    assert refreezer.compaction_due(), "rows frozen while shown were left stranded"


def test_a_new_chat_gaining_its_conversation_id_is_not_a_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first send that persists a new chat keeps its rows: nothing is stranded.

    The (session, conversation) key goes from ``(s1, None)`` to ``(s1, id)``
    when a new chat's first send persists it, but the transcript matches rows
    by message id, so no row is replaced. Noting that as stranded garbage
    made the next idle moment pay a full-heap compaction for nothing. The
    freeze epoch recorded while the new chat was shown carries over, so a
    later real switch still owes the compaction for rows frozen back then.

    Args:
        monkeypatch: Installs a recording refreezer and a settable freeze epoch.
    """
    epoch = [0]
    monkeypatch.setattr(console_transcript, "heap_freeze_epoch", lambda: epoch[0])
    refreezer = IdleHeapRefreezer(
        enabled=lambda: True,
        refreeze=lambda reason: 0,
        compact=lambda reason: 1_000_000,
        freeze_count=lambda: 1_000_000,
        min_growth=10_000_000,
    )
    monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
    screen = PaintedScreen()
    screen.conversation = None  # a new chat, not yet persisted

    console_transcript.note_console_conversation_painted(screen)
    epoch[0] += 1  # a re-freeze ran while the new chat was shown
    screen.conversation = "c1"  # its first send persisted it
    console_transcript.note_console_conversation_painted(screen)
    assert not refreezer.compaction_due(), "persisting a new chat stranded its rows"

    screen.conversation = "c2"  # a real switch in the same tab
    console_transcript.note_console_conversation_painted(screen)
    assert refreezer.compaction_due(), (
        "the rows frozen while the new chat was shown were left stranded"
    )


def _with_preimport_passes(app: SimpleNamespace) -> SimpleNamespace:
    """Give a fake app the real ``TldwCli.screen_preimport_running``, no pass started.

    The Console asks the app through that public accessor, not by reading
    its pre-import threads by name (the app string-lookup census).
    """
    from tldw_chatbook.app import TldwCli

    app._screen_preimport_thread = app._initial_screen_preimport_thread = None
    app.screen_preimport_running = partial(TldwCli.screen_preimport_running, app)
    return app


@pytest.mark.parametrize(
    "pass_thread", ["_screen_preimport_thread", "_initial_screen_preimport_thread"]
)
def test_a_running_pre_import_pass_holds_idle_maintenance_off(pass_thread) -> None:
    """No runtime re-freeze lands inside a pre-import pass (TASK-33620.15.57).

    A pass's modules are long-lived, and its closing boot freeze moves them
    into the baseline. Live, the Console's paint request fired while the
    screen-route pass was still importing: its re-freeze froze the routes
    imported so far, which counted as growth, and the pass's own freeze then
    credited only what was left. On origin/dev 29592ecc9b (TASK-33620.15.51)
    that growth made a compaction due in 4 of 36 launches, and the first
    reply's maintenance compacted on the UI loop for 241-298 ms.

    Negative control: once the pass's thread has ended, the same idle
    screen reads idle.

    Args:
        pass_thread: Which of the app's pre-import threads is running.
    """
    release = threading.Event()
    thread = threading.Thread(target=release.wait, daemon=True)
    screen = BusyScreen()
    setattr(_with_preimport_passes(screen.app), pass_thread, thread)
    assert not console_transcript._console_heap_busy(screen), (
        "an unstarted pass held it"
    )
    thread.start()
    try:
        assert console_transcript._console_heap_busy(screen), (
            "idle maintenance could run inside the pre-import pass"
        )
    finally:
        release.set()
        thread.join(timeout=5)
    assert not console_transcript._console_heap_busy(screen)  # negative control


class _Ops:
    """A fake collector: what each re-freeze and walk was asked for."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def refreeze(self, reason: str) -> int:
        self.calls.append(f"refreeze:{reason}")
        return 0

    def compact(self, reason: str) -> int:
        self.calls.append(f"compact:{reason}")
        return 1_000_000


class WarmUpConsole(BusyScreen):
    """An attached Console whose timers the test fires by hand."""

    def __init__(self) -> None:
        super().__init__()
        self.timers: list[tuple[float, object]] = []

    def set_timer(self, delay: float, callback) -> None:
        self.timers.append((delay, callback))


@pytest.mark.parametrize("console_state", ["idle", "covered", "stranded"])
def test_the_warm_ups_end_freezes_its_modules_before_the_next_send(
    monkeypatch: pytest.MonkeyPatch, console_state: str
) -> None:
    """The warm-up's completion re-freezes at once on an idle Console (TASK-33620.15.57).

    The completion only asked for idle maintenance, which runs after 2 s
    with no input, so a first send typed sooner found the warm-up's modules
    unfrozen; live on origin/dev 29592ecc9b (TASK-33620.15.51), 4 of 36 such
    requests met a due compaction, waited for 5 s of quiet and were dropped
    by the first send. The
    completion runs on the UI loop while the pass's own thread waits for it,
    so it re-freezes there and then, past the pass's own hold. An idle
    request follows only as the fallback (a covered Console: a modal or
    another screen on top) or for a compaction owed to stranded garbage: a
    second re-freeze 2 s later found almost nothing unfrozen and made the
    first send's automatic generation-2 passes come sooner.

    Negative control: a request pending from before (a paint) is satisfied
    by the re-freeze, and its timer does nothing.

    Args:
        monkeypatch: Installs a refreezer over a fake collector.
        console_state: The Console's state when the warm-up completes.
    """
    from tldw_chatbook.app import TldwCli

    ops = _Ops()
    refreezer = IdleHeapRefreezer(
        quiet_seconds=0.0,
        compaction_quiet_seconds=0.0,
        enabled=lambda: True,
        refreeze=ops.refreeze,
        compact=ops.compact,
        freeze_count=lambda: 1_000_000,
        unfrozen_count=lambda: 30_000,
        min_growth=10_000_000,
    )
    monkeypatch.setattr(ui_responsiveness, "_HEAP_REFREEZER", refreezer)
    console = WarmUpConsole()
    release = threading.Event()
    pass_thread = threading.Thread(target=release.wait, daemon=True)
    _with_preimport_passes(console.app)._screen_preimport_thread = pass_thread
    console_transcript.request_console_heap_refreeze(console, "conversation_painted")
    painted_timer = console.timers[-1][1]
    if console_state == "covered":
        console.app.screen = object()
    elif console_state == "stranded":
        refreezer.note_stranded()
    app = SimpleNamespace(
        console_runtime=SimpleNamespace(view=console), _shutting_down=False
    )
    pass_thread.start()
    try:
        assert console_transcript._console_heap_busy(console), "the pass held nothing"
        TldwCli._finish_first_send_warmup(app)
    finally:
        release.set()
        pass_thread.join(timeout=5)
    if console_state == "covered":
        assert ops.calls == [], "a covered Console was re-frozen"
        assert len(console.timers) == 2, "the fallback idle request was not made"
        return
    assert ops.calls == ["refreeze:first_send_preimport"], (
        "the warm-up's modules were left to an idle timer"
    )
    painted_timer()  # negative control: satisfied by the re-freeze
    assert ops.calls == ["refreeze:first_send_preimport"]
    if console_state == "idle":
        assert len(console.timers) == 1, "a second re-freeze was requested"
        return
    assert len(console.timers) == 2, "the owed compaction was not requested"
    console.timers[-1][1]()
    assert ops.calls[-1] == "compact:compact:first_send_preimport"


def test_busy_sampler_observes_idle_loop_turns_without_making_work(
    monkeypatch, record_property
):
    async def probe():
        loop = asyncio.get_running_loop()
        select = loop._selector.select
        blocking_waits = polls = 0

        def observe_select(timeout=None):
            nonlocal blocking_waits, polls
            polls += 1
            if timeout is None or timeout > 0:
                blocking_waits += 1
            return select(timeout)

        monkeypatch.setattr(loop._selector, "select", observe_select)
        sampler = BusySampler(BusyScreen())
        try:
            await asyncio.sleep(0.03)
        finally:
            sampler.stop()
        record_property("selector_polls", polls)
        record_property("blocking_waits", blocking_waits)
        assert sampler.samples
        assert blocking_waits, f"sampler manufactured {polls} continuously ready turns"

    # Own a real selector loop on every platform, including Windows Proactor hosts.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(probe())


async def test_busy_sampler_retains_a_real_turn_gap_and_stops_observing():
    screen = BusyScreen()
    flight = object()
    screen._console_send_flight.tasks.add(flight)
    sampler = BusySampler(screen)
    try:
        await asyncio.sleep(0)
        assert sampler.samples and all(sampler.samples)
        screen._console_send_flight.tasks.remove(flight)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert False in sampler.samples, "a real idle turn between owners was missed"
        screen._console_pending_send = object()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert sampler.samples[-1] is True
    finally:
        sampler.stop()
    stopped = len(sampler.samples)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(sampler.samples) == stopped


async def test_busy_sampler_restores_its_hook_without_clobbering_a_later_owner():
    loop = asyncio.get_running_loop()
    previous = loop.__dict__.get("_run_once", BusySampler._MISSING)
    sampler = BusySampler(BusyScreen())
    sampler.stop()
    assert loop.__dict__.get("_run_once", BusySampler._MISSING) is previous

    sampler = BusySampler(BusyScreen())
    observed = loop._run_once

    def later_owner():
        observed()

    loop._run_once = later_owner
    try:
        sampler.stop()
        assert loop._run_once is later_owner
        stopped = len(sampler.samples)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(sampler.samples) == stopped
    finally:
        if previous is BusySampler._MISSING:
            del loop._run_once
        else:
            loop._run_once = previous
