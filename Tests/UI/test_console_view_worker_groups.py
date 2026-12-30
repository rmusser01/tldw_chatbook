"""Host shutdown must retain each finite presentation worker group."""

import asyncio
import threading

import pytest
from textual.app import App

from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read
from tldw_chatbook.UI.Console_Modules.view_workers import (
    capture_console_view_workers,
    drain_console_view_workers,
)

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "group",
    [
        "console-attach-reconciliation",
        "console-delete-recovery",
        "console-readiness-config",
        "console-flat-conversation-search",
        "console-agent-history",
        "console-subagent-counts",
        "console-subagent-count-publication",
        "console-citation-counts",
        "console-library-activity",
        "console-library-outcome",  # TASK-33621.51
        "console-workspace-display-reads",
        "console-context-publication",
        "console-hook-refresh",
        "console-manual-unread-load",
        "console-readiness-publication",
        "console-fleet-seed",  # TASK-44744
        "console-outputs",  # TASK-38935
        "run-log-page",  # TASK-49264: the log viewer's own worker
    ],
)
async def test_host_drain_retains_finite_presentation_worker(group):
    host = App()
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    reads = set()

    def callback():
        entered.set()
        try:
            assert release.wait(5)
        finally:
            returned.set()

    async def work():
        await run_preparation_read(
            callback,
            creator=host,
            session_id=None,
            reads=reads,
            require_current=lambda: None,
        )

    with host._context():
        worker = host.run_worker(work(), group=group, exit_on_error=False)
        drain = None
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert len(reads) == 1
            read = next(iter(reads))
            assert not read._producer.done()
            captured = capture_console_view_workers(host)
            selected = any(row[0] is worker for row in captured[-1])
            drain = asyncio.create_task(drain_console_view_workers(captured))
            await asyncio.wait({drain}, timeout=0.05)
            returned_early = drain.done()
            assert not returned.is_set() and not read._producer.done()
        finally:
            release.set()
            if drain is not None:
                await drain
            await asyncio.gather(worker._task, return_exceptions=True)
        assert returned.is_set() and read._producer.done() and not reads
        assert selected, f"Host shutdown omitted {group}"
        assert not returned_early, "Host drain returned with the physical callback live"


@pytest.mark.asyncio
@pytest.mark.parametrize("host_kind", ["app", "console-harness"])
@pytest.mark.parametrize(
    "group",
    [
        "console-agent-history",
        "console-subagent-counts",
        "console-hook-refresh",
        "console-attach-reconciliation",
        "console-fleet-seed",  # TASK-44744: quit joins the mount seed
        "console-outputs",  # TASK-38935: quit joins the Outputs reads
    ],
)
async def test_original_app_runtime_shutdown_waits_for_selected_native_callback(
    group, host_kind
):
    from tldw_chatbook.app_lifecycle import LifecycleMixin

    if host_kind == "console-harness":
        from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
            ConsoleHarness,
        )

        host = ConsoleHarness(None)
    else:
        host = App()
    host._console_runtime_shutdown_task = None
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    reads = set()

    def callback():
        entered.set()
        try:
            assert release.wait(5)
        finally:
            returned.set()

    with host._context():
        worker = host.run_worker(
            run_preparation_read(
                callback,
                creator=host,
                session_id=None,
                reads=reads,
                require_current=lambda: None,
            ),
            group=group,
            exit_on_error=False,
        )
        shutdown = None
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            (read,) = reads
            operation = (
                host._shutdown()
                if host_kind == "console-harness"
                else LifecycleMixin._shutdown_console_runtime(host)
            )
            shutdown = asyncio.create_task(operation)
            await asyncio.wait({shutdown}, timeout=0.05)
            returned_early = shutdown.done()
            assert not read._producer.done() and not returned.is_set()
        finally:
            release.set()
            if shutdown is not None:
                await shutdown
            await asyncio.gather(worker._task, return_exceptions=True)
        assert returned.is_set() and read._producer.done() and not reads
        assert not returned_early, "App disposal returned while its callback was live"


@pytest.mark.asyncio
async def test_console_harness_fences_sync_retry_before_native_worker_retirement(
    monkeypatch,
):
    from Tests.UI.test_console_native_chat_flow import _build_console_send_test_app
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )
    from tldw_chatbook.UI.Console_Modules import view_workers
    from tldw_chatbook.UI.Screens.chat_screen import _console_screen_is_torn_down

    observed = []
    original = view_workers.drain_console_view_workers

    async def drain(captured):
        observed.append(_console_screen_is_torn_down(console))
        await original(captured)

    monkeypatch.setattr(view_workers, "drain_console_view_workers", drain)
    host = ConsoleHarness(_build_console_send_test_app())
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await pilot.pause()
        console._console_sync_requested = True

    assert observed and all(observed), "A sync retry could re-arm behind the drain"


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["probe", "viewer"])
async def test_quit_waits_for_a_running_run_log_read_and_starts_no_other(read):
    """A run-log read holds an AgentRuns handle on a thread (TASK-49264).

    Quit retires that database next, so the drain may not return while the
    thread still reads, and no later tick may start another read.
    """
    from Tests.UI.test_console_agent_rail import _RailBridge, _select_test_log_run
    from Tests.UI.test_console_run_log_paging import settled
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
        _build_test_app,
    )

    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    reads = []

    class Bridge(_RailBridge):
        def _read(self, run_id):
            reads.append(run_id)
            entered.set()
            try:
                assert release.wait(20)
            finally:
                returned.set()

        def run_log_available(self, run_id, *, cancelled=None):
            self._read(run_id)
            return False

        def load_run_log_page(self, run_id, *, cursor=None):
            self._read(run_id)

    host = ConsoleHarness(_build_test_app())
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-rail-section-header-agent")
        controller = console._agent
        controller._console_agent_bridge = Bridge()
        _select_test_log_run(controller, lambda: "A")
        start = {
            "probe": controller._console_agent_full_log_available,
            "viewer": controller._open_console_agent_run_log_viewer,
        }[read]
        drain = None
        try:
            start()
            await settled(pilot, entered.is_set)
            # The order quit uses: close the view, then drain its workers.
            console._console_chat_tearing_down = True
            drain = asyncio.create_task(
                drain_console_view_workers(capture_console_view_workers(host))
            )
            await asyncio.wait({drain}, timeout=0.3)
            returned_early = drain.done()
            assert not returned.is_set()
        finally:
            release.set()
            if drain is not None:
                await drain
        assert not returned_early, "Quit's drain returned with the read still running"
        assert returned.is_set()

        started = len(reads)
        controller._console_agent_full_log_retry_at = 0.0
        controller._console_agent_full_log_available()
        controller._open_console_agent_run_log_viewer()
        await pilot.pause(0.2)
        assert len(reads) == started, "A closing Console started a run-log read"

        # Quit approval marks the runtime disposed before the view closes.
        console._console_chat_tearing_down = False
        runtime = console._console_runtime_ref
        assert controller._attached_run_log_bridge() is runtime.agent_bridge
        runtime._disposed = True
        try:
            assert controller._attached_run_log_bridge() is None
        finally:
            runtime._disposed = False


def test_a_run_log_read_cancelled_while_queued_reads_nothing(monkeypatch):
    """Quit joins these reads, so one it cancelled in the queue must not run."""
    from types import SimpleNamespace

    from tldw_chatbook.UI.Console_Modules import agent
    from tldw_chatbook.Widgets.Console import console_run_log_modal

    cancelled = SimpleNamespace(is_cancelled=True)
    for module in (agent, console_run_log_modal):
        monkeypatch.setattr(module, "get_current_worker", lambda: cancelled)
    reads, published = [], []
    bridge = SimpleNamespace(resolve_run_log_target=lambda *args: reads.append(args))
    controller = SimpleNamespace(
        _screen=SimpleNamespace(
            app=SimpleNamespace(call_from_thread=lambda *args: published.append(args))
        ),
        _publish_console_agent_log_availability=None,
    )
    selection = ("chat", None, (None, None))
    agent.ConsoleAgentController._load_console_agent_run_log(
        controller, bridge, selection
    )
    console_run_log_modal.ConsoleRunLogModal._load_page(
        SimpleNamespace(_page_loader=reads.append), None, "next", 1
    )
    assert not reads and not published

    # The availability check still reports back, which clears its pending mark.
    agent.ConsoleAgentController._probe_console_agent_run_log(
        controller, bridge, selection, 7
    )
    assert not reads
    assert [args[-2:] for args in published] == [(7, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["open", "rebuild", "retry"])
async def test_quit_waits_for_a_running_trace_read_then_closes_agent_runs(
    read, monkeypatch, tmp_path, wait_for_condition
):
    """A trace read holds an AgentRuns handle on a thread (TASK-49265).

    Quit joins the read, closes that database, and shows or starts no trace
    after it. The trace screen's own workers are in the same drain.
    """
    from Tests.UI.test_console_agent_rail import _RailBridge
    from Tests.UI.test_destination_shells import _wait_for_selector
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
        _build_test_app,
    )
    from tldw_chatbook import app_lifecycle
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.UI.Screens.trajectory_screen import TrajectoryScreen

    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    holding = threading.Event()
    reads, read_ended_before_disposal = [], []
    dispose = app_lifecycle.dispose_console_runtime

    async def recording_dispose(owner):
        read_ended_before_disposal.append(returned.is_set())
        await dispose(owner)

    monkeypatch.setattr(app_lifecycle, "dispose_console_runtime", recording_dispose)
    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-rail-section-header-agent")
        controller = console._review_selection
        store = console._ensure_console_chat_store()
        store.ensure_session().persisted_conversation_id = "conv-1"
        runtime = app.console_runtime
        path = tmp_path / "agent_runs.db"
        database = AgentRunsDB(
            path, execution_owner=runtime.ensure_execution_owner(path)
        )
        bridge = _RailBridge()
        bridge.runs_db = database
        runtime._agent_runs_db, runtime._agent_bridge = database, bridge
        list_runs = database.list_runs

        def held_list_runs(conversation_id, **kwargs):
            reads.append(conversation_id)
            if holding.is_set():
                with database.connection():
                    entered.set()
                    try:
                        assert release.wait(60)
                    finally:
                        returned.set()
            return list_runs(conversation_id, **kwargs)

        monkeypatch.setattr(database, "list_runs", held_list_runs)
        if read != "open":
            controller.open_trajectory_view()
            await wait_for_condition(
                lambda: isinstance(host.screen, TrajectoryScreen)
                and host.screen.is_mounted,
                timeout=20,
            )
        depth = len(host.screen_stack)
        trace = host.screen
        holding.set()
        if read == "open":
            controller.open_trajectory_view()
        elif read == "rebuild":
            trace._last_revision = -1
            trace._poll_revision()
        else:
            trace._set_failure("Live refresh unavailable.", "live")
            trace.action_retry()
        quit_task = None
        try:
            await wait_for_condition(entered.is_set, timeout=20)
            host.console_runtime = runtime
            host._console_runtime_shutdown_task = None
            quit_task = asyncio.create_task(
                app_lifecycle.LifecycleMixin._shutdown_console_runtime(host)
            )
            # Loop turns, not a clock: a drain that skips the read needs only a few.
            for _ in range(50):
                if read_ended_before_disposal:
                    break
                await asyncio.sleep(0.01)
            assert not returned.is_set()
        finally:
            release.set()
            if quit_task is not None:
                await quit_task
        assert read_ended_before_disposal == [True], "Quit went on during the read"
        # Raises `sqlite_retirement_incomplete:AgentRuns` if it was not closed.
        host._console_runtime_shutdown_task.result()

        started = len(reads)
        await pilot.pause(0.2)
        assert len(host.screen_stack) == depth, "A closing Console opened a trace"
        controller.open_trajectory_view()
        if read != "open":
            trace._last_revision = -1
            trace._poll_revision()
            trace._retry_in_flight = False
            trace._set_failure("Live refresh unavailable.", "live")
            trace.action_retry()
        await pilot.pause(0.3)
        assert len(reads) == started, "A closing Console started a trace read"


@pytest.mark.parametrize("cancelled_when", ["queued", "reading", "presenting"])
def test_a_cancelled_trace_read_shows_nothing_and_reads_nothing_if_still_queued(
    monkeypatch, cancelled_when
):
    """Quit joins these reads: one still queued must not run, none may present."""
    from types import SimpleNamespace

    from Tests.UI.test_console_review_selection_controller import _controller
    from tldw_chatbook.Chat.trajectory import TrajectorySnapshot
    from tldw_chatbook.UI.Console_Modules import review_selection, view_workers
    from tldw_chatbook.UI.Screens import trajectory_screen

    worker = SimpleNamespace(is_cancelled=cancelled_when == "queued")
    for module in (view_workers, trajectory_screen):
        monkeypatch.setattr(module, "get_current_worker", lambda: worker)
    reads, shown, jobs = [], [], []

    def read(*_args, **_kwargs):
        reads.append(1)
        worker.is_cancelled = cancelled_when == "reading"
        return TrajectorySnapshot(())

    monkeypatch.setattr(review_selection, "_build_trajectory_snapshot", read)
    session = SimpleNamespace(id="s", title="", persisted_conversation_id="conv")
    controller = _controller(
        store_accessor=lambda: SimpleNamespace(
            _sessions={"s": session}, active_session_id="s"
        ),
        run_worker=lambda work, **_options: jobs.append(work),
    )

    def marshal(callback, *args):
        worker.is_cancelled = True  # At the latest, on the way to the UI thread.
        callback(*args)

    controller._marshal_to_ui = marshal
    controller._present_trajectory = shown.append
    controller.open_trajectory_view()
    (job,) = jobs
    job.args[0]()
    assert not shown
    assert len(reads) == (cancelled_when != "queued")

    if cancelled_when == "presenting":
        return  # An open trace drops a late rebuild by its revision instead.
    reads.clear()
    worker.is_cancelled = cancelled_when == "queued"
    trajectory_screen.TrajectoryScreen._live_rebuild_worker(
        SimpleNamespace(
            _snapshot_builder=read,
            app=SimpleNamespace(call_from_thread=lambda *args: shown.append(args)),
        ),
        1,
    )
    assert not shown
    assert len(reads) == (cancelled_when == "reading")
