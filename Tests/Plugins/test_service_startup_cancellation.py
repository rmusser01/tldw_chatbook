"""A cancelled caller must not break the plugin worker's shared start (TASK-45977)."""

import asyncio
import contextlib
import gc
import sqlite3
import threading

import pytest

from Tests.Plugins.platform_support import managed_runtime


def _service(tmp_path):
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    return PluginService(
        tmp_path / "profile",
        workspace_lookup=lambda _: None,
        marker_store_factory=lambda _: FilePluginMarkerStore(tmp_path / "marker"),
        accept_reduced_protection=True,
    )


def _held_service(tmp_path, monkeypatch, entered, release):
    """A service whose worker start waits at the runtime-owner acquisition."""
    from tldw_chatbook.Plugins import runtime_owner

    original = runtime_owner.PluginRuntimeOwner.try_acquire

    def held(self):
        entered.set()
        assert release.wait(5)
        return original(self)

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", held)
    return _service(tmp_path)


def _busy_service(tmp_path, monkeypatch, entered, release):
    """A service whose worker start waits, then fails with plugin_owner_busy."""
    from tldw_chatbook.Plugins import runtime_owner

    def busy(self):
        entered.set()
        assert release.wait(5)
        return False

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", busy)
    return _service(tmp_path)


def _watch_usage_shutdown(monkeypatch, entered=None, release=None):
    """Record each ``RootUsage.shutdown`` (finalize's last step), optionally held."""
    from tldw_chatbook.Plugins import data_cleanup

    original, calls = data_cleanup.RootUsage.shutdown, []

    def shutdown(self):
        calls.append(self)
        if entered is not None:
            entered.set()
            assert release.wait(5)
        return original(self)

    monkeypatch.setattr(data_cleanup.RootUsage, "shutdown", shutdown)
    return calls


async def _end_worker(service, thread):
    """Join the worker; stop a stranded one so a regression fails, not hangs."""
    await asyncio.to_thread(thread.join, 10)
    stranded = thread.is_alive()
    if stranded:
        service._loop.call_soon_threadsafe(service._loop.stop)
        await asyncio.to_thread(thread.join, 10)
    return stranded


def _unretrieved(seen):
    return [c for c in seen if "never retrieved" in str(c.get("message", ""))]


async def _wait_closed(service):
    for _ in range(500):  # set just before close waits for the start
        if service._closed:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("close never reached its wait for the start")


async def _cancel_a_startup_waiter(service, entered):
    waiter = asyncio.create_task(service._call(lambda: None))
    assert await asyncio.to_thread(entered.wait, 5), "the worker never started"
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter


@pytest.mark.asyncio
async def test_a_cancelled_startup_waiter_leaves_readiness_and_close_intact(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        # One caller's cancellation must not reach the future every caller shares.
        assert not service._ready.cancelled()
    finally:
        release.set()
    # The start settles on its own (it is refused off qualified platforms).
    await asyncio.to_thread(service._ready.exception, 5)
    await asyncio.wait_for(service.aclose(), 10)


@managed_runtime
@pytest.mark.asyncio
async def test_after_a_cancelled_startup_waiter_the_next_call_runs(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
    finally:
        release.set()
    assert await asyncio.wait_for(service._call(lambda: "ready"), 10) == "ready"
    await asyncio.wait_for(service.aclose(), 10)


@pytest.mark.asyncio
async def test_a_failed_start_after_a_cancelled_waiter_still_closes(
    tmp_path, monkeypatch
):
    """Close settles a failed start without raising or leaving its failure unretrieved."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
        finally:
            release.set()
        # No local keeps the failure: its traceback holds the worker frame, the
        # readiness future and the cancelled waiter's wrapper alive.
        assert (
            str(await asyncio.to_thread(service._ready.exception, 5))
            == "plugin_owner_busy"
        )
        await asyncio.wait_for(service.aclose(), 10)
        # The cancelled waiter's wrapper is only collectable once the service
        # (whose readiness future holds it) is gone; only then could an
        # unretrieved failure be reported.
        del service
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_cancelled_close_leaves_the_start_alone_and_its_worker_ends(
    tmp_path, monkeypatch
):
    """A close cancelled during the start neither cancels it nor strands its worker."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        thread = service._thread
        closing = asyncio.create_task(service.aclose())
        await _wait_closed(service)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
        assert not service._ready.cancelled()
    finally:
        release.set()
    # The start is refused when it lands (TASK-46512), or fails off qualified
    # platforms; either way the worker thread ends, never runs on behind close.
    await asyncio.to_thread(thread.join, 10)
    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_a_cancelled_close_leaves_no_failed_start_unretrieved(
    tmp_path, monkeypatch
):
    """A start that fails after its close was cancelled is still read (review M2)."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
            closing = asyncio.create_task(service.aclose())
            await _wait_closed(service)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 10)
        finally:
            release.set()
        thread = service._thread
        await asyncio.to_thread(thread.join, 10)
        del service, closing
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not thread.is_alive()
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_close_whose_coroutine_is_closed_still_ends_a_late_start(
    tmp_path, monkeypatch
):
    """GeneratorExit is not swallowed, and a start that lands later ends (review M1)."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        closing = service.aclose()
        closing.send(None)  # runs to its wait for the start
        assert service._closed
        closing.close()  # raised "coroutine ignored GeneratorExit" before
    finally:
        release.set()
        stranded = await _end_worker(service, service._thread)
    assert not stranded


@pytest.mark.asyncio
async def test_a_closed_close_leaves_no_failed_start_unretrieved(tmp_path, monkeypatch):
    """A start that fails after its close coroutine was closed is still read."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
            closing = service.aclose()
            closing.send(None)
            closing.close()
        finally:
            release.set()
        await asyncio.to_thread(service._thread.join, 10)
        del service, closing
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_cancelled_start_is_joined_not_raised_by_close(tmp_path, monkeypatch):
    """Close joins a start whose readiness was cancelled; only its own cancel re-raises."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        service._ready.cancel()
    finally:
        release.set()
    await asyncio.wait_for(service.aclose(), 10)
    assert not service._thread.is_alive()


async def _settle_close(closing, cancelled):
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
    else:
        await asyncio.wait_for(closing, 10)


@managed_runtime
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_close", [False, True], ids=["close", "cancelled-close"]
)
async def test_a_live_startup_waiter_never_hangs_when_close_begins(
    tmp_path, monkeypatch, cancel_close
):
    """TASK-46512 #1: a call waiting on the start when close begins runs or is refused."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    waiter = asyncio.create_task(service._call(lambda: "ran"))
    try:
        assert await asyncio.to_thread(entered.wait, 5), "the worker never started"
        thread = service._thread
        closing = asyncio.create_task(service.aclose())
        await _wait_closed(service)
        if cancel_close:
            closing.cancel()
    finally:
        release.set()
    try:
        outcome = await asyncio.wait_for(waiter, 10)  # hung for good before
    except PluginUnavailable as error:
        outcome = error
    finally:
        try:
            await _settle_close(closing, cancel_close)
        finally:
            stranded = await _end_worker(service, thread)
    assert isinstance(outcome, PluginUnavailable), outcome
    assert str(outcome) == "plugin_service_closed"
    assert not stranded


@managed_runtime
@pytest.mark.asyncio
async def test_a_close_cancelled_during_finalize_still_ends_the_worker(
    tmp_path, monkeypatch
):
    """TASK-46512 #2: no running worker is left behind a closing service."""
    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    _watch_usage_shutdown(monkeypatch, entered, release)
    try:
        closing = asyncio.create_task(service.aclose())
        assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
    finally:
        release.set()
        stranded = await _end_worker(service, thread)
    assert not stranded
    assert service._closed


@managed_runtime
@pytest.mark.asyncio
async def test_a_retried_close_during_a_cancelled_finalize_completes(
    tmp_path, monkeypatch
):
    """A retry joins the pending finalize rather than queueing behind its stop."""
    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    _watch_usage_shutdown(monkeypatch, entered, release)
    try:
        closing = asyncio.create_task(service.aclose())
        assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 10)
        retry = asyncio.create_task(service.aclose())
        for _ in range(5):  # the retry reaches its wait before finalize ends
            await asyncio.sleep(0)
    finally:
        release.set()
    try:
        await asyncio.wait_for(retry, 10)
    finally:
        stranded = await _end_worker(service, thread)
    assert not stranded
    assert service._closed


@managed_runtime
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_close", [False, True], ids=["close", "cancelled-close"]
)
async def test_a_start_that_lands_after_close_began_never_runs_unfinalized(
    tmp_path, monkeypatch, cancel_close
):
    """TASK-46512 #3: such a start is finalized or refused."""
    shutdowns = _watch_usage_shutdown(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        thread = service._thread
        closing = asyncio.create_task(service.aclose())
        await _wait_closed(service)
        if cancel_close:
            closing.cancel()
    finally:
        release.set()
    try:
        await _settle_close(closing, cancel_close)
    finally:
        stranded = await _end_worker(service, thread)
    started = service._ready.exception() is None
    assert not stranded
    assert shutdowns or not started, "the start ran without its usage shutdown"


def _signal_queued(monkeypatch, service):
    """Set an event when the next call is queued on the worker."""
    queued, original = threading.Event(), service._invoke

    def invoke(callback, *, terminal=False):
        queued.set()
        return original(callback, terminal=terminal)

    monkeypatch.setattr(service, "_invoke", invoke)
    return queued


def _in_agent_thread(call):
    """Run ``call`` on a daemon thread, so a hung call cannot hold the run."""
    outcome = []

    def run():
        try:
            outcome.append(call())
        except BaseException as error:  # noqa: BLE001
            outcome.append(error)

    thread = threading.Thread(target=run, name="agent", daemon=True)
    thread.start()
    return thread, outcome


@managed_runtime
@pytest.mark.asyncio
@pytest.mark.parametrize("via", ["event-loop", "agent-thread"])
async def test_a_terminal_call_queued_during_finalize_still_resolves(
    tmp_path, monkeypatch, via
):
    """A call queued before the worker's stop is settled, not cut off with it."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    _watch_usage_shutdown(monkeypatch, entered, release)
    try:
        closing = asyncio.create_task(service.aclose())
        assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
        queued = _signal_queued(monkeypatch, service)
        # Terminal evidence is still admitted while the service is closing.
        if via == "event-loop":
            call = asyncio.create_task(service._call(lambda: "ran", terminal=True))
        else:
            agent, outcome = _in_agent_thread(
                lambda: service._call_from_agent(lambda: "ran", terminal=True)
            )
        assert await asyncio.to_thread(queued.wait, 5), "the call was never queued"
    finally:
        release.set()
    try:
        if via == "event-loop":
            try:
                result = await asyncio.wait_for(call, 10)  # hung for good before
            except PluginUnavailable as error:
                result = error
        else:
            await asyncio.to_thread(agent.join, 10)
            assert outcome, "the agent thread's call never returned"
            result = outcome[0]
        await asyncio.wait_for(closing, 10)
    finally:
        stranded = await _end_worker(service, thread)
    # Nothing runs after the final clean checkpoint; the call is refused.
    assert isinstance(result, PluginUnavailable), result
    assert not stranded


@managed_runtime
@pytest.mark.asyncio
async def test_a_waiter_whose_start_landed_before_close_is_refused(tmp_path):
    """A waiter that resumes only after finalize closed the loop gets a typed refusal."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    waiter = asyncio.create_task(service._call(lambda: "ran"))
    await asyncio.sleep(0)  # the waiter now waits on the shared start
    service._ready.result(10)  # the start lands while this loop is busy
    closing = asyncio.create_task(service.aclose())

    def finalize_and_end_the_worker_first():
        service._finalizing.future.result(10)
        service._thread.join(10)

    asyncio.get_running_loop().call_soon(finalize_and_end_the_worker_first)
    try:
        try:
            outcome = await asyncio.wait_for(waiter, 10)
        except PluginUnavailable as error:
            outcome = error
        await asyncio.wait_for(closing, 10)
    finally:
        stranded = await _end_worker(service, service._thread)
    assert isinstance(outcome, PluginUnavailable), outcome  # RuntimeError before
    assert not stranded


def _refuse_finalize(monkeypatch, entered, release, error):
    """Hold ``RootUsage.shutdown`` (finalize's last step), then refuse with ``error``."""
    from tldw_chatbook.Plugins import data_cleanup

    original = data_cleanup.RootUsage.shutdown

    def refused(self):
        entered.set()
        assert release.wait(5)
        raise error

    monkeypatch.setattr(data_cleanup.RootUsage, "shutdown", refused)
    return lambda: monkeypatch.setattr(data_cleanup.RootUsage, "shutdown", original)


@contextlib.contextmanager
def _warnings():
    from loguru import logger

    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        yield messages
    finally:
        logger.remove(sink)


def _gave_up(messages):
    return [str(m).strip() for m in messages if "after its caller gave up" in str(m)]


async def _wait_logged(messages):
    for _ in range(500):
        if _gave_up(messages):
            await asyncio.sleep(0.1)  # a second report would land by now
            return _gave_up(messages)
        await asyncio.sleep(0.01)
    raise AssertionError(f"the refusal was never logged: {messages}")


@managed_runtime
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "logged"),
    [
        ("typed", "plugin_data_cleanup_not_drained"),
        ("root-usage", "root_users_not_drained"),
        ("os-error", "PermissionError"),
    ],
)
async def test_a_refused_finalize_after_a_cancelled_close_is_logged_and_retryable(
    tmp_path, monkeypatch, refusal, logged
):
    """Nobody awaits that refusal, so it is logged, by code only; close can be retried."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    error = {
        "typed": PluginUnavailable("plugin_data_cleanup_not_drained"),
        "root-usage": PermissionError("root_users_not_drained"),
        "os-error": PermissionError(13, "Permission denied", str(tmp_path / "private")),
    }[refusal]
    restore = _refuse_finalize(monkeypatch, entered, release, error)
    try:
        with _warnings() as messages:
            closing = asyncio.create_task(service.aclose())
            assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 10)
            release.set()
            reports = await _wait_logged(messages)
        assert reports == [
            f"Plugin service close refused after its caller gave up: {logged}"
        ]
        # Left as an uncancelled refused close leaves it: closing, retryable.
        assert service._closing and not service._closed and thread.is_alive()
        restore()
        await asyncio.wait_for(service.aclose(), 10)
        assert service._closed
    finally:
        release.set()
        stranded = await _end_worker(service, thread)
    assert not stranded


@managed_runtime
@pytest.mark.asyncio
@pytest.mark.parametrize("retry", ["waits", "gives-up"])
async def test_a_refusal_is_logged_once_and_only_if_no_close_raises_it(
    tmp_path, monkeypatch, retry
):
    """A retry that joins the refused finalize raises it; two that give up log once."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    code = "plugin_data_cleanup_not_drained"
    restore = _refuse_finalize(monkeypatch, entered, release, PluginUnavailable(code))
    try:
        with _warnings() as messages:
            first = asyncio.create_task(service.aclose())
            assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 10)
            second = asyncio.create_task(service.aclose())
            for _ in range(5):  # the retry joins the pending finalize
                await asyncio.sleep(0)
            if retry == "gives-up":
                second.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(second, 10)
            release.set()
            if retry == "waits":
                with pytest.raises(PluginUnavailable, match=code):
                    await asyncio.wait_for(second, 10)
                await asyncio.sleep(0.1)  # a wrong report would land by now
                assert not _gave_up(messages), messages
            else:
                assert len(await _wait_logged(messages)) == 1
        restore()
        await asyncio.wait_for(service.aclose(), 10)
        assert service._closed
    finally:
        release.set()
        stranded = await _end_worker(service, thread)
    assert not stranded


@managed_runtime
@pytest.mark.asyncio
async def test_a_close_that_gives_up_after_the_refusal_landed_logs_it(
    tmp_path, monkeypatch
):
    """The refusal lands while the close still waits, then that close is cancelled."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await asyncio.wait_for(service._call(lambda: None), 10)
    thread = service._thread
    entered, release = threading.Event(), threading.Event()
    code = "plugin_data_cleanup_not_drained"
    restore = _refuse_finalize(monkeypatch, entered, release, PluginUnavailable(code))
    try:
        with _warnings() as messages:
            closing = asyncio.create_task(service.aclose())
            assert await asyncio.to_thread(entered.wait, 5), "close never finalized"
            release.set()
            # Block this loop so the close cannot wake: the refusal lands and its
            # done callbacks run with the close still counted as waiting.
            service._finalizing.future.exception(5)
            # Queued now, this no-op runs after finalize's done callbacks.
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), service._loop).result(5)
            assert not _gave_up(messages)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(closing, 10)
            assert len(await _wait_logged(messages)) == 1
        restore()
        await asyncio.wait_for(service.aclose(), 10)
    finally:
        release.set()
        stranded = await _end_worker(service, thread)
    assert not stranded


_PASSPHRASE = "test passphrase"


async def _published_run(service):
    """A live, published, rootless run, the kind ``complete_run`` settles."""
    await asyncio.wait_for(service.bootstrap(_PASSPHRASE), 30)

    def owner():
        return service._coordinator.owner

    token = await service._call(
        lambda: owner().reserve_launch(
            "op-1", "inst-1", None, "rev-1", root_coverage="qualified_none"
        )
    )
    await service._call(lambda: owner().publish_process(token, {"runtime": "console"}))
    with service._lock:
        service._live_runs[("inst-1", "run-1")] = _run_record(token)


def _run_record(token):
    from tldw_chatbook.Plugins.service import PluginRunOwnership

    return PluginRunOwnership(
        installation_id="inst-1",
        workspace_id=None,
        revision_digest="rev-1",
        pending_id="pending-1",
        run_id="run-1",
        handle_id=None,
        lease_token=token,
        cancel=lambda: None,
        completed=threading.Event(),
    )


def _process_states(tmp_path):
    path = tmp_path / "profile" / "plugins" / "registry.sqlite3"
    with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        return [state for (state,) in db.execute("SELECT state FROM processes")]


@managed_runtime
@pytest.mark.asyncio
async def test_a_close_during_a_runs_settle_waits_for_the_settle_to_be_recorded(
    tmp_path, monkeypatch
):
    """complete_run keeps its run live until the settle lands; close refuses till then."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await _published_run(service)
    thread = service._thread
    paused, go = threading.Event(), threading.Event()
    original = service._call_from_agent

    def paused_settle(*args, **kwargs):
        paused.set()
        assert go.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_call_from_agent", paused_settle)
    agent, outcome = _in_agent_thread(lambda: service.complete_run("run-1"))
    refused = None
    try:
        assert await asyncio.to_thread(paused.wait, 5), "the run's settle never began"
        try:
            await asyncio.wait_for(service.aclose(), 10)
        except PluginUnavailable as error:
            refused = error
    finally:
        go.set()
    try:
        await asyncio.to_thread(agent.join, 10)
        if refused is not None:  # retried once the settle has landed
            await asyncio.wait_for(service.aclose(), 10)
    finally:
        stranded = await _end_worker(service, thread)
    # The row stayed "published" before: the settle was refused behind close.
    assert _process_states(tmp_path) == ["settled"], outcome
    assert outcome == [None]
    assert str(refused) == "plugin_owned_work_not_drained"
    assert service._closed
    assert not stranded


@managed_runtime
@pytest.mark.asyncio
async def test_a_close_during_a_runs_binding_refuses_until_its_settle_lands(tmp_path):
    """A run recorded by a worker step that close's check raced still blocks close."""
    from tldw_chatbook.Plugins.admission import PluginUnavailable

    service = _service(tmp_path)
    await asyncio.wait_for(service.bootstrap(_PASSPHRASE), 30)
    thread = service._thread
    # Hook and MCP reservations record their runs in this same dict.
    assert service._live_runs is service.fences.runs
    checked, go = threading.Event(), threading.Event()

    def bind():  # bind_run's shape: check closing, reserve and publish, record
        with service._lock:
            if service._closing:
                raise PluginUnavailable("plugin_service_closing")
        owner = service._coordinator.owner
        token = owner.reserve_launch(
            "op-1", "inst-1", None, "rev-1", root_coverage="qualified_none"
        )
        owner.publish_process(token, {"runtime": "console"})
        checked.set()
        assert go.wait(5)  # close runs its locked checks now, before the record
        with service._lock:
            service._live_runs[("inst-1", "run-1")] = _run_record(token)

    binding = asyncio.create_task(service._call(bind))
    try:
        assert await asyncio.to_thread(checked.wait, 5), "the binding never ran"
        closing = asyncio.create_task(service.aclose())
        for _ in range(5):  # close passes its checks and queues finalize
            await asyncio.sleep(0)
    finally:
        go.set()
    refused = None
    try:
        await asyncio.wait_for(binding, 10)
        try:
            await asyncio.wait_for(closing, 10)
        except PluginUnavailable as error:
            refused = error
        agent, outcome = _in_agent_thread(lambda: service.complete_run("run-1"))
        await asyncio.to_thread(agent.join, 10)
        if refused is not None:  # retried once the settle has landed
            await asyncio.wait_for(service.aclose(), 10)
    finally:
        stranded = await _end_worker(service, thread)
    # The row stayed "published" before: close finished and refused the settle.
    assert _process_states(tmp_path) == ["settled"], outcome
    assert str(refused) == "plugin_owned_work_not_drained"
    assert service._closed
    assert not stranded
