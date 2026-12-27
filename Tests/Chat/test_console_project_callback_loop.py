"""Thread-affinity controls for the project-instruction run callbacks.

The live first-Send test exercises their connected callers; this drives the real
activation callback to cover each thread, default and error branch of its router.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual.app import App

from tldw_chatbook.Chat.console_project_dispatch import build_project_dispatch_callbacks


def _activation_callback(app):
    """Build a run's callback on the current loop; an event is a function to call."""
    controller = SimpleNamespace(
        app=app,
        _record_project_instruction_activation=lambda session_id, event: event(),
    )
    activation, _guard, _confirm = build_project_dispatch_callbacks(
        controller,
        session_id="project-callback-loop",
        registry=None,
        project_selection=None,
        state=None,
        resolution=None,
    )
    return activation


@pytest.mark.asyncio
async def test_project_callback_real_owner_loop_worker_and_exception():
    app = App()
    async with app.run_test():
        route = _activation_callback(app)
        thread_id = threading.get_ident

        assert route(thread_id) == app._thread_id
        assert await asyncio.to_thread(route, thread_id) == app._thread_id

        # A worker running its own loop is still not on the owning loop.
        async def on_another_loop():
            return route(thread_id)

        assert (
            await asyncio.to_thread(asyncio.run, on_another_loop()) == app._thread_id
        )
        error = RuntimeError("native callback exception")
        failed_on = []

        def failed():
            failed_on.append(thread_id())
            raise error

        with pytest.raises(RuntimeError) as raised:
            route(failed)
        assert raised.value is error
        # The router's own no-loop handler must not catch this and run it again.
        assert failed_on == [app._thread_id]
        with pytest.raises(RuntimeError) as raised:
            await asyncio.to_thread(route, failed)
        assert raised.value is error
        assert failed_on == [app._thread_id] * 2

        # A run owned by another thread's loop stays there while on that loop.
        async def on_worker_loop():
            worker_route = _activation_callback(app)
            return worker_route, worker_route(thread_id), threading.get_ident()

        worker_route, routed, worker = await asyncio.to_thread(
            asyncio.run, on_worker_loop()
        )
        assert routed == worker != app._thread_id
        # Off that loop it routes to the App, directly when already on its thread.
        assert await asyncio.to_thread(worker_route, thread_id) == app._thread_id
        assert worker_route(thread_id) == app._thread_id

        # A skeletal owner without an App keeps its direct fallback.
        bare_route = _activation_callback(None)
        assert await asyncio.to_thread(bare_route, thread_id) != app._thread_id
        assert bare_route(thread_id) == app._thread_id
