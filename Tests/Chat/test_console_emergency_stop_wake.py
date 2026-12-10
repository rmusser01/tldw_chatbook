"""TASK-33620.1.1: during an emergency stop a wake turn waits; Clear delivers it.

Owner ruling, 2026-11-25: "wake turns wait". A wake due while the stop holds
reaches no model, keeps its pending work and its durable ledger untouched,
and is delivered once the stop is cleared (if it is still due). The second
case lands the stop after the wake's own priority check (inside the
provider's readiness probe), where only the controller's check before the
wake's durable acceptance is left to hold it.

The stop is the per-test file from Tests/conftest.py's redirect.
"""

from __future__ import annotations

import pytest

from Tests.Chat.test_console_fleet_wake import (
    _close_controller_rig,
    _controller_rig,
    _drain,
    _quiet,
    _settle,
    _survivor,
    _terminal_subagent_run,
)
from Tests.private_profile import private_profile_test
from tldw_chatbook import emergency_stop
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime


def _set_stop(reason: str) -> None:
    emergency_stop.set_emergency_stop(
        emergency_stop.default_emergency_stop_path(), reason=reason
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before_the_wake", "after_its_own_check"])
@private_profile_test
async def test_a_wake_due_during_a_stop_waits_then_is_delivered_after_clear(
    tmp_path, request, when
):
    chacha, app, runs_db, store, session, gateway, _bridge, controller = (
        _controller_rig(tmp_path)
    )
    try:
        runtime = ConsoleRuntime(app)
        runtime.set_chat_store(store)
        runtime.set_chat_controller(controller)
        _parent, run_id = _terminal_subagent_run(runs_db, session.id)
        if when == "before_the_wake":
            _set_stop("wake held")
        else:
            resolve = gateway.resolve_for_send

            async def stop_while_validating(selection):
                _set_stop("landed after the wake's check")
                gateway.resolve_for_send = resolve
                return await resolve(selection)

            gateway.resolve_for_send = stop_while_validating
        wake = controller.fleet_wake

        wake.on_fleet_drained(
            _drain(session.id, _survivor(run_id, session_id=session.id))
        )

        assert await _quiet(lambda: gateway.payloads, 1.5), (
            "a wake reached the provider during the stop"
        )
        assert wake.has_pending(session.id), "the held wake lost its pending work"
        assert not runs_db.get_run(run_id).get("wake_delivered_at"), (
            "a held wake was recorded as delivered"
        )

        from tldw_chatbook.Chat.console_automatic_submission import (
            resume_after_emergency_stop,
        )

        emergency_stop.clear_emergency_stop(
            emergency_stop.default_emergency_stop_path()
        )
        await resume_after_emergency_stop(controller)

        assert await _settle(lambda: gateway.payloads), "Clear never delivered it"
        assert await _settle(lambda: not wake.has_pending(session.id))
        assert runs_db.get_run(run_id).get("wake_delivered_at")
        assert await _settle(lambda: not runtime._turn_custody)
    finally:
        await _close_controller_rig(chacha, runs_db, controller)
