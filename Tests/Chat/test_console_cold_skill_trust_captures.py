"""Async Console actions build the cold skill trust before they capture.

TASK-47790. ``resolve_turn_configuration_snapshot`` reads the skill trust
service and refuses an empty slot with
``RecoveryRequired('console_capture_source_not_ready')``. A mounted Console
builds that service only during skill discovery. The capture is synchronous
and the build awaits an off-loop keyring read, so the capture cannot build
it itself: each async action that captures outside a send builds it first,
as a send does (TASK-41507). Before, each action below was refused on a
Console whose discovery had not finished (or had failed).

Each test records the trust slot at the moment of capture, then stops the
action there.
"""

from __future__ import annotations

import contextlib

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_close_fence_composition import rig

pytestmark = pytest.mark.asyncio


class _Local:
    def __init__(self):
        self._trust_service = None
        self._trust_service_factory = object()  # registered, not built

    @property
    def trust_service(self):
        return self._trust_service

    @trust_service.setter
    def trust_service(self, value):
        self._trust_service = value


class _ColdApp:
    def __init__(self):
        self._local_skills_service = _Local()

    async def ensure_local_skill_trust_service(self):
        return "built"


class _Captured(Exception):
    pass


def _cold(controller, monkeypatch) -> list:
    """Bind a cold app and record the trust slot each capture sees."""
    app = _ColdApp()
    bind_app(controller, app)
    seen = []

    def capture(_session_id):
        seen.append(app._local_skills_service._trust_service)
        raise _Captured

    monkeypatch.setattr(controller, "resolve_turn_configuration_snapshot", capture)
    return seen


async def test_impersonate_builds_the_skill_trust_it_captures(monkeypatch):
    _store, session, controller, _bridge = rig()
    seen = _cold(controller, monkeypatch)

    with pytest.raises(_Captured):
        await controller.impersonate_user_reply(session.id)

    assert seen == ["built"]


async def test_the_context_preview_builds_the_skill_trust_it_captures(monkeypatch):
    """The prompt mix-in preview reads ``build_context_snapshot``; unlike the
    Inspector's factory it published nothing first."""
    _store, session, controller, _bridge = rig()
    seen = _cold(controller, monkeypatch)

    with contextlib.suppress(_Captured):
        await controller.build_context_snapshot("draft", session_id=session.id)

    assert seen == ["built"]


async def test_a_speculative_voice_attempt_builds_the_skill_trust_it_captures(
    monkeypatch,
):
    store, session, controller, _bridge = rig()
    session.persisted_conversation_id = None
    assert store.active_session_id == session.id
    seen = _cold(controller, monkeypatch)

    with pytest.raises(_Captured):
        await controller.prepare_speculative_voice_attempt(
            attempt_epoch=0, transcript="hello", turn_id="turn-1"
        )

    assert seen == ["built"]


@pytest.mark.bootstrap_profile  # the hook-consent gate reads the saved config
async def test_queueing_without_a_configuration_builds_the_skill_trust_it_captures(
    monkeypatch,
):
    """The Console's queue passes a configuration it captured; a caller that
    passes none has ``queue_prompt`` capture one."""
    _store, session, controller, _bridge = rig()
    seen = _cold(controller, monkeypatch)

    with pytest.raises(_Captured):
        await controller.queue_prompt(
            session.id,
            text="queued",
            expected_revision=controller.prompt_queue_registry.snapshot(
                session.id
            ).revision,
        )

    assert seen == ["built"]


@pytest.mark.requires_cleanup
async def test_resuming_a_provider_continuation_builds_the_skill_trust_it_captures(
    monkeypatch,
):
    """A restored continuation's Resume can be the first thing pressed."""
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from Tests.Chat.test_console_provider_continuation import _store_with_checkpoint

    class Gateway:
        def expand_provider_continuation(self, _checkpoint):
            return [{"role": "assistant", "content": "restored"}]

    database, store, _session, owner = _store_with_checkpoint(content="owner")
    controller = ConsoleChatController(
        store=store, provider_gateway=Gateway(), agent_bridge=object()
    )
    seen = _cold(controller, monkeypatch)
    try:
        version = store.get_message(owner.id).provider_continuation_message_version
        assert version is not None
        with contextlib.suppress(_Captured):
            await controller.recover_provider_continuation("resume", owner.id, version)
        assert seen == ["built"]
    finally:
        database.close_connection()
