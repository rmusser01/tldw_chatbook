"""TASK-72960: a refused branch change warns and leaves the chat as it was.

The database refuses to move a chat's cursor while a saved turn's reply is
owned by a dispatch checkpoint. ``ConsoleChatStore.set_active_leaf`` raises for
it, and ``<`` / ``>``, ``/rewind`` and "Undo last rewind" had no catch.

The real screen, controller, store and SQLite file run here. The reply is held
at its provider call, in this window or in a second store on the same file.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.Chat.test_console_pending_reply_checkpoint import (
    HangingGateway,
    finish,
    relaunch,
    start_hanging,
)
from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_console_native_chat_flow import (
    _build_console_send_test_app,
    _configure_native_ready_console,
    _ReadyResolutionGateway,
    _select_llamacpp_console,
    _select_when_ingested,
    _wait_for_selector,
    _wait_until,
)
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Widgets.Console import ConsoleComposerBar, ConsoleTranscript
from tldw_chatbook.Widgets.Console.console_rewind_modal import ConsoleRewindChoice

# The ConsoleHarness tests build the full app, whose config participants refuse
# a per-test profile sandbox, as in the native chat flow suite.
pytestmark = pytest.mark.bootstrap_profile

RUNNING = (
    "This chat is still working, here or in another window. "
    "Stop it or wait for it before changing branch."
)


class _Gateway(_ReadyResolutionGateway, HangingGateway):
    """Resolves ready for the mounted screen; hangs when a test asks it to."""


@asynccontextmanager
async def _console(tmp_path):
    """A mounted Console on a chat file: one question, two answers, then a turn."""
    app = _build_console_send_test_app()
    db = attach_chachanotes_db(app, db_path=tmp_path / "chat.sqlite")
    _configure_native_ready_console(app)
    gateway = _Gateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        await _select_llamacpp_console(screen)
        store = screen._ensure_console_chat_store()
        controller = screen._ensure_console_chat_controller()
        for send in (
            lambda: controller.submit_draft("first question"),
            lambda: controller.regenerate_message(_ids(store)[1]),
            lambda: controller.submit_draft("second question"),
        ):
            result = await send()
            assert result.accepted, result.visible_copy
        notices: list[tuple[str, str]] = []
        app.notify = lambda text, **kwargs: notices.append(
            (str(text), kwargs.get("severity", "information"))
        )
        yield SimpleNamespace(
            host=host,
            pilot=pilot,
            screen=screen,
            db=db,
            store=store,
            controller=controller,
            gateway=gateway,
            session_id=store.active_session_id,
            notices=notices,
            composer=screen.query_one("#console-native-composer", ConsoleComposerBar),
        )


def _ids(store) -> list[str]:
    return store.active_path_message_ids(store.active_session_id)


@asynccontextmanager
async def _reply_held(console, where: str):
    """Hold a new reply at its provider call, here or in a second window."""
    if where == "this window":
        writer, other_db = console, None

        def reply(window):
            return window.controller.submit_draft("third question")
    else:

        def reply(window):
            return window.controller.regenerate_message(_ids(window.store)[-1])

        other_db = CharactersRAGDB(console.db.db_path, client_id="window-b")
        session = console.store._sessions[console.session_id]
        writer = await relaunch(other_db, session.persisted_conversation_id)
    try:
        task, _reply = await start_hanging(writer, lambda: reply(writer))
        try:
            yield
        finally:
            assert (await finish(writer, task)).accepted
    finally:
        if other_db is not None:
            other_db.close()


async def _wait_for_card(console) -> None:
    await _wait_for_selector(
        console.screen, console.pilot, "#console-dispatch-recovery-discard"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("where", "warning"),
    [
        ("this window", RUNNING),
        ("another window", CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY),
    ],
)
async def test_a_refused_swipe_warns_and_keeps_the_branch(
    tmp_path, where, warning
) -> None:
    """Pressing the real ``<`` button on an older, finished answer."""
    async with _console(tmp_path) as console:
        answer = _ids(console.store)[1]
        transcript = console.screen.query_one(
            "#console-native-transcript", ConsoleTranscript
        )
        await console.screen._sync_native_console_chat_ui()
        await _select_when_ingested(console.pilot, transcript, answer)
        await console.screen._sync_native_console_chat_ui()
        async with _reply_held(console, where):
            path = _ids(console.store)
            shown_before = console.store.dispatch_recovery_for_presentation(
                console.session_id
            )
            rule_resets: list[tuple[str, str]] = []
            console.store.subscribe_response_rule_invalidation(
                lambda *reset: rule_resets.append(reset)
            )
            button = f"#console-message-action-variant-previous-{answer}"
            await _wait_for_selector(console.screen, console.pilot, button)
            console.screen.query_one(button, Button).press()
            await _wait_until(
                console.pilot,
                lambda: console.notices or console.host._exception,
                lambda: "the press had no visible result",
            )
            assert console.host._exception is None, console.host._exception
            assert console.notices == [(warning, "warning")]
            assert rule_resets == []
            assert _ids(console.store) == path
            assert transcript.selected_message_id == answer
            card = console.store.dispatch_recovery_for_presentation(console.session_id)
            if where == "this window":
                # A live reply is not a pending one: no recovery card for it.
                assert shown_before is None and card is None
            else:
                assert card is not None and card.held_elsewhere
                await _wait_for_card(console)
        if where == "this window":
            console.notices.clear()
            console.screen._select_console_message_variant(
                answer, direction="variant-previous"
            )
            assert console.notices == []
            assert _ids(console.store) != path


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [0, 2], ids=["first prompt", "second prompt"])
async def test_a_refused_rewind_keeps_the_branch_and_the_draft(
    tmp_path, prompt
) -> None:
    """The other window's reply started after this one opened: no gate sees it."""
    async with _console(tmp_path) as console:
        console.composer.load_draft("unsent work")
        console.screen._message._last_rewind_undo_state = earlier = object()
        path = _ids(console.store)
        async with _reply_held(console, "another window"):
            await console.screen._apply_console_rewind_choice(
                console.session_id,
                ConsoleRewindChoice(
                    kind="restore", message_id=path[prompt], prompt_text="a question"
                ),
            )
            await console.pilot.pause()
            assert console.notices == [
                (CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY, "warning")
            ]
            assert _ids(console.store) == path
            assert console.composer.draft_text() == "unsent work"
            assert console.screen._message._last_rewind_undo_state is earlier
            await _wait_for_card(console)


@pytest.mark.asyncio
async def test_a_refused_undo_of_a_rewind_can_be_tried_again(tmp_path) -> None:
    async with _console(tmp_path) as console:
        console.composer.load_draft("unsent work")
        path = _ids(console.store)
        await console.screen._apply_console_rewind_choice(
            console.session_id,
            ConsoleRewindChoice(
                kind="restore", message_id=path[2], prompt_text="second question"
            ),
        )
        await console.pilot.pause()
        assert _ids(console.store) == path[:2]
        console.notices.clear()
        async with _reply_held(console, "another window"):
            assert console.screen._message.undo_last_rewind() is False
            assert console.notices == [
                (CONSOLE_DISPATCH_HELD_ELSEWHERE_COPY, "warning")
            ]
            assert _ids(console.store) == path[:2]
            assert console.composer.draft_text() == "second question"
            await _wait_for_card(console)
        await asyncio.sleep(0)
        console.store.refresh_dispatch_recovery_liveness(console.session_id)
        assert console.screen._message.undo_last_rewind() is True
        assert _ids(console.store) == path
        assert console.composer.draft_text() == "unsent work"
