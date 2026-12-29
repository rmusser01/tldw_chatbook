"""A send or a rename started as another screen covers the Console still ends.

Textual hands a ``call_after_refresh`` callback to the screen on top, not to the
caller's. When that screen closes before its next idle, the callback goes with
it. A send's hand-off and a rename's wait for the conversation list were such
callbacks, and the next send or rename waits for the one before it: losing one
callback ended sending, or renaming, for as long as the Console lived.

The order is forced with a covering screen that never runs what is queued on it.
"""

from __future__ import annotations

import pytest
from textual.screen import ModalScreen, Screen

from Tests.UI.test_console_character_activation_presentation import (
    _until,
    activation_library,  # noqa: F401
)
from Tests.UI.test_console_send_acknowledgement import (
    DRAFT,
    build,
    eager_tasks,
    press,
    ready_console,
    until,
)
from Tests.UI.test_console_send_admission_off_pump import _allow_second_turns
from Tests.UI.test_console_workbench_contract import (
    ConsoleHarness,
    _configure_native_ready_console,
)
from Tests.UI.test_library_inspection_admission import library  # noqa: F401
from tldw_chatbook.UI.Console_Modules import send_acknowledgement

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _NeverIdle:
    """Cover the Console, and close before running what is queued here."""

    async def _invoke_and_clear_callbacks(self) -> None:
        """Run nothing queued here, as a screen removed at once."""

    def holds(self, name: str) -> bool:
        return any(name in repr(callback) for callback, _ in self._callbacks)


class _Settings(_NeverIdle, Screen):
    """Hides the Console, which then has nothing to draw."""


class _Dialog(_NeverIdle, ModalScreen):
    """Leaves the Console in view, so it draws before it runs its callbacks."""


covers = pytest.mark.parametrize("cover_type", [_Settings, _Dialog])


@covers
@pytest.mark.parametrize(
    ("opens_at", "waiting"),
    [("_row_anchor", "_mount_row"), ("_hand_off", "_dispatch_once_laid_out")],
)
async def test_a_send_goes_out_when_a_covering_screen_closes(
    monkeypatch, opens_at: str, waiting: str, cover_type
) -> None:
    """The message is sent once, and so is the next one."""
    host, gateway, _ = build()
    gateway.validation_release.set()
    _allow_second_turns(host)
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            console, composer = await ready_console(host, pilot, gateway)
            cover = cover_type()
            real = getattr(send_acknowledgement, opens_at)

            def covered(*args):
                if cover not in host.screen_stack and not covered.done:
                    covered.done = True
                    host.push_screen(cover)
                return real(*args)

            covered.done = False
            monkeypatch.setattr(send_acknowledgement, opens_at, covered)

            press(host, "enter", "\r")
            await until(lambda: covered.done)
            await until(lambda: cover.holds(waiting) or gateway.stream_calls)
            await host.pop_screen()
            await until(lambda: gateway.stream_calls == 1)

            store = console._console_chat_store
            await until(lambda: not console._console_send_flight.tasks)
            composer.focus()
            composer.load_draft("the next message")
            await pilot.pause()
            await until(
                lambda: console._console_chat_controller.in_flight_run_count() == 0
            )
            press(host, "enter", "\r")
            await until(lambda: gateway.stream_calls == 2)
            sent = [
                message.content
                for message in store.messages_for_session(store.active_session_id)
                if message.role.value == "user"
            ]
            assert sent == [DRAFT, "the next message"]


@covers
async def test_a_rename_ends_when_a_covering_screen_closes(
    activation_library,  # noqa: F811
    cover_type,
) -> None:
    """The rename is confirmed, and the next one is saved."""
    owner, _, db = activation_library
    _configure_native_ready_console(owner)
    host = ConsoleHarness(owner)
    async with host.run_test(size=(120, 50)) as pilot:
        chat = host.screen
        await _until(lambda: chat.query("#console-native-composer"))
        assert await chat._workspace._resume_console_workspace_conversation("exact")
        await pilot.pause()
        notes: list[str] = []
        owner.notify = lambda message, **kwargs: notes.append(str(message))

        cover = cover_type()
        await host.push_screen(cover)
        chat._workspace._rename_console_conversation("exact", "First name")
        await _until(
            lambda: cover.holds("complete_refresh") or "Renamed to First name." in notes
        )
        await host.pop_screen()
        await _until(lambda: "Renamed to First name." in notes)

        chat._workspace._rename_console_conversation("exact", "Second name")
        await _until(lambda: "Renamed to Second name." in notes)
        assert db.get_conversation_by_id("exact")["title"] == "Second name"
