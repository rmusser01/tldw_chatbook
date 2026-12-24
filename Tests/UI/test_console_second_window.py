"""A second window on one profile stays open when Console is owned elsewhere.

TASK-48530: the refusal of the one-Console-per-profile lease (ADR-244) used to
surface inside the Console screen's refresh worker, which closed the app. The
other window is stood in for by a lease held on its own open file: ``flock``
conflicts between open files, so one process is enough.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.DB.console_execution_owner import (
    ConsoleExecutionBusy,
    ConsoleExecutionOwner,
    ConsoleExecutionUnavailable,
)

CONTEXT = {"resume_local_conversation_id": "chat-from-library"}


def _app(db_path: object) -> SimpleNamespace:
    return SimpleNamespace(
        chachanotes_db=SimpleNamespace(db_path=db_path), app_config={}
    )


@pytest.fixture
def profile(tmp_path: Path) -> Path:
    folder = tmp_path / "profile"
    folder.mkdir(mode=0o700)
    return folder


def test_claim_reports_a_console_owned_elsewhere_then_succeeds(profile: Path) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    app = _app(profile / "chat.db")
    other = ConsoleExecutionOwner.acquire(profile / "agent_runs.db")
    try:
        assert isinstance(claim_console(app), ConsoleExecutionBusy)
    finally:
        other.close()

    assert claim_console(app) is None
    try:
        with pytest.raises(ConsoleExecutionBusy):
            ConsoleExecutionOwner.acquire(profile / "agent_runs.db")
    finally:
        app.console_runtime._execution_owner.close()


def test_claim_reports_unsafe_storage(profile: Path) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    profile.chmod(0o777)
    assert isinstance(
        claim_console(_app(profile / "chat.db")), ConsoleExecutionUnavailable
    )


@pytest.mark.parametrize("db_path", [None, ":memory:"])
def test_claim_needs_no_lease_without_a_durable_profile(db_path: object) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    assert claim_console(_app(db_path)) is None


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.timeout(600)
async def test_second_window_stays_usable_and_retry_opens_the_requested_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from textual.widgets import Button

    from Tests.UI.test_original_character_teardown_lifetime import _stock_private_app
    from tldw_chatbook.Chat.console_launch_wake import _ensure_launch_runtime
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.UI.Screens.console_unavailable_screen import (
        ConsoleUnavailableScreen,
    )

    contexts: list[dict] = []
    monkeypatch.setattr(
        ChatScreen,
        "apply_navigation_context",
        lambda _self, context: contexts.append(dict(context)),
    )
    app = _stock_private_app()
    other = ConsoleExecutionOwner.acquire(
        Path(app.chachanotes_db.db_path).parent / "agent_runs.db"
    )

    async def until(predicate, what: str) -> None:
        for _ in range(2400):
            assert app._exception is None, app._exception
            if predicate():
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}; on {app.screen!r}")

    try:
        async with app.run_test(size=(200, 60)) as pilot:
            await until(
                lambda: (
                    app._initial_screen_pushed
                    and isinstance(app.screen, ConsoleUnavailableScreen)
                ),
                "the busy screen at start-up",
            )
            assert "another window" in app.screen.status_text
            # Launch wakes, Buddy and remote opens start Console with no screen.
            assert _ensure_launch_runtime(app) is None

            await app.handle_screen_navigation(NavigateToScreen("home"))
            assert app.current_tab == "home"
            await app.handle_screen_navigation(NavigateToScreen("chat", CONTEXT))
            busy = app.screen
            assert isinstance(busy, ConsoleUnavailableScreen)

            # A retry while the other window is still open says so in place.
            before = busy.status_text
            busy.query_one("#console-unavailable-retry", Button).press()
            await until(lambda: busy.status_text != before, "the retry result")
            assert app.screen is busy
            assert contexts == []

            other.close()
            busy.query_one("#console-unavailable-retry", Button).press()
            await until(
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
                "Console after the retry",
            )
            assert contexts == [CONTEXT]
            await pilot.pause(1)
            assert app._exception is None
    finally:
        other.close()
