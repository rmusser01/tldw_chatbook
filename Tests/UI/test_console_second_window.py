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
from loguru import logger

from tldw_chatbook.DB.console_execution_owner import (
    ConsoleExecutionBusy,
    ConsoleExecutionOwner,
    ConsoleExecutionUnavailable,
)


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


@pytest.mark.parametrize("busy", [True, False])
def test_chat_store_leaves_calls_of_another_window_alone(
    profile: Path, monkeypatch, busy: bool
) -> None:
    """Research builds Console's chat store without opening Console."""
    from tldw_chatbook.Chat import console_runtime
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    kept_up: list[str] = []
    monkeypatch.setattr(
        console_runtime,
        "recover_console_trace_calls",
        lambda _db: kept_up.append("recovery"),
    )
    monkeypatch.setattr(
        console_runtime.ConsoleRuntime,
        "_schedule_legacy_trace_maintenance",
        lambda *_args: kept_up.append("maintenance"),
    )
    app = _app(profile / "chat.db")
    app.chachanotes_db = CharactersRAGDB(profile / "chat.db", "second-window")
    app.persona_buddy_controller = None
    other = ConsoleExecutionOwner.acquire(profile / "agent_runs.db") if busy else None
    runtime = console_runtime.ConsoleRuntime(app)
    try:
        assert runtime.ensure_chat_store() is not None
        assert kept_up == ([] if busy else ["recovery", "maintenance"])
        if other is not None:
            other.close()
        # The other window closed: a Retry claims Console, and the upkeep runs once.
        assert runtime.claim_execution() is None
        assert runtime.claim_execution() is None
        assert kept_up == ["recovery", "maintenance"]
    finally:
        for owner in (other, runtime._execution_owner):
            if owner is not None:
                owner.close()
        app.chachanotes_db.close_connection()


def test_claim_reports_unsafe_storage(profile: Path) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        profile.chmod(0o777)
        refusal = claim_console(_app(profile / "chat.db"))
    finally:
        logger.remove(sink)
    assert isinstance(refusal, ConsoleExecutionUnavailable)
    # The screen sends the user here, so the line names the rule, not the path.
    assert any("shared_writable_parent" in line for line in logged), logged
    assert not any(str(profile) in line for line in logged)


def test_claim_logs_the_code_of_a_storage_pause(profile: Path, monkeypatch) -> None:
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    def paused(_run_store):
        raise ConsoleExecutionUnavailable("unavailable") from RecoveryRequired(
            "storage_locally_paused"
        )

    monkeypatch.setattr(ConsoleExecutionOwner, "acquire", paused)
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        claim_console(_app(profile / "chat.db"))
    finally:
        logger.remove(sink)
    assert any("storage_locally_paused" in line for line in logged), logged


@pytest.mark.parametrize("refused", [True, False])
def test_new_chat_drops_the_kept_chat_and_reports_only_an_open_console(
    refused: bool,
) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import (
        open_console_for_new_chat,
    )

    asked: list[dict] = []
    posted: list = []
    notices: list[str] = []
    app = SimpleNamespace(
        post_message=posted.append,
        notify=lambda message, **_kwargs: notices.append(message),
        screen=SimpleNamespace(
            console_unavailable=True, apply_navigation_context=asked.append
        ),
    )
    open_console_for_new_chat(app)
    assert asked == [{}]
    assert posted[0].screen_context == {}
    if not refused:
        app.screen = SimpleNamespace()
    posted[0].report_completion(True)
    assert len(notices) == (0 if refused else 1)


def test_a_second_queued_retry_press_does_nothing() -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import (
        ConsoleUnavailableScreen,
    )

    event = SimpleNamespace(stop=lambda: None, button=SimpleNamespace(disabled=True))
    # The stub has neither an app nor post_message: going further would raise.
    ConsoleUnavailableScreen._retry(SimpleNamespace(), event)


def test_a_navigation_dropped_while_paused_reports_it() -> None:
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    results: list[bool] = []
    TldwCli._dispatch_screen_navigation(
        SimpleNamespace(_screen_navigation_paused=True),
        NavigateToScreen("chat", on_completion=results.append),
    )
    assert results == [False]


@pytest.mark.parametrize("db_path", [None, ":memory:"])
def test_claim_needs_no_lease_without_a_durable_profile(db_path: object) -> None:
    from tldw_chatbook.UI.Screens.console_unavailable_screen import claim_console

    assert claim_console(_app(db_path)) is None


def test_agent_settings_say_another_window_has_console(profile: Path) -> None:
    from tldw_chatbook.Widgets.settings_agents_panel import AgentsSettingsPanel

    other = ConsoleExecutionOwner.acquire(profile / "agent_runs.db")
    try:
        panel = AgentsSettingsPanel(_app(profile / "chat.db"))
    finally:
        other.close()
    assert panel._runs_db is None
    assert "Console can't" in panel._no_db_notice


@pytest.mark.asyncio
async def test_buddy_replaces_the_chat_kept_for_the_retry(monkeypatch) -> None:
    from tldw_chatbook.Persona_Buddy.interaction import BuddyBinding
    from tldw_chatbook.UI.Navigation.buddy_conversation import (
        BuddyConversationCoordinator,
    )

    asked: list[dict] = []
    posted: list = []
    app = SimpleNamespace(
        # The kept chat must be gone before the navigation could carry it on.
        post_message=lambda message: posted.append((message, list(asked))),
        screen=SimpleNamespace(
            console_unavailable=True, apply_navigation_context=asked.append
        ),
    )
    coordinator = BuddyConversationCoordinator(app)

    async def target(_binding):
        return "saved-chat"

    monkeypatch.setattr(coordinator, "_console_target", target)
    await coordinator._open_bound(
        BuddyBinding("conversation", "native", conversation_id="saved-chat")
    )
    message, asked_before_navigating = posted[0]
    assert asked_before_navigating == [{}]
    message.report_completion(True)
    assert asked == [{}, {"resume_local_conversation_id": "saved-chat"}]


@pytest.mark.asyncio
async def test_roleplay_shows_one_notice_when_console_cannot_open() -> None:
    from textual.css.query import QueryError

    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationResultKind,
        ConsoleConversationActivationResult,
    )
    from tldw_chatbook.UI.Persona_Modules.personas_conversations_controller import (
        PersonasConversationsController,
    )

    class App:
        async def activate_character_conversation_from_roleplay(self, request, *_args):
            return ConsoleConversationActivationResult(
                ConsoleActivationResultKind.CONSOLE_UNAVAILABLE, request, False
            )

    notices: list[str] = []

    async def confirm() -> bool:
        return True

    def not_mounted(*_args):
        raise QueryError("not mounted")

    controller = PersonasConversationsController(
        SimpleNamespace(
            app_instance=App(),
            confirm_navigation=confirm,
            query_one=not_mounted,
            _notify=lambda message, _severity: notices.append(message),
        )
    )
    # A listed character is what makes a plain failure reload the results.
    controller._list_character_id = "1"
    controller._conversation_rows = {"chat": "Chat"}
    controller._conversation_activation_requests = {"chat": object()}
    controller._open_conversation_id = "chat"
    await controller._resume_in_console()
    assert len(notices) == 1 and "Console tab" in notices[0]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.timeout(600)
async def test_second_window_stays_usable_and_retry_opens_the_requested_chat() -> None:
    from textual.widgets import Button

    from Tests.UI.test_original_character_teardown_lifetime import _stock_private_app
    from tldw_chatbook.Chat.console_conversation_activation import (
        CharacterConversationActivationRequest,
        ConsoleActivationResultKind,
    )
    from tldw_chatbook.Chat.console_launch_wake import _ensure_launch_runtime
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.UI.Screens.console_unavailable_screen import (
        ConsoleUnavailableScreen,
    )

    app = _stock_private_app()
    db = app.chachanotes_db
    chat = db.add_conversation({"title": "From the Library", "character_id": 1})
    context = {"resume_local_conversation_id": chat}
    run_store = Path(db.db_path).parent / "agent_runs.db"
    other = ConsoleExecutionOwner.acquire(run_store)

    async def until(predicate, what: str) -> None:
        for _ in range(2400):
            assert app._exception is None, app._exception
            if predicate():
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}; on {app.screen!r}")

    def active_chat() -> str | None:
        store = app.screen._console_chat_store
        if store is None:
            return None
        return next(
            (
                session.persisted_conversation_id
                for session in store.sessions()
                if session.id == store.active_session_id
            ),
            None,
        )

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
            # So does the retention pass, which needs an existing store. Leave the
            # file: an earlier test may have a real one open there.
            run_store.touch(mode=0o600)
            logged: list[str] = []
            sink = logger.add(logged.append, level="WARNING", format="{message}")
            await app._perform_change_review_retention()
            logger.remove(sink)
            assert not any("retention" in line for line in logged), logged
            # Roleplay refuses with its own result, not as stale search results.
            request = object.__new__(CharacterConversationActivationRequest)
            object.__setattr__(request, "target", SimpleNamespace())
            shown = len(app._notifications)
            result = await app.activate_character_conversation_from_roleplay(
                request, asyncio.Event(), lambda _phase: None
            )
            assert len(app._notifications) == shown  # Roleplay itself says why.
            assert result.kind is ConsoleActivationResultKind.CONSOLE_UNAVAILABLE

            await app.handle_screen_navigation(NavigateToScreen("home"))
            assert app.current_tab == "home"
            await app.handle_screen_navigation(NavigateToScreen("chat", context))
            assert isinstance(app.screen, ConsoleUnavailableScreen)
            # The Console tab and focus mode navigate here again with no context.
            await app.handle_screen_navigation(NavigateToScreen("chat"))
            busy = app.screen
            assert isinstance(busy, ConsoleUnavailableScreen)
            assert busy.requested_context == context

            # A retry while the other window is still open says so in place.
            before = busy.status_text
            retry = busy.query_one("#console-unavailable-retry", Button)
            retry.press()
            await until(lambda: busy.status_text != before, "the retry result")
            assert app.screen is busy
            assert not retry.disabled

            other.close()
            retry.press()
            await until(
                lambda: isinstance(app.screen, ChatScreen) and app.screen.is_mounted,
                "Console after the retry",
            )
            await until(lambda: active_chat() == chat, "the requested chat")
            await pilot.pause(1)
            assert app._exception is None
    finally:
        other.close()


def test_change_retention_ignores_unavailable_execution_owner(tmp_path, monkeypatch):
    """An unavailable Console owner skips retention quietly without logging a warning."""
    from loguru import logger

    from tldw_chatbook.Chat import console_runtime as runtime_module
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionUnavailable
    from tldw_chatbook.Workspaces import change_retention

    db_path = tmp_path / "chachanotes.db"
    runs_path = tmp_path / "agent_runs.db"
    runs_path.write_bytes(b"")

    def unavailable(_path):
        raise ConsoleExecutionUnavailable("profile directory permissions too open")

    monkeypatch.setattr(
        runtime_module,
        "ensure_console_runtime",
        lambda _app: SimpleNamespace(ensure_execution_owner=unavailable),
    )
    ran: list[object] = []
    monkeypatch.setattr(
        change_retention,
        "run_retention_for_app",
        lambda *args, **kwargs: ran.append((args, kwargs)),
    )
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        change_retention.run_retention_with_app_owner(SimpleNamespace(), db_path)
    finally:
        logger.remove(sink)
    assert ran == []
    assert logged == []
