"""TASK-33621.4 AC#4: start compaction from /compact and the command palette.

Before this the only way to compact was Compact now at the bottom of Chat
settings ▸ Context and memory (about 20 wheel ticks down on dev): no slash
command and no palette entry existed (live 2026-10-29: Ctrl+P "compact"
listed only unrelated fuzzy matches).
"""

from __future__ import annotations

import asyncio

from tldw_chatbook.UI.Console_Modules.command_handoff import CommandOrigin

from tldw_chatbook.Chat.console_command_grammar import (
    CONSOLE_ACTION_COMMAND_HANDLER_ID,
    CONSOLE_ACTION_COMMANDS,
    KIND_COMMAND,
    default_console_registry,
)
from tldw_chatbook.Chat.console_command_suggestions import _COMMAND_DESCRIPTIONS


def test_compact_is_a_typed_action_command_with_a_description() -> None:
    parse = default_console_registry().parse("/compact")

    assert parse.kind == KIND_COMMAND and parse.name == "compact"
    assert ("compact", "[--now]") in CONSOLE_ACTION_COMMANDS
    by_name = {c.name: c for c in default_console_registry().commands()}
    assert by_name["compact"].handler_id == CONSOLE_ACTION_COMMAND_HANDLER_ID
    description = _COMMAND_DESCRIPTIONS["compact"]
    assert "Summarize older turns" in description
    assert "model call" in description


def test_compact_dispatches_to_the_screens_compact_action() -> None:
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    method = ChatScreen._CONSOLE_ACTION_COMMAND_TARGETS["compact"]
    assert method == "action_compact_console_context"
    assert callable(getattr(ChatScreen, method))


def test_the_palette_offers_compact_now() -> None:
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

    called: list[str] = []

    class _ScreenStub:
        _message = type("_Msg", (), {"undo_last_rewind": staticmethod(lambda: None)})()

        def __getattr__(self, name):
            if name.startswith("action_"):
                return lambda *_args: called.append(name)
            raise AttributeError(name)

    commands = ConsoleCommandProvider._commands(None, _ScreenStub())
    entry = next(
        (row for row in commands if row[0] == "Console: Compact context now"), None
    )
    assert entry is not None
    entry[1]()
    assert called == ["action_compact_console_context"]
    assert "/compact" in entry[2]


class _Controller:
    def __init__(self, result: tuple[bool, str]) -> None:
        self.result = result
        self.calls: list[str] = []
        self.store = type("Store", (), {"active_session_id": "session-1"})()

    async def compact_context_now(self, session_id: str) -> tuple[bool, str]:
        self.calls.append(session_id)
        return self.result


class _Screen:
    def __init__(self, controller: _Controller) -> None:
        self.controller = controller
        self.rows: list[tuple[str, str | None]] = []
        self.toasts: list[str] = []
        self.synced = 0
        self._console_visible_draft_session_id = "session-1"

    def _ensure_console_chat_store(self):
        return self.controller.store

    def _ensure_console_chat_controller(self) -> _Controller:
        return self.controller

    async def _append_native_console_system_message(
        self, message: str, *, session_id: str | None = None
    ) -> None:
        self.rows.append((message, session_id))

    async def _sync_native_console_chat_ui(self) -> None:
        self.synced += 1

    def notify(self, message: str, **_kwargs) -> None:
        self.toasts.append(message)


def test_the_compact_command_runs_compact_now_and_reports_in_its_chat() -> None:
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    screen = _Screen(_Controller((True, "Conversation memory updated.")))
    assert (
        asyncio.run(
            run_compact_command(screen, origin=CommandOrigin(screen, "session-1"))
        )
        is True
    )

    assert screen.controller.calls == ["session-1"]
    assert screen.rows == [("Conversation memory updated.", "session-1")]
    assert screen.toasts and "one model call" in screen.toasts[0]
    assert screen.synced == 1


def test_a_refused_compaction_says_why_in_its_chat() -> None:
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    refusal = "There are not enough older complete turns to compact yet."
    screen = _Screen(_Controller((False, refusal)))
    assert (
        asyncio.run(
            run_compact_command(screen, origin=CommandOrigin(screen, "session-1"))
        )
        is False
    )

    assert screen.rows == [(refusal, "session-1")]


def test_a_compaction_that_raises_is_logged_by_type_and_reported() -> None:
    """The failure is reported in its chat and logged (type only, no text)."""
    from loguru import logger

    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    class _Raising(_Controller):
        async def compact_context_now(self, session_id: str) -> tuple[bool, str]:
            self.calls.append(session_id)
            raise RuntimeError("provider said sk-secret-detail")

    screen = _Screen(_Raising((False, "")))
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(str(message)), level="WARNING")
    try:
        assert (
            asyncio.run(
                run_compact_command(screen, origin=CommandOrigin(screen, "session-1"))
            )
            is False
        )
    finally:
        logger.remove(sink)

    assert screen.rows == [
        ("Conversation compaction failed.", "session-1")
    ]
    (line,) = [text for text in logged if "/compact failed" in text]
    assert "exception_type=RuntimeError" in line
    assert "sk-secret-detail" not in line


def test_interactive_compact_opens_preview_modal_and_cancel_skips_model_call() -> None:
    from tldw_chatbook.Chat.console_context_compaction import ManualSummaryPreview
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command
    from tldw_chatbook.Widgets.Console.console_summarize_preview_modal import (
        ConsoleSummarizePreviewModal,
    )

    preview = ManualSummaryPreview(
        from_here=False,
        turns_summarized=4,
        turns_retained=2,
        before_tokens=8_000,
        after_tokens=1_500,
        output_cap=1_000,
    )
    pushed: list[object] = []

    class _InteractiveScreen(_Screen):
        def __init__(self, controller: _Controller) -> None:
            super().__init__(controller)

            async def _push_wait(modal):
                pushed.append(modal)
                return None

            self.app_instance = type("App", (), {"push_screen_wait": staticmethod(_push_wait)})()

    screen = _InteractiveScreen(_Controller((True, "Conversation memory updated.")))

    async def _preview(_session_id: str) -> ManualSummaryPreview:
        return preview

    result = asyncio.run(
        run_compact_command(
            screen,
            origin=CommandOrigin(screen, "session-1"),
            preview_compact=_preview,
        )
    )

    assert result is False
    assert len(pushed) == 1
    assert isinstance(pushed[0], ConsoleSummarizePreviewModal)
    assert screen.controller.calls == []
    assert screen.rows == []


def test_interactive_compact_confirm_forwards_focus_and_immediate_bypasses_modal() -> None:
    from tldw_chatbook.Chat.console_context_compaction import ManualSummaryPreview
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    preview = ManualSummaryPreview(
        from_here=False,
        turns_summarized=3,
        turns_retained=1,
        before_tokens=5_000,
        after_tokens=1_200,
        output_cap=800,
    )
    pushed: list[object] = []

    class _FocusController(_Controller):
        def __init__(self) -> None:
            super().__init__((True, "Conversation memory updated."))
            self.focus_calls: list[tuple[str, str]] = []
            self.store = type(
                "Store",
                (),
                {
                    "active_session_id": "session-1",
                    "active_path_message_ids": staticmethod(lambda _sid: ["m1", "m2"]),
                    "get_message": staticmethod(
                        lambda mid: type(
                            "Msg",
                            (),
                            {
                                "id": mid,
                                "role": "user",
                                "persisted_message_id": f"db-{mid}",
                            },
                        )()
                    ),
                },
            )()

        async def preview_summarize(self, message_id: str, *, from_here: bool):
            assert message_id == "m2"
            assert from_here is False
            return preview

        async def summarize_up_to(self, message_id: str, *, focus: str = ""):
            self.focus_calls.append((message_id, focus))
            return type("Submit", (), {"accepted": True, "visible_copy": ""})()

    class _InteractiveScreen(_Screen):
        def __init__(self, controller: _FocusController, modal_reply: str | None) -> None:
            super().__init__(controller)

            async def _push_wait(modal):
                pushed.append(modal)
                return modal_reply

            self.app_instance = type("App", (), {"push_screen_wait": staticmethod(_push_wait)})()

    controller = _FocusController()
    screen = _InteractiveScreen(controller, "API contracts")
    assert (
        asyncio.run(
            run_compact_command(screen, origin=CommandOrigin(screen, "session-1"))
        )
        is True
    )
    assert len(pushed) == 1
    assert controller.focus_calls == [("m2", "API contracts")]
    assert controller.calls == []
    assert screen.rows == [("Conversation memory updated.", "session-1")]

    # --now bypasses the preview modal and runs compact_context_now directly.
    pushed.clear()
    assert (
        asyncio.run(
            run_compact_command(
                screen,
                origin=CommandOrigin(screen, "session-1"),
                args="--now",
            )
        )
        is True
    )
    assert pushed == []
    assert controller.calls == ["session-1"]


def test_interactive_compact_empty_focus_uses_summarize_up_to_and_releases_pause() -> None:
    """Confirming preview with empty focus executes the previewed summarize_up_to."""
    from tldw_chatbook.Chat.console_context_compaction import ManualSummaryPreview
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    preview = ManualSummaryPreview(
        from_here=False,
        turns_summarized=3,
        turns_retained=1,
        before_tokens=5_000,
        after_tokens=1_200,
        output_cap=800,
    )
    released: list[str] = []

    class _PreviewController(_Controller):
        def __init__(self) -> None:
            super().__init__((True, "Conversation memory updated."))
            self.summarize_calls: list[tuple[str, str]] = []
            self._fleet_wake = type(
                "_Wake", (), {"release_compaction_pause": staticmethod(released.append)}
            )()
            self.store = type(
                "Store",
                (),
                {
                    "active_session_id": "session-1",
                    "active_path_message_ids": staticmethod(lambda _sid: ["m1", "m2"]),
                    "get_message": staticmethod(
                        lambda mid: type(
                            "Msg",
                            (),
                            {"id": mid, "role": "user", "persisted_message_id": f"db-{mid}"},
                        )()
                    ),
                },
            )()

        async def preview_summarize(self, message_id: str, *, from_here: bool):
            return preview

        async def summarize_up_to(self, message_id: str, *, focus: str = ""):
            self.summarize_calls.append((message_id, focus))
            return type("Submit", (), {"accepted": True, "visible_copy": ""})()

    class _ConfirmEmptyScreen(_Screen):
        def __init__(self, controller: _PreviewController) -> None:
            super().__init__(controller)

            async def _push_wait(_modal):
                return ""

            self.app_instance = type("App", (), {"push_screen_wait": staticmethod(_push_wait)})()

    controller = _PreviewController()
    screen = _ConfirmEmptyScreen(controller)
    assert (
        asyncio.run(run_compact_command(screen, origin=CommandOrigin(screen, "session-1")))
        is True
    )
    assert controller.summarize_calls == [("m2", "")]
    assert controller.calls == []
    assert released == ["session-1"]
    assert screen.rows == [("Conversation memory updated.", "session-1")]


def test_blocked_preview_summarize_surfaces_copy_without_compacting() -> None:
    """Blocked preview_summarize returns visible_copy and skips compact_context_now."""
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    pushed: list[object] = []

    class _BlockedController(_Controller):
        def __init__(self) -> None:
            super().__init__((True, "should not run"))
            self.store = type(
                "Store",
                (),
                {
                    "active_session_id": "session-1",
                    "active_path_message_ids": staticmethod(lambda _sid: ["m1"]),
                    "get_message": staticmethod(
                        lambda mid: type(
                            "Msg",
                            (),
                            {"id": mid, "role": "user", "persisted_message_id": f"db-{mid}"},
                        )()
                    ),
                },
            )()

        async def preview_summarize(self, message_id: str, *, from_here: bool):
            return type(
                "Blocked",
                (),
                {"accepted": False, "visible_copy": "Need at least two turns to compact."},
            )()

    class _InteractiveScreen(_Screen):
        def __init__(self, controller: _BlockedController) -> None:
            super().__init__(controller)

            async def _push_wait(modal):
                pushed.append(modal)
                return ""

            self.app_instance = type("App", (), {"push_screen_wait": staticmethod(_push_wait)})()

    controller = _BlockedController()
    screen = _InteractiveScreen(controller)
    assert (
        asyncio.run(run_compact_command(screen, origin=CommandOrigin(screen, "session-1")))
        is False
    )
    assert pushed == []
    assert controller.calls == []
    assert screen.rows == [("Need at least two turns to compact.", "session-1")]


def test_slash_compact_now_forwards_args_through_action_dispatcher() -> None:
    """`/compact --now` forwards `--now` from the slash dispatcher into the action."""
    from typing import ClassVar
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    received: list[str] = []

    class _DispatchScreen:
        _CONSOLE_ACTION_COMMAND_TARGETS: ClassVar[dict[str, str]] = {
            "compact": "action_compact_console_context",
        }

        def action_compact_console_context(self, args: str = "") -> None:
            received.append(args)

        def _clear_console_composer_draft(self) -> None:
            pass

        async def _append_native_console_system_message(self, _text: str) -> None:
            pass

    parse = default_console_registry().parse("/compact --now")
    assert (parse.kind, parse.name, parse.args) == (KIND_COMMAND, "compact", "--now")
    asyncio.run(ChatScreen._console_command_run_action(_DispatchScreen(), parse))
    assert received == ["--now"]


def test_compact_refuses_when_chat_switches_during_preview_load() -> None:
    """Switching chats mid-_load_compact_preview posts no stale blocked copy and skips compacting."""
    from tldw_chatbook.UI.Console_Modules.compact_command import run_compact_command

    pushed: list[object] = []
    warnings: list[str] = []

    class _SwitchingController(_Controller):
        def __init__(self) -> None:
            super().__init__((True, "should not run"))
            self.store = type(
                "Store",
                (),
                {
                    "active_session_id": "session-1",
                    "active_path_message_ids": staticmethod(lambda _sid: ["m1"]),
                    "get_message": staticmethod(
                        lambda mid: type(
                            "Msg",
                            (),
                            {"id": mid, "role": "user", "persisted_message_id": f"db-{mid}"},
                        )()
                    ),
                },
            )()

        async def preview_summarize(self, message_id: str, *, from_here: bool):
            # Simulate user switching to another chat while preview is loading.
            self.store.active_session_id = "session-2"
            return type(
                "Blocked",
                (),
                {"accepted": False, "visible_copy": "Stale blocked copy."},
            )()

    class _InteractiveScreen(_Screen):
        def __init__(self, controller: _SwitchingController) -> None:
            super().__init__(controller)

            async def _push_wait(modal):
                pushed.append(modal)
                return ""

            self.app_instance = type(
                "App",
                (),
                {
                    "push_screen_wait": staticmethod(_push_wait),
                    "notify": staticmethod(lambda msg, **_kw: warnings.append(msg)),
                },
            )()

    controller = _SwitchingController()
    screen = _InteractiveScreen(controller)
    assert (
        asyncio.run(run_compact_command(screen, origin=CommandOrigin(screen, "session-1")))
        is False
    )
    assert pushed == []
    assert controller.calls == []
    assert screen.rows == []
    assert warnings and "switched Console chats" in warnings[0]
