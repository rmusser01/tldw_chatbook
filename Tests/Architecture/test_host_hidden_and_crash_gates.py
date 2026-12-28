"""Contract tests for ADR-385 Rule 2 (crash exit/no-locals traceback) & Rule 3 (hidden host state)."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.notifications import Notification
from textual.widgets import Static

from tldw_chatbook import app_entry
from tldw_chatbook.app_lifecycle import (
    _MAX_HIDDEN_NOTICES,
    LifecycleMixin,
)
from tldw_chatbook.app_services import read_presentation_hidden
from tldw_chatbook.Backup_Recovery import launcher as recovery_launcher
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_interrupt_rounds import (
    CONSOLE_PENDING_APPROVAL_KIND,
    _DecisionClock,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.UI.Console_Modules.session import (
    ConsoleManualReadVisit,
    ConsoleSessionController,
)
from tldw_chatbook.UI.Console_Modules.wiring import _console_screen_is_displayed
from tldw_chatbook.Widgets.Console.console_background_effect import (
    acknowledge_console_transcript,
)


class _DummyBaseApp:
    """Minimal stand-in for textual.app.App beneath LifecycleMixin."""

    def __init__(self) -> None:
        self.delivered_notices: list[dict[str, object]] = []
        self.fatal_errors: list[Exception] = []
        self.is_headless = True
        self.return_code: int | None = None
        self.console_runtime: object | None = None
        self._notifications: list[Notification] = []
        self.cleared_live_notifications = 0

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: str = "information",
        timeout: float | None = None,
        markup: bool = True,
    ) -> None:
        self.delivered_notices.append(
            {
                "message": message,
                "title": title,
                "severity": severity,
                "timeout": timeout,
                "markup": markup,
            }
        )

    def clear_notifications(self) -> None:
        self.cleared_live_notifications += 1
        self._notifications.clear()

    def _handle_exception(self, error: Exception) -> None:
        self.fatal_errors.append(error)
        self.return_code = 1


class _HostApp(LifecycleMixin, _DummyBaseApp):
    pass


# ---------------------------------------------------------------------------
# ADR-385 Rule 2: UI crash exit code + plain traceback (no frame locals)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_app_exit_code_covers_clean_crash_and_textual_return_code() -> None:
    clean = SimpleNamespace(return_code=None, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(clean, crashed=False) == 0

    clean_zero = SimpleNamespace(return_code=0, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(clean_zero, crashed=False) == 0

    textual_crash = SimpleNamespace(return_code=1, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(textual_crash, crashed=False) == 1

    textual_custom = SimpleNamespace(return_code=42, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(textual_custom, crashed=False) == 42

    # Multiples of 256 must not wrap to 0 in POSIX exit status.
    wrapped = SimpleNamespace(return_code=256, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(wrapped, crashed=False) == 1
    large = SimpleNamespace(return_code=258, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(large, crashed=False) == 2

    fatal_flag = SimpleNamespace(return_code=None, fatal_ui_crash=True)
    assert app_entry._resolve_app_exit_code(fatal_flag, crashed=False) == 1

    # Even if return_code was reset to 0 after a fatal UI crash, fatal_ui_crash keeps exit non-zero.
    reset_after_fatal = SimpleNamespace(return_code=0, fatal_ui_crash=True)
    assert app_entry._resolve_app_exit_code(reset_after_fatal, crashed=False) == 1

    escaped = SimpleNamespace(return_code=None, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(escaped, crashed=True) == 1

    # Booleans and MagicMock truthiness do not count as integer exit codes or fatal flags.
    bool_code = SimpleNamespace(return_code=True, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(bool_code, crashed=False) == 0

    mock_app = MagicMock()
    mock_app.return_code = 0
    assert app_entry._resolve_app_exit_code(mock_app, crashed=False) == 0


@pytest.mark.unit
def test_plain_crash_traceback_omits_frame_local_variables_and_preserves_chains() -> None:
    secret_canary = "SUPER_SECRET_API_KEY_CANARY_98765"
    cause_canary = "CAUSE_SECRET_CANARY_11111"
    sub_canary = "SUB_SECRET_CANARY_22222"

    def _root_cause() -> None:
        inner_secret = cause_canary  # noqa: F841
        raise KeyError(f"missing {cause_canary}")

    def _boom() -> None:
        local_key = secret_canary  # noqa: F841 -- intentionally present in frame locals
        try:
            _root_cause()
        except KeyError as cause:
            raise RuntimeError(f"user prompt {secret_canary}") from cause

    try:
        _boom()
    except RuntimeError as exc:
        formatted = app_entry.format_plain_traceback_without_locals(exc)

    assert "Traceback (most recent call last):" in formatted
    assert "_root_cause" in formatted
    assert "KeyError" in formatted
    assert "direct cause" in formatted
    assert "_boom" in formatted
    assert "RuntimeError" in formatted
    assert secret_canary not in formatted
    assert cause_canary not in formatted

    # ExceptionGroup sub-exceptions are also preserved without leaking locals/messages.
    def _group_boom() -> None:
        sub_local = sub_canary  # noqa: F841
        raise ExceptionGroup(
            f"group {sub_canary}",
            [ValueError(f"val {sub_canary}"), TypeError("bad type")],
        )

    try:
        _group_boom()
    except ExceptionGroup as exc_group:
        group_formatted = app_entry.format_plain_traceback_without_locals(exc_group)

    assert "_group_boom" in group_formatted
    assert "ExceptionGroup" in group_formatted
    assert "ValueError" in group_formatted
    assert "TypeError" in group_formatted
    assert sub_canary not in group_formatted


@pytest.mark.unit
def test_lifecycle_handle_exception_marks_fatal_crash_and_logs_without_locals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _HostApp()
    secret_canary = "PRIVATE_KEY_CANARY_424242"

    def _explode() -> None:
        api_secret = secret_canary  # noqa: F841
        raise ValueError(f"secret={secret_canary}")

    with caplog.at_level(logging.ERROR):
        try:
            _explode()
        except ValueError as exc:
            app._handle_exception(exc)

    assert app.fatal_ui_crash is True
    assert app.return_code == 1
    assert len(app.fatal_errors) == 1
    assert app_entry._resolve_app_exit_code(app, crashed=False) == 1

    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Traceback (most recent call last):" in logged
    assert "_explode" in logged
    assert "ValueError" in logged
    assert secret_canary not in logged


@pytest.mark.unit
def test_real_textual_fatal_error_omits_frame_locals_and_survives_return_code_reset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Real Textual App._fatal_error override omits locals from stderr renderables."""
    secret_canary = "TEXTUAL_FATAL_LOCAL_SECRET_999"

    class _CrashingTextualApp(LifecycleMixin, App[None]):
        def compose(self) -> ComposeResult:
            yield Static("hello")

        def on_mount(self) -> None:
            frame_secret = secret_canary  # noqa: F841
            raise RuntimeError("plain crash without secret in message")

        async def _shutdown_app_owned_lifecycles(self) -> None:
            return None

        async def _retire_app_sqlite_handles(self) -> None:
            return None

        def on_unmount(self, event) -> None:
            event.prevent_default()

    app = _CrashingTextualApp()
    app.run(headless=True)

    assert app.fatal_ui_crash is True
    rendered_text = capsys.readouterr().err
    assert "RuntimeError" in rendered_text
    assert secret_canary not in rendered_text

    # Even if exit() later clears return_code to 0, fatal_ui_crash keeps process exit non-zero.
    app._return_code = 0
    assert app_entry._resolve_app_exit_code(app, crashed=False) == 1


def _patch_entry_deps(monkeypatch: pytest.MonkeyPatch, fake_app_cls: type) -> None:
    monkeypatch.setattr(app_entry, "TldwCli", fake_app_cls)
    monkeypatch.setattr(app_entry, "initialize_early_logging", lambda: None)
    monkeypatch.setattr(app_entry, "load_cli_config_and_ensure_existence", lambda: None)
    monkeypatch.setattr(app_entry, "init_metrics_server", lambda: None)
    monkeypatch.setattr(app_entry, "init_otel_metrics", lambda: None)
    monkeypatch.setattr(app_entry, "install_termination_handlers", lambda: None)
    monkeypatch.setattr(app_entry, "arm_exit_watchdog", lambda **kwargs: None)
    monkeypatch.setattr(app_entry, "_is_source_tree", lambda _p: False)
    monkeypatch.setattr(
        app_entry,
        "_build_arg_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(
                serve=False,
                focus=False,
                no_splash=True,
                config=None,
            )
        ),
    )
    monkeypatch.setattr(app_entry, "apply_launch_options", lambda _a, _args: None)
    monkeypatch.setattr(
        "tldw_chatbook.Utils.terminal_utils.warm_up_image_protocol", lambda: None
    )
    monkeypatch.setattr(
        "tldw_chatbook.Utils.db_upgrade_notice.print_db_upgrade_notice_if_pending",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_chatbook.Utils.optional_deps.apply_config_eager_flags", lambda: None
    )
    monkeypatch.setattr(
        "tldw_chatbook.Tools.workspace_file_roots.set_launch_cwd", lambda: None
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_semantic_revision.install_semantic_coordination",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_chatbook.Sync_Interop.chat_sync_source.install_chat_sync_hashing",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_exchange_capture.install_safe_capture_trimming",
        lambda: None,
    )
    monkeypatch.setattr(
        "tldw_chatbook.config.migrate_config_file_if_needed", lambda: None
    )


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["textual_return_code", "escaped_exception"])
def test_entry_points_exit_nonzero_after_ui_crash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    secret_canary = "ENTRY_SECRET_CANARY_777"

    class _CrashingApp:
        def __init__(self) -> None:
            self.return_code: int | None = None
            self.fatal_ui_crash = False
            self._recovery_restart_request = None

        def run(self) -> None:
            if mode == "textual_return_code":
                self.return_code = 1
                return
            hidden_secret = secret_canary  # noqa: F841
            raise RuntimeError(f"boom {secret_canary}")

    _patch_entry_deps(monkeypatch, _CrashingApp)

    captured_errors: list[str] = []
    monkeypatch.setattr(
        app_entry.loguru_logger,
        "opt",
        lambda **kwargs: SimpleNamespace(
            error=lambda msg, *a: captured_errors.append(msg.format(*a))
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        app_entry._run_module_main()
    assert exc_info.value.code == 1

    cli_result = app_entry.main_cli_runner()
    assert cli_result == 1

    stderr_output = capsys.readouterr().err
    if mode == "escaped_exception":
        assert len(captured_errors) == 2
        assert "RuntimeError" in stderr_output
        assert secret_canary not in stderr_output
        for line in captured_errors:
            assert "RuntimeError" in line
            assert secret_canary not in line


@pytest.mark.unit
def test_main_cli_runner_preserves_clean_exit_and_recovery_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()

    class _CleanApp:
        def __init__(self) -> None:
            self.return_code = 0
            self.fatal_ui_crash = False
            self._recovery_restart_request = sentinel

        def run(self) -> None:
            return

    _patch_entry_deps(monkeypatch, _CleanApp)
    assert app_entry.main_cli_runner() is sentinel
    # _run_module_main returns normally without SystemExit on clean exit.
    app_entry._run_module_main()


@pytest.mark.unit
def test_minimal_recovery_propagates_crash_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeRecoveryApp:
        def __init__(self, return_code: int | None, fatal_ui_crash: bool) -> None:
            self.return_code = return_code
            self.fatal_ui_crash = fatal_ui_crash

        def run(self) -> None:
            return

    monkeypatch.setattr(
        recovery_launcher,
        "recovery_app",
        lambda reason, *, restart_request=None: _FakeRecoveryApp(1, False),
    )
    assert recovery_launcher.minimal_recovery("broken") == 1

    monkeypatch.setattr(
        recovery_launcher,
        "recovery_app",
        lambda reason, *, restart_request=None: _FakeRecoveryApp(0, True),
    )
    assert recovery_launcher.minimal_recovery("broken") == 1

    monkeypatch.setattr(
        recovery_launcher,
        "recovery_app",
        lambda reason, *, restart_request=None: _FakeRecoveryApp(0, False),
    )
    assert recovery_launcher.minimal_recovery("ok") == 0


# ---------------------------------------------------------------------------
# ADR-385 Rule 3: "Hidden is not on screen"
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_read_presentation_hidden_rejects_magic_mock() -> None:
    assert read_presentation_hidden(None) is False
    assert read_presentation_hidden(MagicMock()) is False
    assert read_presentation_hidden(SimpleNamespace(presentation_hidden=False)) is False
    assert read_presentation_hidden(SimpleNamespace(presentation_hidden=True)) is True


@pytest.mark.unit
def test_notices_raised_while_hidden_preserve_errors_summary_and_reentrancy() -> None:
    app = _HostApp()
    seen_by_listener: list[dict[str, object]] = []

    def _reentrant_listener(entry: dict[str, object]) -> None:
        seen_by_listener.append(entry)
        # Re-entering notify() from inside a listener must not recurse unboundedly.
        if entry["message"] == "hidden-1":
            app.notify("reentrant-child", severity="information")

    app.add_hidden_notice_listener(_reentrant_listener)

    assert app.presentation_hidden is False
    app.notify("visible-first", severity="information", timeout=4.0)
    assert [n["message"] for n in app.delivered_notices] == ["visible-first"]
    assert app.pending_hidden_notices == ()

    # Hide host: notices queue without starting Textual toast timers.
    app.set_presentation_hidden(True)
    assert app.presentation_hidden is True
    app.notify("hidden-1", title="Run", severity="warning", timeout=5.0, markup=False)
    app.notify("critical-error", severity="error", timeout=8.0)

    assert [n["message"] for n in app.delivered_notices] == ["visible-first"]
    assert [n["message"] for n in app.pending_hidden_notices] == [
        "hidden-1",
        "reentrant-child",
        "critical-error",
    ]
    # Reentrant call was queued, not recursively dispatched to listeners.
    assert [n["message"] for n in seen_by_listener] == ["hidden-1", "critical-error"]

    # Overflow past _MAX_HIDDEN_NOTICES preserves error notices and records dropped count.
    for idx in range(_MAX_HIDDEN_NOTICES + 5):
        app.notify(f"burst-{idx}", severity="information")
    assert len(app.pending_hidden_notices) == _MAX_HIDDEN_NOTICES
    assert any(n["message"] == "critical-error" for n in app.pending_hidden_notices)
    assert app.pending_hidden_notices[-1]["message"] == f"burst-{_MAX_HIDDEN_NOTICES + 4}"

    # Resume host: emits omitted-count summary toast followed by queued notices in FIFO order.
    app.set_presentation_hidden(False)
    assert app.presentation_hidden is False
    assert app.pending_hidden_notices == ()
    # 1 initial visible + 1 omitted-count summary + _MAX_HIDDEN_NOTICES queued
    assert len(app.delivered_notices) == 1 + 1 + _MAX_HIDDEN_NOTICES
    assert "omitted while hidden" in str(app.delivered_notices[1]["message"])
    assert any(n["message"] == "critical-error" for n in app.delivered_notices)
    assert app.delivered_notices[-1]["message"] == f"burst-{_MAX_HIDDEN_NOTICES + 4}"

    app.remove_hidden_notice_listener(_reentrant_listener)


@pytest.mark.unit
def test_live_toasts_captured_on_hide_and_flushed_on_resume() -> None:
    app = _HostApp()
    app._notifications = [
        Notification("already-visible", title="Heads up", severity="warning", timeout=3.0),
    ]
    app.set_presentation_hidden(True)
    assert app.cleared_live_notifications == 1
    assert app._notifications == []
    assert [n["message"] for n in app.pending_hidden_notices] == ["already-visible"]

    app.notify("arrived-while-hidden", severity="information")
    assert [n["message"] for n in app.pending_hidden_notices] == [
        "already-visible",
        "arrived-while-hidden",
    ]

    app.set_presentation_hidden(False)
    assert [n["message"] for n in app.delivered_notices] == [
        "already-visible",
        "arrived-while-hidden",
    ]


@pytest.mark.unit
def test_hidden_notice_queue_is_thread_safe_across_resume() -> None:
    app = _HostApp()
    app.set_presentation_hidden(True)
    errors: list[BaseException] = []
    total = 40

    def _worker() -> None:
        try:
            for idx in range(total):
                app.notify(f"thread-msg-{idx}")
                _ = app.pending_hidden_notices
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    time.sleep(0.002)
    app.set_presentation_hidden(False)
    thread.join(timeout=5.0)

    assert not errors
    assert app.pending_hidden_notices == ()
    delivered_msgs = {n["message"] for n in app.delivered_notices}
    assert delivered_msgs == {f"thread-msg-{idx}" for idx in range(total)}


@pytest.mark.unit
def test_receipts_not_acked_while_hidden_without_freezing_poll_markers() -> None:
    app = _HostApp()
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime

    ack_calls: list[tuple[str, str]] = []
    fake_marks = SimpleNamespace(
        acknowledge_console_unseen=lambda conv_id, receipt_id: (
            ack_calls.append((conv_id, receipt_id)) or True
        )
    )
    runtime._console_local_marks_service = lambda: fake_marks  # type: ignore[method-assign]

    screen = SimpleNamespace(
        app=app,
        _rendered_console_terminal_receipts=lambda _t, _m, conversation_id=None: (
            (conversation_id, "receipt-1"),
        ),
        _console_runtime=lambda: runtime,
        _console_runtime_attachment_generation=1,
        _last_native_transcript_refresh_key=("initial",),
        _console_transcript_sync_token=("initial-gate",),
        _hidden_receipt_resync_needed=False,
    )
    runtime.view = screen
    runtime._attached_generation = 1

    # While hidden: receipts are NOT acknowledged, yet sync markers advance so
    # the 0.2s Console poll skips redundant transcript redraws while hidden.
    app.set_presentation_hidden(True)
    assert (
        runtime.acknowledge_rendered_terminal_receipts(
            (("conv-1", "receipt-1"),),
            view=screen,
            attachment_generation=1,
        )
        == ()
    )
    acknowledge_console_transcript(
        screen,  # type: ignore[arg-type]
        MagicMock(),
        [],
        "conv-1",
        ("new-refresh",),
        ("new-gate",),
    )
    assert ack_calls == []
    assert screen._last_native_transcript_refresh_key == ("new-refresh",)
    assert screen._console_transcript_sync_token == ("new-gate",)
    assert screen._hidden_receipt_resync_needed is True

    # On show: LifecycleMixin resets both markers once so the next visible pass
    # re-runs and acknowledges the receipts actually on screen.
    app.set_presentation_hidden(False)
    assert screen._hidden_receipt_resync_needed is False
    assert screen._last_native_transcript_refresh_key is None
    assert screen._console_transcript_sync_token is None

    acknowledge_console_transcript(
        screen,  # type: ignore[arg-type]
        MagicMock(),
        [],
        "conv-1",
        ("new-refresh",),
        ("new-gate",),
    )
    assert ack_calls == [("conv-1", "receipt-1")]
    assert screen._last_native_transcript_refresh_key == ("new-refresh",)
    assert screen._console_transcript_sync_token == ("new-gate",)


@pytest.mark.unit
def test_decision_clocks_pause_local_and_local_views_while_hidden_keeping_remote() -> None:
    app = _HostApp()
    store = ConsoleChatStore()
    session = store.create_session(title="Hidden Gate Test")
    store.active_session_id = session.id
    announced: list[tuple[str, str]] = []

    controller = ConsoleChatController(store=store, provider_gateway=MagicMock())
    controller.app = app
    controller.set_pending_approval = lambda _payload: None
    controller.announce_hidden_decision = lambda sid, kind: announced.append((sid, kind))
    interrupt_host = controller._interrupt_host
    # Wire through the real TldwCli attribute (`app.console_runtime`), not `_console_runtime`.
    app.console_runtime = SimpleNamespace(chat_controller=controller, view=None)

    payload = {"round_id": "round-1", "session_id": session.id}
    clock = _DecisionClock(
        remaining=30.0,
        updated_at=time.monotonic(),
        payload=payload,
        requires_head=True,
    )
    interrupt_host.payloads[CONSOLE_PENDING_APPROVAL_KIND]["round-1"] = payload
    interrupt_host.registries[CONSOLE_PENDING_APPROVAL_KIND]["round-1"] = {
        "session_id": session.id,
        "decision_clock": clock,
    }
    interrupt_host.view_visible = True

    # Visible host: clock is active.
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is True
    assert payload["deadline_monotonic"] is not None

    # Hide host via LifecycleMixin: clock pauses immediately and announces decision.
    app.set_presentation_hidden(True)
    assert clock.answerable is False
    assert payload["deadline_monotonic"] is None
    remaining_at_hide = clock.remaining
    assert announced == [(session.id, CONSOLE_PENDING_APPROVAL_KIND)]

    # Time passing while hidden does NOT charge the decision clock.
    time.sleep(0.05)
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is False
    assert clock.remaining == remaining_at_hide

    # A local Textual decision view (e.g., Buddy modal or hook-review card) MUST ALSO pause while hidden.
    local_buddy_owner = object()
    interrupt_host._decision_views[local_buddy_owner] = (
        session.id,
        frozenset({CONSOLE_PENDING_APPROVAL_KIND}),
        None,
    )
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is False
    assert payload["deadline_monotonic"] is None

    # A genuine remote view (`("remote", target)`) stays answerable independently.
    remote_owner = ("remote", (session.id, "round-1"))
    interrupt_host._decision_views[remote_owner] = (
        session.id,
        frozenset({CONSOLE_PENDING_APPROVAL_KIND}),
        None,
    )
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is True
    assert payload["deadline_monotonic"] is not None

    # Removing the remote view while still hidden pauses the clock again.
    interrupt_host._decision_views.pop(remote_owner)
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is False
    assert payload["deadline_monotonic"] is None

    # Showing the host resumes the local clock cleanly.
    app.set_presentation_hidden(False)
    assert clock.answerable is True
    assert payload["deadline_monotonic"] is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_screen_displayed_predicate_and_manual_read_defer_while_hidden() -> None:
    app = _HostApp()
    screen = SimpleNamespace(app=app)
    app.screen = screen

    assert _console_screen_is_displayed(screen) is True
    app.set_presentation_hidden(True)
    assert _console_screen_is_displayed(screen) is False
    app.set_presentation_hidden(False)
    assert _console_screen_is_displayed(screen) is True

    # MagicMock app must NOT read as hidden.
    mock_app = MagicMock()
    mock_screen = SimpleNamespace(app=mock_app)
    mock_app.screen = mock_screen
    assert _console_screen_is_displayed(mock_screen) is True

    # Manual-read reminder must not schedule or acknowledge while host is hidden.
    scheduled_callbacks: list[object] = []
    module = ConsoleSessionController.__new__(ConsoleSessionController)
    module._screen = SimpleNamespace(
        call_after_refresh=lambda cb: scheduled_callbacks.append(cb),
    )
    module.app_instance = app
    module._manual_read_scheduled = False
    visit = ConsoleManualReadVisit(
        session_id="s-1",
        conversation_id="c-1",
        token="tok-1",
        marks=MagicMock(),
        profile_key="default",
        navigation_generation=1,
    )
    module._pending_manual_read_visit = visit

    app.set_presentation_hidden(True)
    module.schedule_manual_read_acknowledgement()
    assert scheduled_callbacks == []
    assert module._manual_read_scheduled is False
    assert await module._acknowledge_manual_read_visit(visit) is False
    assert module._pending_manual_read_visit is visit

    # Wire into runtime.view so showing the host automatically schedules the deferred visit.
    app.console_runtime = SimpleNamespace(
        chat_controller=None,
        view=SimpleNamespace(_session=module, _hidden_receipt_resync_needed=False),
    )
    app.set_presentation_hidden(False)
    assert len(scheduled_callbacks) == 1
    assert module._manual_read_scheduled is True
