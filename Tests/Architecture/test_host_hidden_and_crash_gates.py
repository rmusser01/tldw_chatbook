"""Contract tests for ADR-385 Rule 2 (crash exit/no-locals traceback) & Rule 3 (hidden host state)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.notifications import Notification
from textual.widgets import Static

from Tests.Chat.console_controller_factory import bind_app
from tldw_chatbook import app_entry, app_host_presentation, app_services
from tldw_chatbook.app_host_presentation import (
    _MAX_HIDDEN_NOTICES,
    HostPresentationMixin,
)
from tldw_chatbook.app_lifecycle import LifecycleMixin
from tldw_chatbook.app_services import read_presentation_hidden
from tldw_chatbook.Backup_Recovery import launcher as recovery_launcher
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_interrupt_rounds import (
    CONSOLE_PENDING_APPROVAL_KIND,
    _DecisionClock,
)
from tldw_chatbook.Chat.console_runtime import (
    ConsoleRuntime,
    _ProjectDispatchDecision,
)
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


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["app", "recovery"])
def test_the_app_and_the_recovery_host_share_one_fatal_error_exit(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """One copy of the exit, and it prints no locals or message from either host."""
    secret_canary = "SHARED_EXIT_SECRET_CANARY_31"
    closed: list[object] = []
    shared = app_services.close_after_fatal_error

    def _spy(app) -> None:
        closed.append(app)
        shared(app)

    monkeypatch.setattr(app_services, "close_after_fatal_error", _spy)
    monkeypatch.setattr(app_host_presentation, "close_after_fatal_error", _spy)

    class _App(HostPresentationMixin, App[None]):
        pass

    host = _App() if kind == "app" else recovery_launcher.recovery_app("broken")
    try:
        try:
            frame_secret = secret_canary  # noqa: F841
            raise RuntimeError(f"boom {secret_canary}")
        except RuntimeError:
            host._fatal_error()
    finally:
        if kind == "recovery":
            host.recovery_service.close()

    assert closed == [host]
    assert host.fatal_ui_crash is True
    printed = "".join(
        segment.text for part in host._exit_renderables for segment in part.segments
    )
    assert "RuntimeError" in printed
    assert secret_canary not in printed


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


class _PausingQueue(deque):
    """A notice queue that stops a worker inside one notification or snapshot."""

    def __init__(self, notices, step: str) -> None:
        super().__init__(notices)
        self.step = step
        self.reached, self.release = threading.Event(), threading.Event()

    def _pause(self) -> None:
        self.reached.set()
        assert self.release.wait(10)

    def append(self, notice) -> None:
        if self.step == "notification":
            self._pause()
        super().append(notice)

    def __iter__(self):
        for index, notice in enumerate(super().__iter__()):
            if self.step == "snapshot" and index == 0:
                self._pause()
            yield notice


@pytest.mark.unit
@pytest.mark.parametrize("step", ["notification", "snapshot"])
def test_hidden_notice_queue_is_thread_safe_across_resume(step: str) -> None:
    """A show that arrives inside a notification or a snapshot waits for it."""
    app = _HostApp()
    app.set_presentation_hidden(True)
    app.notify("first")
    queue = _PausingQueue(app.__dict__["_hidden_notices"], step)
    app.__dict__["_hidden_notices"] = queue
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            app.notify("second")
            _ = app.pending_hidden_notices
            app.notify("third")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=_worker, daemon=True)
    show = threading.Thread(
        target=app.set_presentation_hidden, args=(False,), daemon=True
    )
    worker.start()
    try:
        assert queue.reached.wait(10)
        show.start()
        show.join(timeout=0.2)
        assert show.is_alive(), "the show did not wait for the worker"
    finally:
        queue.release.set()
    worker.join(timeout=10)
    show.join(timeout=10)

    assert not worker.is_alive() and not show.is_alive()
    assert not errors
    assert app.pending_hidden_notices == ()
    assert sorted(n["message"] for n in app.delivered_notices) == [
        "first",
        "second",
        "third",
    ]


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

    # On show with answerable view: LifecycleMixin acknowledges deferred receipts directly
    # without forcing a redundant DOM rebuild, and pokes the sync timer / fleet wake.
    sync_started: list[bool] = []
    wake_poked: list[bool] = []
    screen._start_console_transcript_sync_timer = lambda: sync_started.append(True)
    screen._fleet = SimpleNamespace(_poke_console_wake_retry=lambda: wake_poked.append(True))
    app.screen = screen
    runtime._reconciled_view = screen

    app.set_presentation_hidden(False)
    assert screen._hidden_receipt_resync_needed is False
    assert screen._hidden_deferred_receipts is None
    assert ack_calls == [("conv-1", "receipt-1")]
    assert sync_started == [True]
    assert wake_poked == [True]
    # Refresh key stayed intact (no unnecessary DOM rebuild after turn already painted).
    assert screen._last_native_transcript_refresh_key == ("new-refresh",)
    assert screen._console_transcript_sync_token == ("new-gate",)


@pytest.mark.unit
@pytest.mark.parametrize("outcome", ["taken", "refused", "raised", "reattached"])
def test_receipts_not_taken_on_show_are_read_again(outcome: str) -> None:
    """A receipt the show could not acknowledge reopens the transcript's sync gates."""
    app = _HostApp()
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    view = SimpleNamespace(
        app=app,
        _hidden_receipt_resync_needed=True,
        _hidden_deferred_receipts=((("conv-1", "receipt-1"),), 1),
        _last_native_transcript_refresh_key=("painted",),
        _console_transcript_sync_token=("painted-gate",),
    )
    app.screen = runtime.view = runtime._reconciled_view = view
    runtime._attached_generation = 2 if outcome == "reattached" else 1
    writes: list[tuple[str, str]] = []

    def _write(conversation_id: str, receipt_id: str) -> bool:
        writes.append((conversation_id, receipt_id))
        if outcome == "raised":
            raise OSError("database is locked")
        return outcome == "taken"

    runtime._console_local_marks_service = lambda: SimpleNamespace(
        acknowledge_console_unseen=_write
    )

    app.set_presentation_hidden(True)
    app.set_presentation_hidden(False)

    assert writes == ([] if outcome == "reattached" else [("conv-1", "receipt-1")])
    gates = (view._last_native_transcript_refresh_key, view._console_transcript_sync_token)
    kept = (("painted",), ("painted-gate",))
    assert gates == (kept if outcome == "taken" else (None, None))


@pytest.mark.unit
def test_decision_clocks_pause_local_and_local_views_while_hidden_keeping_remote() -> None:
    app = _HostApp()
    store = ConsoleChatStore()
    session = store.create_session(title="Hidden Gate Test")
    store.active_session_id = session.id
    announced: list[tuple[str, str]] = []

    controller = ConsoleChatController(store=store, provider_gateway=MagicMock())
    bind_app(controller, app)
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
        call_later=lambda cb: scheduled_callbacks.append(cb),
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


@pytest.mark.unit
def test_minimal_recovery_never_imports_app_or_app_entry_in_fresh_process() -> None:
    """Carbon C1: minimal_recovery must run before admit_startup without importing app."""
    import subprocess
    import sys

    probe = """
import sys
class _ForbidApp:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("tldw_chatbook.app", "tldw_chatbook.app_entry"):
            raise AssertionError(f"forbidden import during minimal_recovery: {fullname}")
        return None
sys.meta_path.insert(0, _ForbidApp())
from tldw_chatbook.Backup_Recovery import launcher
class _StubApp:
    return_code = 7
    fatal_ui_crash = False
    def run(self):
        return None
launcher.recovery_app = lambda reason, *, restart_request=None: _StubApp()
code = launcher.minimal_recovery("recovery_pending")
assert code == 7, f"expected 7, got {code}"
assert "tldw_chatbook.app" not in sys.modules
assert "tldw_chatbook.app_entry" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.unit
def test_inflight_notify_event_captured_while_hidden_and_bool_time_left_ignored() -> None:
    """Carbon I2 + M2: _on_notify intercepts in-flight toasts; bool time_left is ignored."""
    app = _HostApp()
    app._notifications = [
        SimpleNamespace(
            message="bool-left",
            title="",
            severity="information",
            timeout=5.0,
            time_left=True,
            has_expired=False,
            markup=False,
        )
    ]
    app.set_presentation_hidden(True)
    assert app.pending_hidden_notices[0]["timeout"] == 5.0

    # Simulate an in-flight Textual Notify event dispatched after set_presentation_hidden(True).
    inflight = SimpleNamespace(
        notification=Notification("arrived-in-flight", severity="warning", timeout=4.0)
    )
    app._on_notify(inflight)
    assert [n["message"] for n in app.pending_hidden_notices] == [
        "bool-left",
        "arrived-in-flight",
    ]


@pytest.mark.unit
def test_adr336_retained_decision_and_project_instruction_pause_on_hide_and_remount_on_show() -> (
    None
):
    """Carbon C2: real ADR-336 retained decisions and project-instruction timers pause when hidden."""
    app = _HostApp()
    store = ConsoleChatStore()
    session = store.create_session(title="ADR-336 Retained Hidden Test")
    store.active_session_id = session.id

    controller = ConsoleChatController(store=store, provider_gateway=MagicMock())
    bind_app(controller, app)
    runtime = ConsoleRuntime(app)
    runtime._chat_controller = controller
    runtime._chat_store = store
    controller.set_pending_decision = runtime._project_pending_decision_to_attached_view
    app.console_runtime = runtime

    fake_view = SimpleNamespace(
        app=app,
        _hidden_receipt_resync_needed=False,
        _hidden_deferred_receipts=None,
    )
    app.screen = fake_view
    runtime.view = fake_view
    runtime._reconciled_view = fake_view
    runtime._attached_generation = 3

    pause_calls: list[int | None] = []
    project_pi_calls: list[bool] = []
    remount_approval_calls: list[bool] = []
    remount_kinds_calls: list[str] = []

    runtime._pause_project_instruction_generation = lambda gen: pause_calls.append(gen)  # type: ignore[method-assign]
    runtime._project_pending_project_instruction_decisions = lambda: project_pi_calls.append(True)  # type: ignore[method-assign]
    runtime.remount_pending_approval = lambda: remount_approval_calls.append(True)  # type: ignore[method-assign]
    controller._remount_session_kinds = lambda sid: remount_kinds_calls.append(sid)  # type: ignore[method-assign]

    interrupt_host = controller._interrupt_host
    interrupt_host.view_visible = True

    # Register a real ADR-336 retained approval round on Console.
    now = time.monotonic()
    decision_id = "dec-adr336-1"
    state = {
        "session_id": session.id,
        "decision_type": "approval",
        "decision_id": decision_id,
        "timeout_seconds": 30.0,
        "remaining_active_seconds": 30.0,
        "active_since": now,
        "settled": False,
        "revoked": False,
    }
    interrupt_host.registries[CONSOLE_PENDING_APPROVAL_KIND][decision_id] = state
    interrupt_host.payloads[CONSOLE_PENDING_APPROVAL_KIND][decision_id] = {
        "round_id": decision_id,
        "session_id": session.id,
        "phase": "pending",
    }
    controller._console_answerable_decision_by_session[session.id] = decision_id
    controller._answerable_decision_by_session[session.id] = decision_id
    controller.pending_decision_projection = lambda sid: (  # type: ignore[method-assign]
        SimpleNamespace(
            decision_id=decision_id,
            decision_type="approval",
            session_id=sid,
            payload={"phase": "pending"},
        )
        if sid == session.id
        else None
    )

    assert runtime.has_answerable_view() is True
    assert interrupt_host._approval_view_is_detached() is False

    # Hide host: has_answerable_view becomes False, _approval_view_is_detached becomes True,
    # ADR-336 answerable clock pauses, and project-instruction generation pauses.
    app.set_presentation_hidden(True)
    assert runtime.has_answerable_view() is False
    assert interrupt_host._approval_view_is_detached() is True
    assert controller._answerable_decision_by_session.get(session.id) is None
    assert pause_calls == [3]

    # Clear mounted Console decision to simulate a decision raised while hidden, then show:
    # remount_pending_approval, _remount_session_kinds, and _project_pending_project_instruction_decisions run.
    controller._console_answerable_decision_by_session.pop(session.id, None)
    app.set_presentation_hidden(False)
    assert runtime.has_answerable_view() is True
    assert interrupt_host._approval_view_is_detached() is False
    assert remount_approval_calls == [True]
    assert remount_kinds_calls == [session.id]
    assert project_pi_calls == [True]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_real_textual_on_notify_prevents_default_while_hidden_and_no_double_dispatch_visible() -> (
    None
):
    """Carbon R3-1: real App.run_test() MRO dispatch must intercept in-flight Notify and avoid double-dispatch."""
    on_notify_super_calls: list[str] = []

    class _CountingApp(App[None]):
        def _on_notify(self, event: object) -> None:
            notif = getattr(event, "notification", None)
            on_notify_super_calls.append(getattr(notif, "message", ""))
            super()._on_notify(event)  # type: ignore[misc]

    class _RealHostApp(HostPresentationMixin, _CountingApp):
        def compose(self) -> ComposeResult:
            yield Static("host")

    app = _RealHostApp()
    async with app.run_test() as pilot:
        # 1. Post a toast and hide BEFORE the message pump drains Notify.
        app.notify("in-flight-before-hide", severity="warning", timeout=5.0)
        app.set_presentation_hidden(True)
        await pilot.pause()

        assert list(app._notifications) == []
        assert on_notify_super_calls == []
        assert [n["message"] for n in app.pending_hidden_notices] == [
            "in-flight-before-hide"
        ]

        # 2. Show again: flushed toast plus a new visible toast each hit App._on_notify exactly once.
        app.set_presentation_hidden(False)
        await pilot.pause()
        assert on_notify_super_calls == ["in-flight-before-hide"]

        app.notify("visible-once", severity="information", timeout=5.0)
        await pilot.pause()
        assert on_notify_super_calls == ["in-flight-before-hide", "visible-once"]


@pytest.mark.unit
def test_console_is_on_screen_false_while_hidden_and_refreshes_attention() -> None:
    """Carbon R3-2: _console_is_on_screen returns False when host_presentation_hidden is True."""
    app = _HostApp()
    runtime = ConsoleRuntime(app)
    fake_view = SimpleNamespace(app=app)
    app.screen = fake_view
    app.screen_stack = [fake_view]
    runtime.view = fake_view
    runtime._reconciled_view = fake_view
    app.console_runtime = runtime

    attention_refreshes: list[bool] = []
    runtime.request_console_attention_refresh = lambda: attention_refreshes.append(True)  # type: ignore[method-assign]

    assert runtime._console_is_on_screen() is True

    app.set_presentation_hidden(True)
    assert runtime._console_is_on_screen() is False
    assert len(attention_refreshes) == 1

    app.set_presentation_hidden(False)
    assert runtime._console_is_on_screen() is True
    assert len(attention_refreshes) == 2


@pytest.mark.unit
def test_settled_decision_while_hidden_clears_stale_card_on_show() -> None:
    """Carbon R3-3: a decision card mounted before hide and settled while hidden clears on show."""
    app = _HostApp()
    store = ConsoleChatStore()
    session = store.create_session(title="Settled Hidden Decision")
    store.active_session_id = session.id

    controller = ConsoleChatController(store=store, provider_gateway=MagicMock())
    bind_app(controller, app)
    runtime = ConsoleRuntime(app)
    runtime._chat_controller = controller
    runtime._chat_store = store
    app.console_runtime = runtime

    fake_view = SimpleNamespace(
        app=app,
        _hidden_receipt_resync_needed=False,
        _hidden_deferred_receipts=None,
        _task_resume_state=SimpleNamespace(
            pending_approval={"round_id": "dec-settled"},
            pending_skill_install=None,
            pending_skill_script=None,
        ),
    )
    app.screen = fake_view
    runtime.view = fake_view
    runtime._reconciled_view = fake_view
    runtime._attached_generation = 1

    clear_calls: list[bool] = []
    controller.pending_decision_projection = lambda _sid: None  # type: ignore[method-assign]
    controller.project_pending_decision_for_active_session = lambda: (  # type: ignore[method-assign]
        clear_calls.append(True) or True
    )

    app.set_presentation_hidden(True)
    # Settled while hidden: _console_answerable_decision_by_session was cleared,
    # but view._task_resume_state.pending_approval still carries the stale card.
    controller._console_answerable_decision_by_session.pop(session.id, None)

    app.set_presentation_hidden(False)
    assert clear_calls == [True]


@pytest.mark.unit
def test_open_project_instruction_modal_pauses_on_hide_and_resumes_timer_on_show() -> None:
    """Carbon R3-4: open ProjectInstructionNoticeModal keeps projected_generation and resumes timer on show."""
    app = _HostApp()
    runtime = ConsoleRuntime(app)
    fake_modal = object()
    fake_view = SimpleNamespace(
        app=app,
        _hidden_receipt_resync_needed=False,
        _hidden_deferred_receipts=None,
        _session=SimpleNamespace(
            _project_instruction_decision_modals={"pi-dec-1": fake_modal}
        ),
    )
    # Modal is on top of screen_stack, so app.screen is fake_modal (has_answerable_view() is False).
    app.screen = fake_modal
    app.screen_stack = [fake_view, fake_modal]
    runtime.view = fake_view
    runtime._reconciled_view = fake_view
    runtime._attached_generation = 7
    app.console_runtime = runtime

    decision = _ProjectDispatchDecision(
        decision_id="pi-dec-1",
        session_id="sess-1",
        order=1,
        notice=SimpleNamespace(),
        completed=threading.Event(),
        projected_generation=7,
        answerable_since=time.monotonic() - 2.0,
        answerable_seconds_remaining=30.0,
        ever_answerable=True,
    )
    runtime._project_dispatch_decisions["pi-dec-1"] = decision

    app.set_presentation_hidden(True)
    assert decision.projected_generation == 7
    assert decision.answerable_since is None
    assert decision.answerable_seconds_remaining < 30.0

    app.set_presentation_hidden(False)
    assert runtime.has_answerable_view() is False
    assert decision.projected_generation == 7
    assert decision.answerable_since is not None


@pytest.mark.unit
def test_unhide_still_refreshes_console_state_when_queued_toast_raises() -> None:
    """Batch 5 (#4569): a failing queued notice must not skip subsequent notices
    or _refresh_console_hidden_state."""

    class _Base:
        def __init__(self) -> None:
            self.delivered: list[str] = []

        def notify(self, message: str, **_kwargs) -> None:
            if message == "bad":
                raise RuntimeError("broken markup")
            self.delivered.append(message)

    class _App(LifecycleMixin, _Base):
        def __init__(self) -> None:
            super().__init__()
            self.refreshed: list[bool] = []

        def _refresh_console_hidden_state(self, *, now_hidden: bool) -> None:
            self.refreshed.append(now_hidden)

    app = _App()
    app.set_presentation_hidden(True)
    app.notify("bad")
    app.notify("good")
    app.set_presentation_hidden(False)
    assert app.delivered == ["good"]
    assert app.refreshed == [True, False]


@pytest.mark.unit
def test_real_textual_fatal_error_omits_exception_message_secret(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Batch 5 (#4569): _fatal_error stderr output also omits exception message secrets."""
    secret_msg = "FATAL_EXC_MSG_SECRET_777"

    class _CrashingMsgApp(LifecycleMixin, App[None]):
        def compose(self) -> ComposeResult:
            yield Static("hello")

        def on_mount(self) -> None:
            raise RuntimeError(secret_msg)

        async def _shutdown_app_owned_lifecycles(self) -> None:
            return None

        async def _retire_app_sqlite_handles(self) -> None:
            return None

        def on_unmount(self, event) -> None:
            event.prevent_default()

    app = _CrashingMsgApp()
    app.run(headless=True)
    rendered = capsys.readouterr().err
    assert "RuntimeError" in rendered
    assert secret_msg not in rendered


