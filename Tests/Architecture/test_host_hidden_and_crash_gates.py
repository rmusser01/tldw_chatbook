"""Contract tests for ADR-385 Rule 2 (crash exit/no-locals traceback) & Rule 3 (hidden host state)."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook import app_entry
from tldw_chatbook.app_lifecycle import (
    _MAX_HIDDEN_NOTICES,
    LifecycleMixin,
    _format_plain_traceback_without_locals,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_interrupt_rounds import (
    CONSOLE_PENDING_APPROVAL_KIND,
    _DecisionClock,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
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

    fatal_flag = SimpleNamespace(return_code=None, fatal_ui_crash=True)
    assert app_entry._resolve_app_exit_code(fatal_flag, crashed=False) == 1

    escaped = SimpleNamespace(return_code=None, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(escaped, crashed=True) == 1

    # Booleans are not treated as integer exit codes.
    bool_code = SimpleNamespace(return_code=True, fatal_ui_crash=False)
    assert app_entry._resolve_app_exit_code(bool_code, crashed=False) == 0


@pytest.mark.unit
def test_plain_crash_traceback_omits_frame_local_variables_and_exception_message() -> None:
    secret_canary = "SUPER_SECRET_API_KEY_CANARY_98765"

    def _boom() -> None:
        local_key = secret_canary  # noqa: F841 -- intentionally present in frame locals
        raise RuntimeError(f"user prompt {secret_canary}")

    try:
        _boom()
    except RuntimeError as exc:
        entry_tb = app_entry._format_plain_crash_traceback(exc)
        lifecycle_tb = _format_plain_traceback_without_locals(exc)

    for formatted in (entry_tb, lifecycle_tb):
        assert "_boom" in formatted
        assert "RuntimeError" in formatted
        assert secret_canary not in formatted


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
    assert "_explode" in logged
    assert "ValueError" in logged
    assert secret_canary not in logged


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

    for line in captured_errors:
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


# ---------------------------------------------------------------------------
# ADR-385 Rule 3: "Hidden is not on screen"
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_notices_raised_while_hidden_do_not_expire_unseen_and_flush_on_resume() -> None:
    app = _HostApp()
    seen_by_listener: list[dict[str, object]] = []
    app.add_hidden_notice_listener(seen_by_listener.append)

    assert app.presentation_hidden is False
    app.notify("visible-first", severity="information", timeout=4.0)
    assert [n["message"] for n in app.delivered_notices] == ["visible-first"]
    assert app.pending_hidden_notices == ()

    # Hide host: notices queue without starting Textual toast timers.
    app.set_presentation_hidden(True)
    assert app.presentation_hidden is True
    app.notify("hidden-1", title="Run", severity="warning", timeout=5.0, markup=False)
    app.notify("hidden-2", severity="error", timeout=8.0)

    assert [n["message"] for n in app.delivered_notices] == ["visible-first"]
    assert [n["message"] for n in app.pending_hidden_notices] == ["hidden-1", "hidden-2"]
    assert [n["message"] for n in seen_by_listener] == ["hidden-1", "hidden-2"]

    # Bounded queue keeps the newest _MAX_HIDDEN_NOTICES entries.
    for idx in range(_MAX_HIDDEN_NOTICES + 5):
        app.notify(f"burst-{idx}")
    assert len(app.pending_hidden_notices) == _MAX_HIDDEN_NOTICES
    assert app.pending_hidden_notices[-1]["message"] == f"burst-{_MAX_HIDDEN_NOTICES + 4}"

    # Resume host: queued notices flush in FIFO order onto the visible UI.
    app.set_presentation_hidden(False)
    assert app.presentation_hidden is False
    assert app.pending_hidden_notices == ()
    assert len(app.delivered_notices) == 1 + _MAX_HIDDEN_NOTICES
    assert app.delivered_notices[-1]["message"] == f"burst-{_MAX_HIDDEN_NOTICES + 4}"

    app.remove_hidden_notice_listener(seen_by_listener.append)


@pytest.mark.unit
def test_receipts_are_not_acknowledged_while_host_is_hidden() -> None:
    app = _HostApp()
    runtime = ConsoleRuntime(app)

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
    )
    runtime.view = screen
    runtime._attached_generation = 1

    # While hidden: neither runtime nor background effect acknowledges receipts,
    # and the screen sync markers remain untouched for resume.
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
    assert screen._last_native_transcript_refresh_key == ("initial",)
    assert screen._console_transcript_sync_token == ("initial-gate",)

    # Once visible again: receipts acknowledge and sync markers advance.
    app.set_presentation_hidden(False)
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
def test_decision_clocks_pause_while_host_is_hidden_and_resume_when_visible() -> None:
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
    app.__dict__["_console_runtime"] = SimpleNamespace(chat_controller=controller)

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

    # Visible host: clock is active (answerable=True with a live deadline).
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

    # A remote decision view (e.g., mobile phone) remains answerable independently.
    interrupt_host._decision_views["mobile-1"] = (
        session.id,
        frozenset({CONSOLE_PENDING_APPROVAL_KIND}),
        None,
    )
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is True
    assert payload["deadline_monotonic"] is not None

    # Removing the remote view while still hidden pauses the clock again.
    interrupt_host._decision_views.clear()
    interrupt_host.refresh_decision_clocks()
    assert clock.answerable is False
    assert payload["deadline_monotonic"] is None

    # Showing the host resumes the local clock cleanly.
    app.set_presentation_hidden(False)
    assert clock.answerable is True
    assert payload["deadline_monotonic"] is not None
