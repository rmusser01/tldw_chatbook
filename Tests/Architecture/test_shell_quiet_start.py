"""Contract tests for ADR-385 Rule 2 & Rule 6 Gate 3 (quiet start & pre-show handoff)."""

from __future__ import annotations

import io
import os
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import launcher as recovery_launcher
from tldw_chatbook.Backup_Recovery import recovery_restart
from tldw_chatbook.Utils import shell_quiet_start as qs
from tldw_chatbook.Utils import terminal_utils


@pytest.fixture(autouse=True)
def _clean_quiet_start_state():
    qs._reset_quiet_start_for_tests()
    try:
        yield
    finally:
        qs._reset_quiet_start_for_tests()


@pytest.mark.unit
def test_quiet_start_is_zero_import_noop_outside_shell_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside shell mode, quiet_startup_stderr must not import shell_quiet_start."""
    probe = """
import os, sys
for k in list(os.environ):
    if k.startswith("CHATBOOK_SHELL_"):
        os.environ.pop(k, None)
from tldw_chatbook.Utils.startup_logging import quiet_startup_stderr
quiet_startup_stderr()
assert "tldw_chatbook.Utils.shell_quiet_start" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.unit
def test_quiet_start_redirects_streams_owner_only_and_holds_console_writes(
    tmp_path: Path,
) -> None:
    """CHATBOOK_SHELL_START_LOG redirects stdout/stderr (0o600) and HeldConsoleStream buffers direct writes."""
    log_file = tmp_path / "host-start.log"
    real_console = io.StringIO()
    orig_dunder_stdout = sys.__stdout__
    sys.__stdout__ = real_console  # type: ignore[misc]
    try:
        state = qs.activate_quiet_start(
            {
                qs.ENV_START_HIDDEN: "1",
                qs.ENV_START_LOG: str(log_file),
            },
            start_watch=False,
        )
        assert state.active is True
        assert state.start_hidden is True
        assert isinstance(sys.__stdout__, qs.HeldConsoleStream)

        print("startup-stdout-line")
        print("startup-stderr-line", file=sys.stderr)
        assert real_console.getvalue() == ""

        # Direct write to sys.__stdout__ (e.g. textual_image Kitty emission) is held while hidden.
        sys.__stdout__.write("\x1b_Ga=T;data\x1b\\")
        sys.__stdout__.flush()
        assert real_console.getvalue() == ""
        assert state.console_stream is not None
        assert state.console_stream.held_writes == 1

        # Registered driver thread writes pass through immediately.
        state.console_stream.driver_thread = threading.get_ident()
        sys.__stdout__.write("DRIVER_FRAME")
        assert real_console.getvalue() == "DRIVER_FRAME"
        state.console_stream.driver_thread = None

        # On first show, held chunks drain in exact order and flush cleanly.
        held = state.console_stream.release_for_show()
        assert held == ["\x1b_Ga=T;data\x1b\\"]
        state.console_stream.flush_held_to_real(held)
        assert real_console.getvalue() == "DRIVER_FRAME\x1b_Ga=T;data\x1b\\"

        log_text = log_file.read_text(encoding="utf-8")
        assert "startup-stdout-line" in log_text
        assert "startup-stderr-line" in log_text

        if os.name != "nt":
            mode = stat.S_IMODE(log_file.stat().st_mode)
            assert mode == 0o600
    finally:
        qs._reset_quiet_start_for_tests()
        sys.__stdout__ = orig_dunder_stdout  # type: ignore[misc]


@pytest.mark.unit
def test_held_console_stream_enforces_byte_cap() -> None:
    """HeldConsoleStream drops excess bytes past max_chars instead of growing unboundedly."""
    real = io.StringIO()
    stream = qs.HeldConsoleStream(real, max_chars=8)
    assert stream.write("12345") == 5
    assert stream.write("67890") == 5
    assert stream.held_chars == 5
    assert stream.dropped_chars == 5
    held = stream.release_for_show()
    assert held == ["12345"]


@pytest.mark.unit
def test_parse_shell_env_helpers_handle_valid_and_invalid_values() -> None:
    assert qs.parse_shell_term_size({qs.ENV_TERM_SIZE: "120x40"}) == (120, 40)
    assert qs.parse_shell_term_size({qs.ENV_TERM_SIZE: "0x40"}) is None
    assert qs.parse_shell_term_size({qs.ENV_TERM_SIZE: "bad"}) is None

    assert qs.parse_shell_pid({qs.ENV_SHELL_PID: "4242"}) == 4242
    assert qs.parse_shell_pid({qs.ENV_SHELL_PID: "0"}) is None
    assert qs.parse_shell_pid({qs.ENV_SHELL_PID: "abc"}) is None

    assert qs.parse_shell_loss_exit_seconds({}) == qs.DEFAULT_SHELL_LOSS_EXIT_S
    assert qs.parse_shell_loss_exit_seconds({qs.ENV_SHELL_LOSS_EXIT_S: "15.5"}) == 15.5
    assert qs.parse_shell_loss_exit_seconds({qs.ENV_SHELL_LOSS_EXIT_S: "-2"}) == qs.DEFAULT_SHELL_LOSS_EXIT_S

    caps = qs.parse_shell_image_capabilities(
        {
            qs.ENV_TERM_ANSWERED: "1",
            qs.ENV_TERM_SIXEL: "0",
            qs.ENV_TERM_TGP: "1",
            qs.ENV_TERM_CELL: "12x24",
        }
    )
    assert caps == qs.ShellTerminalImageCapabilities(
        terminal_answered=True,
        sixel=False,
        tgp=True,
        cell_width=12,
        cell_height=24,
        cell_from_terminal=True,
    )


@pytest.mark.unit
def test_warm_up_image_protocol_seeds_textual_image_without_terminal_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADR-385 Q8: when shell passes CHATBOOK_SHELL_TERM_*, warm_up seeds probe_terminal._result."""
    recorded: dict[str, object] = {}

    class _FakeCellSize:
        def __init__(self, w: int, h: int) -> None:
            self.w, self.h = w, h

    class _FakeCaps:
        def __init__(self, cell: _FakeCellSize, *, sixel: bool, tgp: bool) -> None:
            self.cell = cell
            self.sixel = sixel
            self.tgp = tgp

    def _fake_probe() -> None:
        raise AssertionError("terminal query must not run when seeded")

    fake_pkg = types.ModuleType("textual_image")
    fake_terminal = types.ModuleType("textual_image._terminal")
    fake_terminal.CellSize = _FakeCellSize  # type: ignore[attr-defined]
    fake_terminal.TerminalCapabilities = _FakeCaps  # type: ignore[attr-defined]
    fake_terminal.probe_terminal = _fake_probe  # type: ignore[attr-defined]

    fake_widget = types.ModuleType("textual_image.widget")
    fake_renderable = types.ModuleType("textual_image.renderable")
    fake_renderable.Image = type("Image", (), {"__module__": "textual_image.renderable.tgp"})  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "textual_image", fake_pkg)
    monkeypatch.setitem(sys.modules, "textual_image._terminal", fake_terminal)
    monkeypatch.setitem(sys.modules, "textual_image.widget", fake_widget)
    monkeypatch.setitem(sys.modules, "textual_image.renderable", fake_renderable)
    monkeypatch.setattr(
        "tldw_chatbook.Utils.optional_deps.check_dependency",
        lambda name: name == "textual_image",
    )
    monkeypatch.setenv(qs.ENV_START_HIDDEN, "1")
    monkeypatch.setenv(qs.ENV_TERM_ANSWERED, "1")
    monkeypatch.setenv(qs.ENV_TERM_TGP, "1")
    monkeypatch.setenv(qs.ENV_TERM_SIXEL, "0")
    monkeypatch.setenv(qs.ENV_TERM_CELL, "9x18")

    def _fake_import(name: str):
        recorded["imported"] = name
        assert hasattr(_fake_probe, "_result")
        return fake_widget

    monkeypatch.setattr(terminal_utils.importlib, "import_module", _fake_import)

    assert terminal_utils.warm_up_image_protocol() is True
    assert recorded["imported"] == "textual_image.widget"
    seeded = getattr(_fake_probe, "_result")
    assert seeded.tgp is True
    assert seeded.sixel is False
    assert (seeded.cell.w, seeded.cell.h) == (9, 18)


@pytest.mark.unit
def test_warm_up_image_protocol_skips_query_when_hidden_and_unseeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When CHATBOOK_SHELL_START_HIDDEN=1 without shell capabilities, never import textual_image.widget."""
    monkeypatch.setenv(qs.ENV_START_HIDDEN, "1")
    monkeypatch.delenv(qs.ENV_TERM_ANSWERED, raising=False)
    monkeypatch.setattr(
        terminal_utils.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(AssertionError("must not query terminal")),
    )
    assert terminal_utils.warm_up_image_protocol() is False


@pytest.mark.unit
def test_watch_shell_from_start_restores_terminal_interrupts_and_forces_exit() -> None:
    """When parent shell vanishes before app handoff, restore terminal first, interrupt main, then exit 75."""
    events: list[object] = []

    qs._APP_WATCH_HANDOFF.clear()
    # Spawn a short-lived child process that exits immediately so its PID is genuinely gone.
    short = subprocess.Popen([sys.executable, "-c", "pass"])
    short.wait(timeout=5)
    dead_pid = short.pid

    qs._watch_shell_from_start(
        dead_pid,
        exit_grace_s=0.05,
        poll_interval_s=0.01,
        on_shell_loss=lambda: events.append("restore_terminal"),
        interrupt_fn=lambda: events.append("interrupt_main"),
        force_exit_fn=lambda code: events.append(("force_exit", code)),
    )
    assert events == ["restore_terminal", "interrupt_main", ("force_exit", qs.EXIT_SHELL_LOST)]


@pytest.mark.unit
def test_watch_shell_from_start_disarms_cleanly_on_app_handoff() -> None:
    """handoff_shell_watch_to_app() prevents any restore/interrupt/exit once the app owns the watch."""
    events: list[str] = []
    qs._APP_WATCH_HANDOFF.clear()
    qs.handoff_shell_watch_to_app()
    qs._watch_shell_from_start(
        os.getpid(),
        exit_grace_s=0.01,
        poll_interval_s=0.01,
        on_shell_loss=lambda: events.append("restore"),
        interrupt_fn=lambda: events.append("interrupt"),
        force_exit_fn=lambda _code: events.append("exit"),
    )
    assert events == []


@pytest.mark.unit
def test_pre_show_terminal_handoff_wraps_minimal_recovery_and_restores_quiet_streams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """minimal_recovery acquires terminal from shell, restores real stdout/stderr during run, then releases."""
    log_file = tmp_path / "start.log"
    real_console = io.StringIO()
    orig_dunder_stdout = sys.__stdout__
    sys.__stdout__ = real_console  # type: ignore[misc]
    trace: list[tuple[str, object]] = []
    try:
        state = qs.activate_quiet_start(
            {qs.ENV_START_HIDDEN: "1", qs.ENV_START_LOG: str(log_file)},
            start_watch=False,
        )
        qs.register_pre_show_terminal_handoff(
            qs.PreShowTerminalHandoff(
                acquire=lambda reason: trace.append(("acquire", reason)),
                release=lambda reason: trace.append(("release", reason)),
            )
        )

        class _StubRecoveryApp:
            return_code = 0
            fatal_ui_crash = False

            def run(self) -> None:
                assert sys.stdout is real_console
                assert state.console_stream is not None
                assert state.console_stream.hidden is False
                trace.append(("run", "recovery"))

        monkeypatch.setattr(
            recovery_launcher,
            "recovery_app",
            lambda reason, *, restart_request=None: _StubRecoveryApp(),
        )
        code = recovery_launcher.minimal_recovery("recovery_pending")
        assert code == 0
        assert trace == [
            ("acquire", "minimal_recovery:recovery_pending"),
            ("run", "recovery"),
            ("release", "minimal_recovery:recovery_pending"),
        ]
        # After release, quiet-start redirection and console stream hold are back in force.
        assert sys.stdout is state.log_stream
        assert state.console_stream is not None
        assert state.console_stream.hidden is True
    finally:
        qs._reset_quiet_start_for_tests()
        sys.__stdout__ = orig_dunder_stdout  # type: ignore[misc]


@pytest.mark.unit
def test_recovery_restart_delegates_to_shell_handler_and_exits_76(tmp_path: Path) -> None:
    """Under a parent shell, recovery_restart hands RecoveryRestart to the shell and exits 76."""
    captured: list[recovery_restart.RecoveryRestart] = []
    qs.register_shell_recovery_restart_handler(captured.append)

    req = recovery_restart.RecoveryRestart(
        archive=tmp_path / "backup.tar.gz",
        target_config=tmp_path / "config.toml",
        recovery_copies=True,
    )
    with pytest.raises(SystemExit) as exc_info:
        recovery_restart.restart(req)
    assert exc_info.value.code == qs.EXIT_RECOVERY_RESTART_REQUESTED
    assert captured == [req]


@pytest.mark.unit
def test_startup_unlock_interactive_borrows_terminal_and_never_passes_password_to_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interactive startup_unlock acquires/releases terminal around getpass without exposing the secret."""
    handoff_events: list[tuple[str, str]] = []
    qs.register_pre_show_terminal_handoff(
        qs.PreShowTerminalHandoff(
            acquire=lambda reason: handoff_events.append(("acquire", reason)),
            release=lambda reason: handoff_events.append(("release", reason)),
        )
    )
    monkeypatch.setattr(recovery_launcher, "_say", lambda _msg: None)
    monkeypatch.setattr(recovery_launcher, "_secret", lambda _prompt: "top-secret-passphrase")
    monkeypatch.setattr(recovery_launcher, "_check_password", lambda *_args: None)

    reason, password = recovery_launcher._unlock_interactively(
        SimpleNamespace(), {}, "verifier"
    )
    assert reason is None
    assert password == "top-secret-passphrase"
    assert handoff_events == [
        ("acquire", "startup_unlock"),
        ("release", "startup_unlock"),
    ]
    # Shell handoff callbacks never received any credential string.
    assert all("top-secret-passphrase" not in str(evt) for evt in handoff_events)
