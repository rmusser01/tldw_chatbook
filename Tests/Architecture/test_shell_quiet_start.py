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
    repo_root = Path(__file__).resolve().parents[2]
    probe = """
import os, sys
for k in list(os.environ):
    if k.startswith("CHATBOOK_SHELL_"):
        os.environ.pop(k, None)
from tldw_chatbook.Utils.startup_logging import quiet_startup_stderr
quiet_startup_stderr()
assert "tldw_chatbook.Utils.shell_quiet_start" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=env,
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
def test_held_console_stream_enforces_byte_cap_writelines_and_atomic_release() -> None:
    """HeldConsoleStream intercepts writelines, latches overflow to prevent torn escapes, and flushes atomically."""
    real = io.StringIO()
    stream = qs.HeldConsoleStream(real, max_chars=8)
    assert stream.write("12345") == 5
    # Exceeds cap -> latches overflow; even a smaller subsequent write is dropped until show.
    assert stream.write("67890") == 5
    stream.writelines(["ab", "cd"])
    assert stream.held_chars == 5
    assert stream.dropped_chars == 9
    assert real.getvalue() == ""

    flushed_count = stream.release_and_flush_for_show()
    assert flushed_count == 1
    assert real.getvalue() == "12345"
    assert stream.hidden is False
    stream.writelines(["X", "Y"])
    assert real.getvalue() == "12345XY"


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
    seeded = _fake_probe._result  # type: ignore[attr-defined]
    assert seeded.tgp is True
    assert seeded.sixel is False
    assert (seeded.cell.w, seeded.cell.h) == (9, 18)


@pytest.mark.unit
def test_warm_up_image_protocol_seeds_real_installed_textual_image_without_query() -> None:
    """Carbon C1/M3: real installed textual_image seeds cleanly with zero terminal writes/reads."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = """
import io, os, sys
from pathlib import Path

class _NoTouchTTY(io.StringIO):
    def isatty(self):
        return True
    def write(self, s):
        raise AssertionError(f"terminal write forbidden during hidden warm_up: {s!r}")

os.environ["CHATBOOK_SHELL_START_HIDDEN"] = "1"
os.environ["CHATBOOK_SHELL_TERM_ANSWERED"] = "1"
os.environ["CHATBOOK_SHELL_TERM_TGP"] = "1"
os.environ["CHATBOOK_SHELL_TERM_SIXEL"] = "0"
os.environ["CHATBOOK_SHELL_TERM_CELL"] = "11x22"
setattr(sys, "__stdout__", _NoTouchTTY())

from tldw_chatbook.Utils.terminal_utils import warm_up_image_protocol
ok = warm_up_image_protocol()
assert ok is True, f"expected True, got {ok}"
import textual_image.renderable as renderable
import textual_image.widget as widget
assert renderable.Image is renderable.TGPImage, f"got {renderable.Image}"
assert widget.Image is widget.AutoImage
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.unit
def test_warm_up_image_protocol_hidden_without_caps_uses_halfcell_without_terminal_query() -> None:
    """Carbon C1: CHATBOOK_SHELL_START_HIDDEN=1 without CHATBOOK_SHELL_TERM_ANSWERED seeds HalfcellImage safely."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = """
import io, os, sys

class _NoTouchTTY(io.StringIO):
    def isatty(self):
        return True
    def write(self, s):
        raise AssertionError(f"terminal write forbidden during hidden warm_up: {s!r}")

os.environ["CHATBOOK_SHELL_START_HIDDEN"] = "1"
os.environ.pop("CHATBOOK_SHELL_TERM_ANSWERED", None)
setattr(sys, "__stdout__", _NoTouchTTY())

from tldw_chatbook.Utils.terminal_utils import warm_up_image_protocol
ok = warm_up_image_protocol()
assert ok is True
import textual_image.renderable as renderable
import textual_image.widget as widget
assert renderable.Image is renderable.HalfcellImage
assert widget.Image is widget.AutoImage
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.unit
def test_warm_up_image_protocol_neutralizes_optional_deps_on_unsupported_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carbon C1: if seeding fails with unsupported_seam while hidden, neutralize lazy check_dependency."""
    from tldw_chatbook.Utils import optional_deps

    monkeypatch.setenv(qs.ENV_START_HIDDEN, "1")
    monkeypatch.setenv(qs.ENV_TERM_ANSWERED, "1")
    monkeypatch.setattr(
        qs, "seed_textual_image_capabilities", lambda **_kw: (False, "unsupported_seam")
    )
    monkeypatch.setitem(optional_deps.DEPENDENCIES_AVAILABLE, "textual_image", True)
    monkeypatch.setattr(
        terminal_utils.importlib,
        "import_module",
        lambda _name: (_ for _ in ()).throw(AssertionError("must not query terminal")),
    )
    # Save/restore sys.modules slots poisoned by unsupported_seam fallback.
    for mod in ("textual_image", "textual_image.renderable", "textual_image.widget"):
        monkeypatch.setitem(sys.modules, mod, sys.modules.get(mod))  # type: ignore[arg-type]
    assert terminal_utils.warm_up_image_protocol() is False
    assert optional_deps.DEPENDENCIES_AVAILABLE["textual_image"] is False
    assert sys.modules["textual_image"] is None
    assert sys.modules["textual_image.widget"] is None
    with pytest.raises(ImportError):
        __import__("textual_image.widget")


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


@pytest.mark.unit
def test_request_pre_show_terminal_and_recovery_restart_fail_closed_without_handlers(
    tmp_path: Path,
) -> None:
    """Carbon C2 + I4: hidden shell mode fails closed if no pre-show handoff or restart handler is registered."""
    log_file = tmp_path / "quiet.log"
    qs.activate_quiet_start(
        {qs.ENV_START_HIDDEN: "1", qs.ENV_START_LOG: str(log_file)},
        start_watch=False,
    )
    with pytest.raises(RuntimeError, match="pre_show_terminal_handoff_unavailable"):
        with qs.request_pre_show_terminal("startup_unlock"):
            pass

    req = recovery_restart.RecoveryRestart(
        archive=None,
        target_config=tmp_path / "config.toml",
        recovery_copies=False,
    )
    with pytest.raises(RuntimeError, match="shell_recovery_restart_handler_unavailable"):
        recovery_restart.restart(req)


@pytest.mark.unit
def test_is_shell_managed_excludes_served_children() -> None:
    """Carbon I4: CHATBOOK_CANVAS_CONTROL_PORT / CHATBOOK_SERVED_CHILD=1 must not trigger shell mode."""
    assert qs.is_shell_managed({"CHATBOOK_CANVAS_CONTROL_PORT": "12345"}) is False
    assert (
        qs.is_shell_managed(
            {"CHATBOOK_SERVED_CHILD": "1", qs.ENV_START_HIDDEN: "1"}
        )
        is False
    )
    assert qs.is_shell_managed({qs.ENV_START_HIDDEN: "1"}) is True


@pytest.mark.unit
def test_start_log_rejects_symlinks_hardens_permissions_and_falls_back_to_devnull_when_hidden(
    tmp_path: Path,
) -> None:
    """Carbon C5 + I1: O_NOFOLLOW rejects symlinks, pre-existing 0o644 tightens to 0o600, hidden-without-log uses devnull."""
    if os.name != "nt":
        real_target = tmp_path / "real.log"
        real_target.write_text("existing\n", encoding="utf-8")
        os.chmod(real_target, 0o644)
        symlink_log = tmp_path / "link.log"
        symlink_log.symlink_to(real_target)

        with pytest.raises(OSError):
            qs._open_owner_only_append(str(symlink_log))

        # Pre-existing 0o644 regular file is tightened to 0o600 on open.
        stream = qs._open_owner_only_append(str(real_target))
        stream.close()
        assert stat.S_IMODE(real_target.stat().st_mode) == 0o600

    # CHATBOOK_SHELL_START_HIDDEN=1 without CHATBOOK_SHELL_START_LOG redirects to devnull.
    state = qs.activate_quiet_start({qs.ENV_START_HIDDEN: "1"}, start_watch=False)
    assert state.active is True
    assert state.log_is_devnull is True
    assert state.log_stream is not None
    assert sys.stdout is state.log_stream
    assert sys.stderr is state.log_stream


@pytest.mark.unit
def test_win32_parent_shell_alive_preserves_64bit_handles() -> None:
    """Carbon C3: 64-bit Win32 HANDLE values > 0x7FFFFFFF must pass through without truncation."""
    big_handle = 0x0000000180000004
    seen: list[tuple[str, object]] = []

    class _FakeKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            seen.append(("open", (access, inherit, pid)))
            return big_handle

        def WaitForSingleObject(self, handle: int, timeout: int) -> int:
            seen.append(("wait", (handle, timeout)))
            return 0x00000102  # WAIT_TIMEOUT -> still alive

        def CloseHandle(self, handle: int) -> bool:
            seen.append(("close", handle))
            return True

    assert qs._is_parent_shell_alive(9999, win32_kernel32=_FakeKernel32()) is True
    assert seen == [
        ("open", (0x00100000, False, 9999)),
        ("wait", (big_handle, 0)),
        ("close", big_handle),
    ]


@pytest.mark.unit
def test_restore_terminal_modes_safely_runs_on_background_thread() -> None:
    """Carbon C4: restore_terminal_modes_safely succeeds from a non-main thread using pthread_sigmask."""
    buf = io.StringIO()
    results: list[bool] = []

    def _worker() -> None:
        results.append(qs.restore_terminal_modes_safely(buf))

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=5.0)
    assert results == [True]
    assert buf.getvalue() == qs.MODE_RESET


@pytest.mark.unit
def test_startup_unlock_reset_outcome_copy_reaches_borrowed_terminal_not_start_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carbon I3: reset/re-key outcome _say() and _paused() run inside one borrowed terminal lease."""
    log_file = tmp_path / "start.log"
    real_stderr = io.StringIO()
    orig_stderr = sys.stderr
    orig_dunder_stderr = sys.__stderr__
    sys.stderr = real_stderr
    sys.__dict__["__stderr__"] = real_stderr
    handoff_events: list[tuple[str, str]] = []
    try:
        qs.activate_quiet_start(
            {qs.ENV_START_HIDDEN: "1", qs.ENV_START_LOG: str(log_file)},
            start_watch=False,
        )
        qs.register_pre_show_terminal_handoff(
            qs.PreShowTerminalHandoff(
                acquire=lambda reason: handoff_events.append(("acquire", reason)),
                release=lambda reason: handoff_events.append(("release", reason)),
            )
        )
        monkeypatch.setattr(
            recovery_launcher,
            "startup_preflight",
            lambda: (recovery_launcher.UNLOCK_RESET_REASON, None),
        )
        monkeypatch.setattr(
            "tldw_chatbook.Backup_Recovery.storage_admission.admit_startup",
            lambda: None,
        )
        monkeypatch.setattr(
            "tldw_chatbook.config.reset_encrypted_config_values",
            lambda: True,
        )
        monkeypatch.setattr(recovery_launcher, "_choice", lambda _prompt: "")

        result = recovery_launcher.startup_unlock()
        assert result is None
        assert recovery_launcher.UNLOCK_RESET_DONE in real_stderr.getvalue()
        assert recovery_launcher.UNLOCK_RESET_DONE not in log_file.read_text(encoding="utf-8")
        assert handoff_events == [
            ("acquire", "startup_unlock"),
            ("release", "startup_unlock"),
        ]
    finally:
        qs._reset_quiet_start_for_tests()
        sys.stderr = orig_stderr
        sys.__dict__["__stderr__"] = orig_dunder_stderr
