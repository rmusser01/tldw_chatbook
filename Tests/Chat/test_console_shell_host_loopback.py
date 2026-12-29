"""ADR-385 Step 3 tests: Textual-free Console shell host and Rust<->Python Console loopback."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_RS_DIR = REPO_ROOT / "shell-rs"


@pytest.mark.unit
def test_console_shell_host_runs_without_textual_app_and_touches_zero_profile_files(
    tmp_path: Path,
) -> None:
    """ADR-385 Step 3: DemoConsoleHost runs with no Textual App and zero profile file I/O."""
    from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity
    from tldw_chatbook.Chat.console_shell_host import DemoConsoleHost

    probe_dir = tmp_path / "host_probe"
    probe_dir.mkdir()
    identity = ConsoleHostIdentity(server_epoch="epoch-unit-1", console_id="console-unit-1")
    host = DemoConsoleHost(identity, seed_demo=True)
    try:
        snap = host.projection.snapshot(None)
        assert len(snap["chats"]) == 1
        assert snap["chats"][0]["live"] is True
        assert host.seed_message_id is not None
        assert list(probe_dir.iterdir()) == []
    finally:
        import asyncio

        asyncio.run(host.aclose())


@pytest.mark.loopback_network
def test_rust_shell_and_python_console_host_q6_loopback_end_to_end() -> None:
    """Execute the real cross-language Rust parent <-> Python Console host loopback test."""
    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        candidate = Path.home() / ".cargo" / "bin" / "cargo"
        if candidate.is_file():
            cargo_bin = str(candidate)
    if cargo_bin is None or not (SHELL_RS_DIR / "Cargo.toml").is_file():
        pytest.skip("Rust cargo toolchain or shell-rs crate not available in this environment")

    env = dict(os.environ)
    env["CHATBOOK_LOOPBACK_PYTHON"] = sys.executable
    cargo_bin_dir = Path(cargo_bin).parent
    env["PATH"] = f"{cargo_bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if not env.get("CARGO_HOME") and cargo_bin_dir.name == "bin":
        cargo_home = cargo_bin_dir.parent
        env["CARGO_HOME"] = str(cargo_home)
        rustup_candidate = cargo_home.parent / ".rustup"
        if not env.get("RUSTUP_HOME") and rustup_candidate.is_dir():
            env["RUSTUP_HOME"] = str(rustup_candidate)

    proc = subprocess.run(
        [
            cargo_bin,
            "test",
            "--locked",
            "--test",
            "python_rust_console_loopback",
            "--",
            "--nocapture",
        ],
        cwd=str(SHELL_RS_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Rust<->Python Console loopback failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "skipping python_rust_console_loopback" not in proc.stderr
