"""Security tests for Utils/file_manager_reveal.py and Utils/windows_system_programs.py."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


class _RecordingSubprocess:
    DEVNULL = subprocess.DEVNULL
    SubprocessError = subprocess.SubprocessError
    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, returncode: int = 0) -> None:
        self.calls: list[tuple[str, object, dict[str, object]]] = []
        self.returncode = returncode

    def Popen(self, command, **kwargs):  # noqa: N802
        self.calls.append(("Popen", command, kwargs))
        return SimpleNamespace(pid=0)

    def run(self, command, **kwargs):
        self.calls.append(("run", command, kwargs))
        return SimpleNamespace(returncode=self.returncode)


def test_windows_program_resolves_from_system_directory_parent_and_ignores_systemroot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Utils import windows_system_programs

    real_win = tmp_path / "RealWindows"
    real_sys32 = real_win / "System32"
    real_sys32.mkdir(parents=True)
    real_explorer = real_win / "explorer.exe"
    real_explorer.touch()

    evil_win = tmp_path / "EvilRoot"
    evil_win.mkdir()
    (evil_win / "explorer.exe").touch()

    monkeypatch.setenv("SystemRoot", str(evil_win))
    monkeypatch.setattr(
        windows_system_programs, "_system_directory", lambda: str(real_sys32)
    )

    assert windows_system_programs.windows_program("explorer.exe") == str(real_explorer)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "explorer",
        "../explorer.exe",
        "sub\\explorer.exe",
        "explorer.cmd",
        "explorer.exe:stream",
    ],
)
def test_windows_program_rejects_non_plain_exe_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_name: str
) -> None:
    from tldw_chatbook.Utils import windows_system_programs

    sys32 = tmp_path / "Windows" / "System32"
    sys32.mkdir(parents=True)
    monkeypatch.setattr(
        windows_system_programs, "_system_directory", lambda: str(sys32)
    )
    with pytest.raises(ValueError):
        windows_system_programs.windows_program(bad_name)


def test_windows_reveal_ignores_untrusted_systemroot_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Utils import file_manager_reveal as reveal
    from tldw_chatbook.Utils import windows_system_programs

    real_win = tmp_path / "RealWindows"
    real_sys32 = real_win / "System32"
    real_sys32.mkdir(parents=True)
    real_explorer = real_win / "explorer.exe"
    real_explorer.touch()

    evil_win = tmp_path / "EvilRoot"
    evil_win.mkdir()
    (evil_win / "explorer.exe").touch()

    target = tmp_path / "report.pdf"
    target.write_bytes(b"%PDF-1.4\n")

    launcher = _RecordingSubprocess()
    monkeypatch.setenv("SystemRoot", str(evil_win))
    monkeypatch.setattr(
        windows_system_programs, "_system_directory", lambda: str(real_sys32)
    )
    monkeypatch.setattr(reveal, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(reveal, "subprocess", launcher)

    assert reveal.reveal_in_file_manager(target) is True
    assert len(launcher.calls) == 1
    kind, command, kwargs = launcher.calls[0]
    assert kind == "Popen"
    assert command == [str(real_explorer), "/select,", str(target)]
    assert kwargs.get("executable") == str(real_explorer)


def test_linux_reveal_ignores_cwd_and_relative_path_gdbus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    planted = tmp_path / "gdbus"
    planted.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    planted.chmod(0o755)
    target = tmp_path / "doc.pdf"
    target.write_bytes(b"%PDF-1.4\n")

    launcher = _RecordingSubprocess()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", f".{os.pathsep}{tmp_path}{os.pathsep}")
    monkeypatch.setattr(reveal, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(reveal, "subprocess", launcher)

    assert reveal.file_manager_reveal_label() == ""
    assert reveal.reveal_in_file_manager(target) is False
    assert launcher.calls == []
