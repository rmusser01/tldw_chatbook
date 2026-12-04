"""Check the argument and artifact boundaries of the native launchers."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from Packaging.macos.build_app import MacOSBuilder
from Packaging.windows import build_windows

WINDOWS = Path(build_windows.__file__).parent


@pytest.mark.skipif(os.name == "nt", reason="The macOS app wrapper uses Bash")
@pytest.mark.parametrize("terminal", ["Apple_Terminal", "iTerm.app", "other"])
@pytest.mark.parametrize(
    "args", [[], ["--config", "my file's settings.toml", "--debug", ""]]
)
def test_generated_bundle_preserves_launch_arguments(tmp_path, terminal, args):
    builder = MacOSBuilder()
    builder.dist_dir = tmp_path / "My Build"
    binaries = builder.dist_dir / f"{builder.app_name}.app/Contents/MacOS"
    binaries.mkdir(parents=True)
    wrapper = binaries / "tldw_chatbook"
    capture = tmp_path / "args"
    script = (
        '#!/bin/bash\nfor arg in "$@"; do printf "%s\\0" "$arg"; done > "$CAPTURE"\n'
    )
    wrapper.write_text(script)
    wrapper.chmod(0o755)
    osa = tmp_path / "osascript"
    osa.write_text(script + 'cat > "$CAPTURE.applescript"\n')
    osa.chmod(0o755)
    builder.create_launcher_script()
    env = {
        **os.environ,
        "TERM_PROGRAM": terminal,
        "CAPTURE": str(capture),
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
    }
    subprocess.run(
        [str(wrapper), *args],
        cwd=tmp_path,
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
    )
    values = capture.read_bytes().split(b"\0")[:-1]
    observed = [value.decode() for value in values]
    if terminal == "other":
        assert observed == ["-", str(binaries), *args]
        assert "quoted form of" in Path(str(capture) + ".applescript").read_text()
    else:
        assert observed == args


@pytest.mark.parametrize(
    "portable,explicit,success",
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_windows_entry_resolves_only_requested_compiler(
    monkeypatch, tmp_path, portable, explicit, success, capsys
):
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "Programs"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "Programs x86"))
    compiler = tmp_path / "Compiler tools" / "makensis.exe"
    compiler.parent.mkdir()
    compiler.touch()
    monkeypatch.setattr(build_windows.shutil, "which", lambda _: None)
    monkeypatch.setattr(build_windows, "create_icon", lambda: True)
    monkeypatch.setattr(build_windows, "create_license", lambda: None)
    monkeypatch.setattr(build_windows, "build_executables", lambda mode: True)
    archive = Mock(return_value=True)
    monkeypatch.setattr(build_windows, "create_portable_zip", archive)
    calls = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(build_windows.subprocess, "run", calls)
    monkeypatch.setattr(
        sys,
        "argv",
        ["builder"]
        + (["--portable"] if portable else [])
        + (["--nsis-path", str(compiler)] if explicit else []),
    )
    if not success:
        with pytest.raises(SystemExit, match="1"):
            build_windows.main()
        assert "NSIS compiler missing" in capsys.readouterr().err
        assert calls.call_count == 1
        return
    build_windows.main()
    if portable:
        archive.assert_called_once_with("standard")
        assert calls.call_count == 1
    else:
        assert calls.call_args.args[0][0] == str(compiler)


def test_optional_server_component_is_resolved_while_packaging():
    script = (WINDOWS / "installer.nsi").read_text()
    lines = [s.strip() for s in script.splitlines() if not s.lstrip().startswith(";")]
    section = lines.index('Section "Web Server Support" SEC02')
    assert lines[section - 1] == "!ifdef HAVE_WEB_SERVER"
    end = lines.index("SectionEnd", section)
    commands = lines[section:end]
    assert not any("FileExists" in c for c in commands)
    assert 'File "dist\\tldw-serve.exe"' in commands
    assert any("CreateShortCut" in c and "tldw-serve.bat" in c for c in commands)
    assert lines[end + 1] == "!endif"


@pytest.mark.parametrize("arg,port", [("", "8000"), ("8111", "8111")])
def test_web_launcher_prints_the_port_it_passes(arg, port):
    lines = (WINDOWS / "scripts/tldw-serve.bat").read_text().splitlines()
    # Evaluate the two assignments before consuming the command lines, as cmd does.
    variables = {}
    for line in lines:
        if line.lower().startswith('set "port='):
            variables["PORT"] = line.split("=", 1)[1].rstrip('"')
        elif line.lower().startswith('if not "%~1"=="" set "port=') and arg:
            variables["PORT"] = arg
        elif "localhost:" in line or "--port " in line:
            expanded = line.replace("%PORT%", variables.get("PORT", ""))
            assert f"localhost:{port}" in expanded or f'--port "{port}"' in expanded
