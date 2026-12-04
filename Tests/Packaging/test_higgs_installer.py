"""Exercise the documented, standalone Higgs installation checks offline."""

from pathlib import Path
import runpy
import subprocess
import sys
import tomllib
from collections import namedtuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "Helper_Scripts/Higgs-Install"
VERIFIER = SCRIPTS / "verify_higgs_installation.py"


@pytest.mark.parametrize(
    "failure", ["core", "dependency", "integration", "initialization", None]
)
def test_verifier_command_returns_required_checks_status(failure, tmp_path):
    # An isolated interpreter supplies only these deterministic fixture modules.
    modules = tmp_path / "packages"
    for directory in ("boson_multimodal/serve", "tldw_chatbook/TTS/backends"):
        (modules / directory).mkdir(parents=True)
    if failure != "core":
        (modules / "boson_multimodal/serve/serve_engine.py").write_text(
            "class HiggsAudioServeEngine: pass\n"
        )
    for name in (
        "torch",
        "torchaudio",
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "transformers",
    ):
        if name == "numpy" and failure == "dependency":
            continue
        (modules / (name + ".py")).touch()
    if failure == "initialization":
        (modules / "tldw_chatbook/TTS/backends/higgs.py").write_text(
            "class HiggsAudioTTSBackend:\n    def __init__(self): raise RuntimeError('cannot initialize')\n"
        )
    elif failure != "integration":
        (modules / "tldw_chatbook/TTS/backends/higgs.py").write_text(
            "class HiggsAudioTTSBackend: pass\n"
        )
    harness = "import runpy, sys\nsys.path.insert(0, sys.argv[1])\nrunpy.run_path(sys.argv[2], run_name='__main__')"
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-c", harness, str(modules), str(VERIFIER)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert ("PASSED" if failure is None else "FAILED") in child.stdout
    assert child.returncode == (0 if failure is None else 1)


@pytest.mark.parametrize("minor,expected", [(9, False), (11, False), (12, True)])
def test_installers_check_the_interpreter_before_install(minor, expected, monkeypatch):
    Version = namedtuple("Version", "major minor micro")
    version = Version(3, minor, 0)
    verify = runpy.run_path(str(VERIFIER))["check_python_version"]
    monkeypatch.setattr(sys, "version_info", version)
    assert verify() == expected
    # Both scripts use the standalone verifier's short preflight before any clone or pip.
    for filename in ["install_higgs.sh", "install_higgs.bat"]:
        shell = (SCRIPTS / filename).read_text()
        assert shell.index("--check-python") < shell.index("git clone")
        assert shell.index("--check-python") < shell.index("-m pip install")
    with (ROOT / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["requires-python"] == ">=3.12"
