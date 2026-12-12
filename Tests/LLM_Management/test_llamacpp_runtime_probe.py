import os
import sys
import time
from threading import Event

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX subprocesses"
)


def _register_script(tmp_path, script):
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    binary = tmp_path / "private-probe-target"
    binary.write_text(f"#!{sys.executable}\n" + script)
    binary.chmod(0o700)
    repo = RuntimeRepository(tmp_path / "runtimes")
    return repo, repo.register_custom(binary, expected_revision=0)


def test_probe_executes_only_fixed_arguments_and_projects_typed_evidence(
    tmp_path, monkeypatch
):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    monkeypatch.setenv("CHATBOOK_PRIVATE_PROBE_SECRET", "fixture-secret")
    repo, ref = _register_script(
        tmp_path,
        """
import os
import sys
assert "CHATBOOK_PRIVATE_PROBE_SECRET" not in os.environ
assert not sys.stdin.read()
assert len(sys.argv) == 2
if sys.argv[1] == "--version":
    print("version: 1234 (abcd123)", file=sys.stderr)
    print("/private/path/binary")
elif sys.argv[1] == "--help":
    print("----- common params -----")
    print("-h, --help  Help text")
    print("--list-devices   body containing /private/path")
elif sys.argv[1] == "--list-devices":
    print("Available devices:")
    print("  Metal: user device /private/path")
    print("  /private/path: invalid")
else:
    raise SystemExit(2)
""",
    )
    result = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.build == "b1234 (abcd123)"
    assert result.flags == ("--help", "--list-devices", "-h")
    assert result.flags_complete
    assert result.devices == ("Metal",)
    assert "/private/path" not in repr(result)
    stored = repo.load().records[0]
    assert stored.build == result.build and stored.status == "executable"
    assert "Metal" not in repo.root.joinpath("registry.json").read_text()


@pytest.mark.parametrize("fd", [1, 2])
def test_probe_caps_either_pipe_and_never_accepts_partial_output(tmp_path, fd):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        "import os\n"
        "os.write(1, b'version: 1234 (abcd123)\\n')\n"
        f"os.write({fd}, b'x' * (128 * 1024))\n",
    )
    result = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.build is None
    assert repo.load().records[0].status == "registered"
    assert list(repo.root.joinpath("claims").iterdir()) == []


def test_probe_timeout_and_cancellation_release_only_after_child_exit(
    tmp_path, monkeypatch
):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_probe as probes

    monkeypatch.setattr(probes, "_PROBE_SECONDS", 0.2)
    repo, ref = _register_script(tmp_path, "import time\ntime.sleep(60)\n")
    started = time.monotonic()
    result = probes.probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.build is None and time.monotonic() - started < 3
    cancel = Event()
    cancel.set()
    revision = repo.load().revision
    assert probes.probe_runtime(repo, ref, cancel, expected_revision=revision).cancelled
    assert repo.load().revision == revision
    assert list(repo.root.joinpath("claims").iterdir()) == []


def test_probe_monitor_failure_returns_unknown_and_reaps_child(tmp_path, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_probe as probes

    repo, ref = _register_script(tmp_path, "import time\ntime.sleep(60)\n")

    def unreadable(*_args):
        raise OSError("private path must not escape")

    monkeypatch.setattr(probes, "_drain", unreadable)
    assert probes.probe_runtime(repo, ref, Event(), expected_revision=1).build is None
    assert list(repo.root.joinpath("claims").iterdir()) == []


def test_probe_terminates_group_when_its_leader_exits_first(tmp_path, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_probe as probes

    monkeypatch.setattr(probes, "_PROBE_SECONDS", 0.3)
    completed = tmp_path / "late-helper"
    repo, ref = _register_script(
        tmp_path,
        "import os, pathlib, time\n"
        "if os.fork(): os._exit(0)\n"
        "time.sleep(0.7)\n"
        f"pathlib.Path({str(completed)!r}).touch()\n",
    )
    assert probes.probe_runtime(repo, ref, Event(), expected_revision=1).build is None
    time.sleep(0.6)
    assert not completed.exists()


@pytest.mark.parametrize("package_version", ["0.5.0", "0.5.0-dev"])
def test_probe_recognises_package_build_version_and_comma_separated_help(
    tmp_path, package_version
):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        f"""
import sys
if sys.argv[1] == "--version":
    print("version: {package_version} (build 11146, commit 7fe450e19)", file=sys.stderr)
elif sys.argv[1] == "--help":
    print("----- common params -----")
    print("-h,    --help, --usage                  print usage and exit")
    print("--list-devices                          print devices")
else:
    print("Available devices:")
    print("  BLAS: Accelerate (0 MiB, 0 MiB free)")
""",
    )
    result = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.build == "b11146 (7fe450e19)"
    assert result.flags == ("--help", "--list-devices", "--usage", "-h")
    assert result.devices == ("BLAS",)


def test_opt_in_installed_llamacpp_probe(tmp_path):
    from pathlib import Path

    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    selected = os.environ.get("CHATBOOK_TEST_LLAMA_SERVER")
    if not selected:
        pytest.skip("select an existing llama-server via CHATBOOK_TEST_LLAMA_SERVER")
    repo = RuntimeRepository(tmp_path / "runtimes")
    ref = repo.register_custom(Path(selected), expected_revision=0)
    observed = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert observed.build is not None
    assert "--help" in observed.flags
    assert "--device" in observed.flags
    if "--flash-attn" in observed.flags:
        assert observed.flash_attention_values is True
    assert repo.load().records[0].build == observed.build
    print(f"Installed runtime reported {observed.build}")
    print(f"Help options: {len(observed.flags)}, complete: {observed.flags_complete}")
    print(f"Device evidence {'available' if observed.devices else 'unavailable'}")


def test_large_help_keeps_device_check_when_the_fixed_option_is_observed(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        """
import sys
if sys.argv[1] == "--version":
    print("version: 1234 (abcd123)")
elif sys.argv[1] == "--help":
    print("----- common params -----")
    print("--help  Help")
    for number in range(320):
        print(f"--option-{number}  Description")
    print("--list-devices  List devices")
    print("-dev, --device DEVICES  Select devices")
    print("-c, --ctx-size N  Context")
elif sys.argv[1] == "--list-devices":
    print("Available devices:")
    print("  BLAS: description")
""",
    )
    observed = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert observed.build == "b1234 (abcd123)"
    assert len(observed.flags) == 256
    assert not observed.flags_complete
    assert {"--list-devices", "--device", "--ctx-size"} <= set(observed.flags)
    assert observed.devices == ("BLAS",)
    stored = repo.load().records[0]
    assert stored.flags == observed.flags
    assert not stored.flags_complete


def test_probe_uses_only_admissible_selectors_from_the_device_listing(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        """
import sys
if sys.argv[1] == "--version":
    print("version: 1234 (abcd123)")
elif sys.argv[1] == "--help":
    print("----- common params -----")
    print("--help  explanation containing /private/help.txt")
    print("--list-devices  List devices")
    print("--device DEVICES  Select devices")
else:
    print("  CUDA1: diagnostic outside the listing")
    print("Available devices:")
    print("  CUDA0: user device with 9999 MiB free")
    print("  Vulkan2: user device")
    print("  MTL0: Apple graphics")
    print("  arbitrary: unknown format")
    print("  GPU-abc12345-def: private hardware identifier")
    print("  RPC:1234: remote")
    print("Diagnostic boundary")
    print("  CUDA2: diagnostic outside the listing")
""",
    )
    result = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.devices == ("CUDA0", "MTL0", "Vulkan2")
    registry = (repo.root / "registry.json").read_text()
    for private in (
        "CUDA0",
        "MTL0",
        "Vulkan2",
        "GPU-abc12345",
        "9999 MiB",
        "/private/help",
    ):
        assert private not in registry


def test_unrecognized_help_does_not_establish_absence(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        """
import sys
if sys.argv[1] == "--version":
    print("version: 1234 (abcd123)")
else:
    print("--ctx-size  Incomplete wrapper output")
""",
    )
    result = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert result.flags is None
    assert not result.flags_complete
    assert result.devices is None


@pytest.mark.parametrize(
    ("suffix", "supports_modes"),
    [(" [on|off|auto]  flash attention", True), ("  enable flash attention", False)],
)
def test_probe_distinguishes_flash_attention_signatures(
    tmp_path, suffix, supports_modes
):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime

    repo, ref = _register_script(
        tmp_path,
        "import sys\n"
        "if sys.argv[1] == '--version': print('version: 42')\n"
        "else:\n"
        "    print('----- common params -----')\n"
        "    print('--help  Help')\n"
        f"    print({('-fa, --flash-attn' + suffix)!r})\n",
    )
    evidence = probe_runtime(repo, ref, Event(), expected_revision=1)
    assert evidence.flash_attention_values is supports_modes
    assert repo.load().records[0].flash_attention_values is supports_modes
