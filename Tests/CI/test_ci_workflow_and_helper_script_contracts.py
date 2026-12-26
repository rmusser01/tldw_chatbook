"""CI workflow and helper shell script contracts (Batch 6)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_task_32011_linux_storage_workflow_drops_unsupported_python_311() -> None:
    workflow = _load_yaml(WORKFLOWS / "task-32011-linux-storage-evidence.yml")
    versions = workflow["jobs"]["linux-storage"]["strategy"]["matrix"]["python"]
    assert "3.11" not in [str(v) for v in versions]
    assert "3.12" in [str(v) for v in versions]


def test_self_hosted_qualification_uses_dev_branch_and_configurable_host_ip() -> None:
    path = WORKFLOWS / "self-hosted-runner-qualification.yml"
    raw = path.read_text(encoding="utf-8")
    workflow = _load_yaml(path)

    on_cfg = workflow.get("on", workflow.get(True))
    assert on_cfg["push"]["branches"] == ["dev"]
    assert "scripts/ci/self_hosted/**" in on_cfg["push"]["paths"]
    assert "codex/self-hosted-ci" not in raw
    assert "192.168.2.236" not in raw
    assert "vars.CI_HOST_LAN_IP" in raw

    readme = (REPO_ROOT / "scripts" / "ci" / "self_hosted" / "README.md").read_text(
        encoding="utf-8"
    )
    assert "codex/self-hosted-ci" not in readme
    assert "workflow integration pending PR merge" not in readme
    assert "Both PR lint jobs" not in readme
    assert "both lint jobs" not in readme


def test_manual_all_tests_job_installs_web_extra_and_chromium() -> None:
    workflow = _load_yaml(WORKFLOWS / "test.yml")
    all_tests = workflow["jobs"]["all-tests"]

    assert int(all_tests["timeout-minutes"]) >= 180
    step_runs = "\n".join(step.get("run", "") for step in all_tests["steps"])
    assert 'pip install -e ".[embeddings_rag,websearch,chunker,web]"' in step_runs
    assert "python -m playwright install --with-deps chromium" in step_runs


def test_diarizer_bakeoff_fails_workflow_when_der_unit_tests_fail() -> None:
    workflow = _load_yaml(WORKFLOWS / "diarizer-bakeoff.yml")
    steps = workflow["jobs"]["bakeoff"]["steps"]
    der_step = next(step for step in steps if step.get("id") == "der")
    assert not der_step.get("continue-on-error", False)


@pytest.mark.skipif(os.name == "nt", reason="Bash shell script check")
def test_audit_agent_uses_strict_mode_and_preserves_linter_failure(
    tmp_path: Path,
) -> None:
    script = REPO_ROOT / "Helper_Scripts" / "Agent-Tools" / "Audit-Agent" / "audit_agent.sh"
    text = script.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "| head -5 >>" not in text

    # Behavioral check: a failing ruff linter must not be silently swallowed.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ruff = fake_bin / "ruff"
    fake_ruff.write_text("#!/bin/bash\necho 'F401 unused import'\nexit 1\n", encoding="utf-8")
    fake_ruff.chmod(0o755)

    sample_py = tmp_path / "sample.py"
    sample_py.write_text("import os\n", encoding="utf-8")
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    env = {
        **os.environ,
        "HOME": str(fake_home),
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }
    proc = subprocess.run(
        ["bash", str(script), "Write", str(sample_py)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    log_files = list((fake_home / ".claude" / "audit_logs").glob("audit_*.log"))
    assert log_files
    log_text = log_files[0].read_text(encoding="utf-8")
    assert "F401 unused import" in log_text
    assert proc.returncode != 0


def test_install_higgs_sh_uses_strict_mode_and_avoids_bc_dependency() -> None:
    script = (
        REPO_ROOT / "Helper_Scripts" / "Higgs-Install" / "install_higgs.sh"
    ).read_text(encoding="utf-8")
    assert "set -euo pipefail" in script
    assert not re.search(r"\bbc\b", script)
    assert "${VIRTUAL_ENV:-}" in script
