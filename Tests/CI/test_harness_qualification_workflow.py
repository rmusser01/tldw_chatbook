"""Contract test for TASK-48308 cross-platform harness qualification CI workflow."""

from __future__ import annotations

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "harness-qualification.yml"


def test_harness_qualification_workflow_covers_linux_macos_windows_and_junit_evidence():
    assert WORKFLOW_PATH.is_file()
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    qualify = data["jobs"]["qualify"]
    matrix = qualify["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert "3.12" in matrix["python-version"]

    steps_text = "\n".join(str(step.get("run") or "") for step in qualify["steps"])
    for required_suite in (
        "Tests/Utils/test_process_tree_containment.py",
        "Tests/Tools/test_raw_shell_host_ergonomics.py",
        "Tests/Tools/test_sandbox_executor.py",
        "Tests/DB/test_agent_runs_multi_instance_leases.py",
        "Tests/Chat/test_headless_cli.py",
        "Tests/ACP/test_mcp_delegation_and_acp_server.py",
        "Tests/MCP/test_antigravity_interop_and_mcp_oauth.py",
        "Tests/Packaging/test_fleet_packaging_and_updates.py",
    ):
        assert required_suite in steps_text
        assert (REPO_ROOT / required_suite).is_file()

    assert "--junitxml=harness-qualification-${{ matrix.os }}.xml" in steps_text
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact")
        for step in qualify["steps"]
    )
