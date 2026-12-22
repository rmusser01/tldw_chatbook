"""Contract test for TASK-48308 cross-platform harness qualification CI workflow."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

yaml = pytest.importorskip("yaml")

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
    referenced_tests = sorted(set(re.findall(r"Tests/[A-Za-z0-9_./-]+\.py", steps_text)))
    assert len(referenced_tests) >= 14
    for test_rel in referenced_tests:
        assert (REPO_ROOT / test_rel).is_file(), f"Missing workflow test file: {test_rel}"

    assert "--junitxml=harness-qualification-${{ matrix.os }}.xml" in steps_text
    assert "--junitxml=harness-packaging-${{ matrix.os }}.xml" in steps_text
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact")
        for step in qualify["steps"]
    )
