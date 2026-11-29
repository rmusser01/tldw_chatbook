"""Exercise the qualification entry point with the normal pytest network policy.

Also pins the ``pull_request.paths`` filter to what the job runs (TASK-43046).
"""

from __future__ import annotations

import ast
import asyncio
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from Tests.private_profile import private_profile_test

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/plugin-qualification.yml"
QUALIFY_STEP = "Exercise explicit lifecycle and regression boundaries"

#: For each listed test outside the plugin and hooks trees, files holding the
#: code behind its platform-specific assertions. Each must start the workflow.
#: TASK-43010: #3711 changed receipt_store.py, made Tool Pack composition
#: succeed on Windows, and the startup test's Windows oracle went red unseen.
_PLATFORM_CODE_BEHIND = {
    "Tests/Performance/test_app_startup_performance.py": (
        "tldw_chatbook/Tool_Packs/receipt_store.py",
    ),
    "Tests/DB/test_private_sqlite_inventory.py": (
        "tldw_chatbook/DB/private_sqlite.py",
    ),
    "Tests/Agents/test_run_hooks.py": ("tldw_chatbook/Agents/run_hooks.py",),
}


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _paths_filter(workflow: dict) -> list[str]:
    # YAML 1.1 reads the bare key ``on`` as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    return triggers["pull_request"]["paths"]


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a GitHub ``paths`` glob that uses only ``*`` and ``**``."""
    translated = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**", index):
            translated.append(".*")
            index += 2
        elif pattern[index] == "*":
            translated.append("[^/]*")
            index += 1
        else:
            translated.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(translated) + r"\Z")


def _starts_workflow(path: str, patterns: list[str]) -> bool:
    return any(_glob_regex(pattern).match(path) for pattern in patterns)


def _qualify_source(workflow: dict) -> str:
    return next(
        step["run"]
        for step in workflow["jobs"]["qualify"]["steps"]
        if step.get("name") == QUALIFY_STEP
    )


def _argv_node(tree: ast.Module) -> ast.Assign:
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "sys"
            and target.attr == "argv"
            for target in node.targets
        )
    )


def _qualified_test_files(workflow: dict) -> list[str]:
    """Test files and ``-p`` plugin modules the qualification step hands pytest."""
    argv = ast.literal_eval(_argv_node(ast.parse(_qualify_source(workflow))).value)
    files = [arg for arg in argv[1:] if arg.endswith(".py")]
    files += [
        argv[index + 1].replace(".", "/") + ".py"
        for index, arg in enumerate(argv)
        if arg == "-p"
    ]
    return files


def _step_test_imports(workflow: dict) -> set[str]:
    """Files of the ``Tests`` modules the job's own Python steps import."""
    modules = set()
    for step in workflow["jobs"]["qualify"]["steps"]:
        if step.get("shell") != "python":
            continue
        for node in ast.walk(ast.parse(step["run"])):
            if isinstance(node, ast.ImportFrom) and node.module == "Tests":
                modules.update(f"Tests.{alias.name}" for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "Tests."
            ):
                modules.add(node.module)
            elif isinstance(node, ast.Import):
                modules.update(
                    alias.name
                    for alias in node.names
                    if alias.name.startswith("Tests.")
                )
    return {module.replace(".", "/") + ".py" for module in modules}


def test_paths_glob_translation_keeps_github_segment_rules():
    assert _starts_workflow(
        "Tests/Agents/test_hooks_v2_budgets.py", ["Tests/Agents/test_hooks_v2_*.py"]
    )
    assert not _starts_workflow(
        "Tests/Agents/nested/test_hooks_v2_budgets.py",
        ["Tests/Agents/test_hooks_v2_*.py"],
    )
    assert _starts_workflow(
        "tldw_chatbook/Plugins/adapters/codex.py", ["tldw_chatbook/Plugins/**"]
    )
    assert not _starts_workflow(
        "tldw_chatbook/Plugins.py", ["tldw_chatbook/Plugins/**"]
    )
    assert not _starts_workflow(
        "Tests/Agents/test_run_hooks_py", ["Tests/Agents/test_run_hooks.py"]
    )


def test_paths_filter_uses_only_globs_the_guard_understands():
    # ``?``, ``+``, ``[]`` and ``!`` mean something else to GitHub; refuse them
    # rather than let the guard below match them wrongly.
    unsupported = [
        pattern
        for pattern in _paths_filter(_workflow())
        if re.search(r"[?+\[\]!]", pattern)
    ]
    assert unsupported == []


def test_every_qualified_test_file_starts_the_workflow():
    workflow = _workflow()
    files = _qualified_test_files(workflow)
    assert "Tests/Performance/test_app_startup_performance.py" in files
    assert "Tests/Plugins/platform_support.py" in files
    missing_on_disk = [path for path in files if not (ROOT / path).is_file()]
    assert missing_on_disk == []
    patterns = _paths_filter(workflow)
    uncovered = [path for path in files if not _starts_workflow(path, patterns)]
    assert uncovered == [], (
        "these qualified test files change without starting the workflow; "
        "add them to pull_request.paths: " + ", ".join(uncovered)
    )


def test_every_tests_module_the_steps_import_starts_the_workflow():
    workflow = _workflow()
    imported = _step_test_imports(workflow)
    assert "Tests/windows_private_fixture_runner.py" in imported
    assert "Tests/network_guard.py" in imported
    missing_on_disk = sorted(path for path in imported if not (ROOT / path).is_file())
    assert missing_on_disk == []
    patterns = _paths_filter(workflow)
    uncovered = sorted(
        path for path in imported if not _starts_workflow(path, patterns)
    )
    assert uncovered == [], (
        "the job's own steps import these modules, so a change to one can break "
        "a platform leg unseen; add them to pull_request.paths: " + ", ".join(uncovered)
    )


def test_platform_code_behind_listed_tests_starts_the_workflow():
    workflow = _workflow()
    files = _qualified_test_files(workflow)
    patterns = _paths_filter(workflow)
    for test_file, code_paths in _PLATFORM_CODE_BEHIND.items():
        assert test_file in files
        for code_path in code_paths:
            assert (ROOT / code_path).is_file(), code_path
            assert _starts_workflow(code_path, patterns), (test_file, code_path)
    # Negative control on the real filter: the matcher can say no. The
    # workflow's paths comment says why app.py stays out; change both together.
    assert not _starts_workflow("tldw_chatbook/app.py", patterns)


@pytest.mark.asyncio
@private_profile_test
async def test_plugin_workflow_preserves_owned_loopback_and_asyncio(request, tmp_path):
    from tldw_chatbook.config import get_user_data_dir

    workflow = _workflow()
    source = _qualify_source(workflow)
    tree = ast.parse(source)
    argv = _argv_node(tree)
    assert "Tests/Plugins/test_acquisition_diagnostics.py" in ast.literal_eval(
        argv.value
    )
    allowed = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "allowed"
            for target in node.targets
        )
    )
    environment = {name: os.environ[name] for name in allowed if name in os.environ}
    environment["QUALIFICATION_DATA_ROOT"] = str(get_user_data_dir().resolve())
    environment["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    assert environment["TLDW_TEST_CONFIG_ROOT"]
    prefix = "".join(source.splitlines(keepends=True)[: argv.lineno - 1])
    suffix = """
import asyncio
import pytest
from tldw_chatbook.config import get_user_data_dir

asyncio.run(asyncio.sleep(0))
status = pytest.main([
    "Tests/test_network_guard.py::test_loopback_only_mode_covers_connect_connect_ex_and_sendto",
    "-q", "--basetemp=" + TEMP_ROOT,
    "-o", "cache_dir=" + CACHE_ROOT,
])
assert status == 0, status
assert str(get_user_data_dir().resolve()) == os.environ["QUALIFICATION_DATA_ROOT"]
print("WORKFLOW_GUARD_CONTROLS_PASSED")
""".replace("TEMP_ROOT", repr(str(tmp_path / "nested-tmp"))).replace(
        "CACHE_ROOT", repr(str(tmp_path / "nested-cache"))
    )
    child = prefix + textwrap.indent(suffix, "    ")
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-I", "-B", "-c", child],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WORKFLOW_GUARD_CONTROLS_PASSED" in result.stdout
