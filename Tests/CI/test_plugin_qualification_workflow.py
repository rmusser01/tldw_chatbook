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

#: Each of these modules picks its Windows implementation at import time:
#: platform_files loads windows_files when ``os.name == "nt"``.
_NATIVE_FILES = (
    "tldw_chatbook/Utils/platform_files.py",
    "tldw_chatbook/Utils/windows_files.py",
    "tldw_chatbook/Utils/path_validation.py",
)

#: For each listed test outside the plugin and hooks trees, files holding the
#: code behind its platform-specific assertions. Each must start the workflow.
#: TASK-43010: #3711 changed receipt_store.py, made Tool Pack composition
#: succeed on Windows, and the startup test's Windows oracle went red unseen.
#: The receipt store's Windows directory barrier goes through file_durability
#: and platform_files; private_sqlite and run_hooks import platform_files.
_PLATFORM_CODE_BEHIND = {
    "Tests/Performance/test_app_startup_performance.py": (
        "tldw_chatbook/Tool_Packs/receipt_store.py",
        "tldw_chatbook/Utils/file_durability.py",
        *_NATIVE_FILES,
    ),
    "Tests/DB/test_private_sqlite_inventory.py": (
        "tldw_chatbook/DB/private_sqlite.py",
        *_NATIVE_FILES,
    ),
    "Tests/Agents/test_run_hooks.py": (
        "tldw_chatbook/Agents/run_hooks.py",
        *_NATIVE_FILES,
    ),
    # TASK-43170: the two places that kill a hook's process tree, the
    # helper both call to start the system's own taskkill.exe, and the test
    # helper whose unattached engine (trusted_hook_engine) reaches the
    # run_hooks kill. Only the Windows leg runs this file's planted-program
    # cases.
    "Tests/Agents/test_hook_kill_system_taskkill.py": (
        "tldw_chatbook/Utils/windows_system_programs.py",
        "tldw_chatbook/Agents/run_hooks.py",
        "tldw_chatbook/Agents/hooks_v2/command_executor.py",
        "Tests/Agents/hook_test_utils.py",
    ),
}

#: Modules the listed tests import that stay out of the filter on purpose
#: (the workflow's paths comment says why; change both together).
_LEFT_OUT = (
    "tldw_chatbook/app.py",
    "tldw_chatbook/app_service_wiring.py",
    "tldw_chatbook/MCP/permission_store.py",
    "tldw_chatbook/DB/ChaChaNotes_DB.py",
    "tldw_chatbook/Chat/Chat_Functions.py",
)

#: The only pytest options the guard accepts in the job's argv: the ones the
#: job uses, none of which adds a test file or changes which config or
#: conftest files pytest reads. ``-p`` is read separately: its value is a
#: plugin module the guard checks. Every other option is refused in every
#: spelling (``-c``, ``--rootdir=``, ``--confcutdir``, ``--pyargs``, ``-o
#: addopts=...`` can each add a collection path or swap the config), so vet
#: a new one before adding it here.
_ALLOWED_FLAGS = frozenset({"-q", "-ra"})
_ALLOWED_PREFIXES = ("--junitxml=",)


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
        if pattern.startswith("**/", index) and (
            index == 0 or pattern[index - 1] == "/"
        ):
            # A whole-segment ``**/`` also matches zero directories.
            translated.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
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


def _argv_inputs(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split a pytest argv into the files it names and the arguments refused.

    A node id counts as its file. A directory, an option outside the
    allowlist, or anything else that is not a ``.py`` file is refused: the
    guard cannot tell which files it would make pytest read.
    """
    files: list[str] = []
    refused: list[str] = []
    args = iter(argv[1:])
    for arg in args:
        if arg == "-p":
            plugin = next(args, "")
        elif arg.startswith("-p") and not arg.startswith("--"):
            plugin = arg[2:]  # pytest also takes ``-pNAME``
        elif arg in _ALLOWED_FLAGS or arg.startswith(_ALLOWED_PREFIXES):
            continue
        elif arg.startswith("-"):
            refused.append(arg)
            continue
        else:
            path = arg.split("::", 1)[0]
            if path.endswith(".py"):
                files.append(path)
            else:
                refused.append(arg)
            continue
        if not plugin.startswith("no:"):
            files.append(plugin.replace(".", "/") + ".py")
    return files, refused


def _qualify_argv(workflow: dict) -> list[str]:
    return ast.literal_eval(_argv_node(ast.parse(_qualify_source(workflow))).value)


def _qualified_test_files(workflow: dict) -> list[str]:
    """Test files and ``-p`` plugin modules the qualification step hands pytest."""
    return _argv_inputs(_qualify_argv(workflow))[0]


def _conftest_chain(test_files: list[str]) -> set[str]:
    """``conftest.py`` files pytest loads for these tests, up to the root."""
    found = set()
    for test_file in test_files:
        directory = (ROOT / test_file).parent
        while True:
            if (directory / "conftest.py").is_file():
                found.add((directory / "conftest.py").relative_to(ROOT).as_posix())
            if directory == ROOT or ROOT not in directory.parents:
                break
            directory = directory.parent
    return found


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


def _allowed_environment(tree: ast.Module) -> tuple[str, ...]:
    """The ``allowed`` tuple the qualify step cuts ``os.environ`` down to."""
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "allowed"
            for target in node.targets
        )
    )


#: Every non-Python step of the job, whole except ``name`` and ``if``, in
#: order (upload-artifact by ``uses`` alone). These are where a package
#: install would go, and every key on them can change what the install reads
#: (``env: PIP_CONSTRAINT``, ``working-directory``, setup-python's
#: ``with:``). Pinning them whole catches every installer's spelling. If one
#: changes, list the files it installs from or reads in pull_request.paths,
#: then update this tuple.
_NON_PYTHON_STEPS = (
    {"shell": "pwsh", "run": "git config --global core.longpaths true"},
    {"uses": "actions/checkout@v4"},
    {
        "uses": "actions/setup-python@v5",
        "with": {"python-version": "3.12", "cache": "pip"},
    },
    {"run": 'python -m pip install -e ".[dev]"'},
    # Only ``uses``: the artifact list in its ``with:`` runs after the tests
    # and cannot change what the job installs or runs (see _pinned_step).
    {"uses": "actions/upload-artifact@v4"},
)

#: Actions pinned by ``uses`` alone (see _NON_PYTHON_STEPS).
_UPLOAD_ACTION = "actions/upload-artifact@"


def _pinned_step(step: dict) -> dict:
    """The part of a non-Python step _NON_PYTHON_STEPS pins."""
    if str(step.get("uses", "")).startswith(_UPLOAD_ACTION):
        return {"uses": step["uses"]}
    return {key: value for key, value in step.items() if key not in {"name", "if"}}


#: The job's own environment, whole: a ``PIP_*`` or ``UV_*`` variable here
#: would change what the install reads.
_JOB_ENV = {
    "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
    "TLDW_TEST_MODE": "1",
    "HF_HUB_OFFLINE": "1",
    "TLDW_TEST_GC_EVERY": "1",
    "PLUGIN_COLLECTION_ARTIFACT": "plugin-collected-nodes.json",
}

#: Modules the job's ``shell: python`` steps may import. None of them can
#: install a package or start a process on its own; check a new one for
#: that before adding it.
_PYTHON_STEP_IMPORTS = frozenset(
    {
        "Tests",
        "Tests.windows_private_fixture_runner",
        "importlib.metadata",
        "json",
        "keyring",
        "os",
        "pathlib",
        "platform",
        "runpy",
        "sys",
        "tempfile",
        "tldw_chatbook",
        "tldw_chatbook.config",
    }
)

#: Attributes (or from-imported names) that start a process or import or
#: run code by name.
_PROCESS_OR_DYNAMIC_ATTRIBUTE = re.compile(
    r"(system|popen|startfile|fork|forkpty|run_path|run_module|import_module"
    r"|exec([lv]p?e?)?|spawn[lv]p?e?|posix_spawnp?|eval|compile|__import__)\Z"
)

#: Names a step may not use: each reaches code by a computed name.
_DYNAMIC_NAMES = frozenset(
    {"exec", "eval", "compile", "__import__", "getattr", "__builtins__"}
)


def _python_step_problems(name: str, source: str) -> list[str]:
    """Ways a ``shell: python`` step could install packages or run other code.

    This catches the ordinary spellings, not a determined author: a
    ``sys.modules`` lookup, ``importlib.__import__``, an attribute chain into
    a product module, ``entry_points().load()`` or a ``.pth``/``PYTHONPATH``
    write that runs at the next interpreter start all pass. Each would be a
    deliberate, odd edit to this job, visible in review.
    """
    problems = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or "."]
            # ``from os import system`` and ``from runpy import run_module``.
            problems += [
                f"{name}: imports {alias.name} from {node.module}"
                for alias in node.names
                if _PROCESS_OR_DYNAMIC_ATTRIBUTE.match(alias.name)
            ]
        else:
            modules = []
        problems += [
            f"{name}: imports {module}"
            for module in modules
            if module not in _PYTHON_STEP_IMPORTS
        ]
        if isinstance(node, ast.Attribute) and _PROCESS_OR_DYNAMIC_ATTRIBUTE.match(
            node.attr
        ):
            # ``runpy.run_module("pytest")`` is checked below instead.
            if node.attr != "run_module":
                problems.append(f"{name}: uses .{node.attr}")
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_NAMES:
            problems.append(f"{name}: uses {node.id}")
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.upper().startswith("PYTEST_")
        ):
            # PYTEST_ADDOPTS / PYTEST_PLUGINS set after the env is cleared.
            problems.append(f"{name}: names {node.value}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run_module"
            and not (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "pytest"
            )
        ):
            problems.append(f"{name}: runpy.run_module of something other than pytest")
    return problems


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
    # A whole-segment ``**/`` matches zero or more directories, as GitHub's does.
    assert _starts_workflow("a/b.py", ["a/**/b.py"])
    assert _starts_workflow("a/x/y/b.py", ["a/**/b.py"])
    assert not _starts_workflow("ab.py", ["a/**/b.py"])
    assert _starts_workflow("b.py", ["**/b.py"])
    assert _starts_workflow("x/b.py", ["**/b.py"])
    assert not _starts_workflow("xb.py", ["**/b.py"])


def test_paths_filter_uses_only_globs_the_guard_understands():
    # ``?``, ``+``, ``[]``, ``!`` and a backslash escape mean something else to
    # GitHub; refuse them rather than let the guard below match them wrongly.
    unsupported = [
        pattern
        for pattern in _paths_filter(_workflow())
        if re.search(r"[?+\[\]!\\]", pattern)
    ]
    assert unsupported == []


def test_argv_parsing_counts_node_ids_and_refuses_what_it_cannot_check():
    files, refused = _argv_inputs(
        [
            "pytest",
            "Tests/Tool_Packs/test_receipt_store.py::test_x",
            "Tests/Tool_Packs",
            "-p",
            "Tests.Plugins.platform_support",
            "-p",
            "no:cacheprovider",
            "-pTests.Plugins.attached_plugin",
            "-q",
            "-ra",
            "--junitxml=out.xml",
            # Each of these can add a collection path or swap the config.
            "--rootdir=Tests/Plugins",
            "-cTests/other.ini",
            "--config-file=other.ini",
            "--confcutdir=Tests",
            "--pyargs",
            "-o",
            "addopts=Tests/Tool_Packs",
            "--override-ini=addopts=Tests/Tool_Packs",
            # Outside the allowlist too; its separate value is refused as well.
            "-k",
            "windows",
        ]
    )
    assert files == [
        "Tests/Tool_Packs/test_receipt_store.py",
        "Tests/Plugins/platform_support.py",
        "Tests/Plugins/attached_plugin.py",
    ]
    assert refused == [
        "Tests/Tool_Packs",
        "--rootdir=Tests/Plugins",
        "-cTests/other.ini",
        "--config-file=other.ini",
        "--confcutdir=Tests",
        "--pyargs",
        "-o",
        "addopts=Tests/Tool_Packs",
        "--override-ini=addopts=Tests/Tool_Packs",
        "-k",
        "windows",
    ]


def test_qualified_argv_names_only_files_the_guard_can_check():
    refused = _argv_inputs(_qualify_argv(_workflow()))[1]
    assert refused == [], (
        "list test files or node ids in the job's argv, not directories, and use "
        "only the pytest options in _ALLOWED_FLAGS / _ALLOWED_PREFIXES (vet a new "
        "one first: it must not add test files or change which config or "
        "conftest files pytest reads): " + ", ".join(refused)
    )


def test_the_workflow_has_only_the_job_these_guards_check():
    # Every guard here reads jobs.qualify. A second job could install and run
    # anything on any runner with none of them looking.
    jobs = list(_workflow()["jobs"])
    assert jobs == ["qualify"], (
        "the workflow gained a job; extend these guards to it before adding "
        "it: " + ", ".join(jobs)
    )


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


def test_every_conftest_pytest_loads_for_the_listed_tests_starts_the_workflow():
    workflow = _workflow()
    conftests = _conftest_chain(_qualified_test_files(workflow))
    assert "Tests/conftest.py" in conftests
    patterns = _paths_filter(workflow)
    uncovered = sorted(
        path for path in conftests if not _starts_workflow(path, patterns)
    )
    assert uncovered == [], (
        "pytest loads these conftest.py files for the qualified tests; add them "
        "to pull_request.paths: " + ", ".join(uncovered)
    )


def test_python_step_check_refuses_installs_processes_and_dynamic_code():
    clean = "import os, sys\nfrom pathlib import Path\nimport runpy\nrunpy.run_module('pytest')\nsys.executable\n"
    assert _python_step_problems("clean", clean) == []
    for source, problem in (
        ("import subprocess", "imports subprocess"),
        ("import pip", "imports pip"),
        ("from setuptools import setup", "imports setuptools"),
        ("import os\nos.system('micromamba install x')", "uses .system"),
        ("import os\nos.execvp('uvx', ['uvx'])", "uses .execvp"),
        ("import runpy\nrunpy.run_module('pip')", "runpy.run_module of something"),
        ("import runpy\nrunpy.run_path('setup.py')", "uses .run_path"),
        ("__import__('pip')", "uses __import__"),
        ("exec('import pip')", "uses exec"),
        ("from os import system", "imports system from os"),
        ("from os import system as run", "imports system from os"),
        ("from runpy import run_module", "imports run_module from runpy"),
        ("import os\ngetattr(os, 'sys' + 'tem')('x')", "uses getattr"),
        ("__builtins__.exec('import pip')", "uses __builtins__"),
        ("__builtins__.exec('import pip')", "uses .exec"),
        ("__builtins__.__dict__['ex' + 'ec']('x')", "uses __builtins__"),
        ("import os\nos.environ['PYTEST_ADDOPTS'] = 'x'", "names PYTEST_ADDOPTS"),
        ("import os\nos.environ['pytest_plugins'] = 'x'", "names pytest_plugins"),
    ):
        problems = _python_step_problems("probe", source)
        assert any(problem in found for found in problems), (source, problems)


def test_the_job_installs_only_from_pyproject_and_no_step_installs_more():
    workflow = _workflow()
    job = workflow["jobs"]["qualify"]
    steps = job["steps"]
    # pyproject.toml declares the one install and holds the pytest
    # configuration. Any other install would bring files pull_request.paths
    # does not list, so no step may add one, and nothing around the steps
    # (``defaults``, ``env``, ``services``, ``container``) may change them.
    assert sorted(workflow, key=str) == sorted(
        ["name", True, "permissions", "jobs"], key=str
    ), "the workflow gained a top-level key (defaults? env?); extend these guards"
    assert list(job) == ["strategy", "runs-on", "timeout-minutes", "env", "steps"], (
        "the qualify job gained a key (defaults? services? container?); extend "
        "these guards"
    )
    assert job["env"] == _JOB_ENV, (
        "the job's env changed; check what the install and the tests read, "
        "then update _JOB_ENV"
    )
    non_python = [_pinned_step(step) for step in steps if step.get("shell") != "python"]
    assert non_python == list(_NON_PYTHON_STEPS), (
        "a non-Python step changed; list the files it installs from or reads "
        "in pull_request.paths, then update _NON_PYTHON_STEPS"
    )
    extra_keys = [
        f"{step['name']}: {sorted(set(step) - {'name', 'run', 'shell'})}"
        for step in steps
        if step.get("shell") == "python" and set(step) != {"name", "run", "shell"}
    ]
    assert extra_keys == [], (
        "a Python step has a key these guards do not check (env? "
        "working-directory?): " + "; ".join(extra_keys)
    )
    problems = [
        problem
        for step in steps
        if step.get("shell") == "python"
        for problem in _python_step_problems(step["name"], step["run"])
    ]
    assert problems == [], (
        "a Python step could install packages or run other code; check what it "
        "reads and allow it explicitly: " + "; ".join(problems)
    )
    assert _starts_workflow("pyproject.toml", _paths_filter(workflow)), (
        "add pyproject.toml to pull_request.paths: the job installs from it"
    )


def test_no_pytest_environment_variable_reaches_the_qualified_run():
    # PYTEST_ADDOPTS and PYTEST_PLUGINS can add test paths and plugins the
    # argv guard never sees. The qualify step cuts os.environ down to its
    # ``allowed`` tuple, so neither may be named there or in the job.
    workflow = _workflow()
    job = workflow["jobs"]["qualify"]
    names = set(workflow.get("env") or {}) | set(job.get("env") or {})
    for step in job["steps"]:
        names |= set(step.get("env") or {})
    names |= set(_allowed_environment(ast.parse(_qualify_source(workflow))))
    assert sorted(name for name in names if name.upper().startswith("PYTEST_")) == []


def test_platform_code_behind_listed_tests_starts_the_workflow():
    workflow = _workflow()
    files = _qualified_test_files(workflow)
    patterns = _paths_filter(workflow)
    assert sorted(set(_PLATFORM_CODE_BEHIND) - set(files)) == []
    pinned = sorted(
        {path for paths in _PLATFORM_CODE_BEHIND.values() for path in paths}
    )
    assert [path for path in pinned if not (ROOT / path).is_file()] == []
    uncovered = [path for path in pinned if not _starts_workflow(path, patterns)]
    assert uncovered == [], (
        "the code behind the listed tests' platform assertions changes without "
        "starting the workflow; add it to pull_request.paths: " + ", ".join(uncovered)
    )


def test_modules_left_out_on_purpose_do_not_start_the_workflow():
    # Negative control on the real filter: the matcher can say no, and the
    # filter stays narrow.
    patterns = _paths_filter(_workflow())
    assert [path for path in _LEFT_OUT if not (ROOT / path).is_file()] == []
    started = [path for path in _LEFT_OUT if _starts_workflow(path, patterns)]
    assert started == [], (
        "these shared modules would start the three-OS job on most PRs; the "
        "workflow's paths comment says why they stay out: " + ", ".join(started)
    )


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
    allowed = _allowed_environment(tree)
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
