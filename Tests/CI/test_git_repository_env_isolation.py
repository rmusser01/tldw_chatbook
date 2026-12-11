"""A test session cannot reach a repository through inherited git variables.

TASK-45912: on 2026-12-11 a ``git bisect run`` started from a linked worktree
ran a test file whose ``git init -q <tmp>`` honoured the exported GIT_DIR over
its path. Git wrote ``core.bare = true`` into the shared .git/config and every
checkout of the repository stopped working. Tests/conftest.py now drops git's
repository variables at import. Here a child pytest session starts with them
pointing at a throwaway repository under tmp_path, runs ``git init`` and
``git commit``, and the throwaway repository's config must be unchanged.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_CHILD = Path(__file__).with_name("git_env_child_session.py")


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    )


def _protected_worktree(root: Path) -> tuple[Path, dict[str, str]]:
    """A repository with a linked worktree, and the variables bisect exports there."""
    main = root / "main"
    main.mkdir(parents=True)
    _git("init", "-q", cwd=main)
    _git("commit", "-q", "--allow-empty", "-m", "base", cwd=main)
    _git("worktree", "add", "-q", str(root / "linked"), cwd=main)
    git_dir = main / ".git" / "worktrees" / "linked"
    variables = {
        "GIT_DIR": str(git_dir),
        "GIT_WORK_TREE": str(root / "linked"),
        "GIT_INDEX_FILE": str(git_dir / "index"),
        "GIT_COMMON_DIR": str(main / ".git"),
        "GIT_OBJECT_DIRECTORY": str(main / ".git" / "objects"),
        "GIT_PREFIX": "",
    }
    return main / ".git" / "config", variables


def test_an_inherited_git_dir_rewrites_its_repository_without_the_conftest(
    tmp_path: Path,
) -> None:
    """The hazard is real: the next test's setup would otherwise prove nothing."""
    config, variables = _protected_worktree(tmp_path)
    before = config.read_bytes()
    subprocess.run(
        ["git", "init", "-q", str(tmp_path / "elsewhere")],
        env={**os.environ, **variables},
        check=True,
    )
    # GIT_DIR alone writes `bare = true` (the incident); with GIT_WORK_TREE
    # too, git writes `worktree = <linked>` into the shared config instead.
    assert config.read_bytes() != before


@pytest.mark.parametrize("workers", [None, "2"], ids=["no-xdist", "xdist"])
def test_a_session_with_inherited_git_variables_leaves_their_repository_alone(
    tmp_path: Path, workers: str | None
) -> None:
    if workers is not None:
        pytest.importorskip("xdist")  # the PR fast lane installs no xdist
    config, variables = _protected_worktree(tmp_path / "protected")
    before = config.read_bytes()
    env = {**os.environ, **variables, "TMPDIR": str(tmp_path)}
    # A fresh session, as from a shell: it owns its own sandbox root.
    for name in ("TLDW_TEST_CONFIG_ROOT", "TLDW_TEST_CONFIG_ROOT_OWNER"):
        env.pop(name, None)
    for name in [n for n in env if n.startswith("PYTEST_")]:
        env.pop(name)
    # A fresh env= drops the conftest's pins: give the child the null keyring
    # and a private HOME, after the pops (Tests/test_keyring_isolation.py G1).
    home = tmp_path / "home"
    home.mkdir()
    env["HOME"] = str(home)
    env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    mode = ["-p", "no:xdist"] if workers is None else ["-n", workers]
    finished = subprocess.run(
        [
            sys.executable, "-m", "pytest", str(_CHILD), *mode, "-q",
            "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'child'}",
        ],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert config.read_bytes() == before, "the child session rewrote the repository"
    assert finished.returncode == 0, finished.stdout[-4000:] + finished.stderr[-4000:]
    assert "1 passed" in finished.stdout
