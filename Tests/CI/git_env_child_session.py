"""The child session for test_git_repository_env_isolation.py (TASK-45912).

Not named ``test_*``, so only that test collects it, by explicit path, with
git's repository variables pointing at a repository the test protects.
"""

import os
import subprocess


def test_git_commands_use_the_tests_own_repository(tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
         "--allow-empty", "-m", "child"],
        cwd=repo,
        check=True,
    )
    git_dir = subprocess.run(
        ["git", "rev-parse", "--absolute-git-dir"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert os.path.samefile(git_dir, repo / ".git")
