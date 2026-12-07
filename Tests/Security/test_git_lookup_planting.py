"""The app's own ``git`` lookups never choose a program from the current directory.

TASK-43260. On Windows, ``shutil.which("git")`` looks in the current directory
before ``PATH``, and making its answer absolute only gives the planted file's full
path. The app process never changes its current directory, so that directory is
the folder the app was launched from, normally the project an agent works in.

Each test below plants a harmless stand-in (``Tests/windows_program_planting.py``:
a copy of ``whoami.exe`` as ``git.exe``, or a batch text file as ``git.cmd``) in
the current directory, shows that ``shutil.which`` picks it in this very process,
drives one site through its own code, and checks from the processes Windows
actually started that the stand-in never ran. They are skipped elsewhere: that
search order is Windows' own. The resolver's refusals on every system are in
``Tests/Utils/test_path_programs.py``.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from Tests.Chat.test_console_reference_custody import (  # noqa: F401 - fixtures
    _no_host_system_git_config,
    git,
    reference_host,
)
from pathlib import Path
from Tests.windows_program_planting import _same_file, planted_program, windows_only
from tldw_chatbook.Chat import console_references as refs
from tldw_chatbook.Utils.path_programs import find_path_program

pytestmark = [windows_only]

KINDS = pytest.mark.parametrize("kind", ["exe", "cmd"])


def _real_git() -> str | None:
    """Git as the resolver finds it, read before anything is planted."""
    return find_path_program("git")


def _assert_real_git_ran(plant, real_git: str | None) -> None:
    plant.assert_never_ran()
    if real_git is None:
        return  # no Git on this machine: the site refuses, and nothing ran
    real_path = Path(real_git)
    assert any(
        _same_file(start.image, real_path)
        or start.image.lower() == real_git.lower()
        for start in plant.started
    ), plant.started


def _staged_repository(root) -> None:
    git(root, "init", "-q")  # before planting: this helper starts git by bare name
    (root / "tracked.txt").write_text("STAGED-REFERENCE-BODY\n")
    git(root, "add", "tracked.txt")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@KINDS
async def test_console_staged_reference_never_starts_git_from_the_launch_folder(
    reference_host,  # noqa: F811 - shared pytest fixture
    kind,
):
    """A Console send with ``@staged``: ``ReferenceAuthority`` resolves Git.

    The stand-in is planted in the project root, which is also the launch folder
    and the process's current directory, as when the app is started there.
    """
    h = reference_host
    _staged_repository(h.root)
    real_git = _real_git()

    with planted_program("git", h.root, kind=kind) as plant:
        accepted = await h.controller.submit_draft(
            "read @staged", session_id=h.session.id
        )

    assert accepted.accepted
    _assert_real_git_ran(plant, real_git)
    if real_git is not None:
        assert "STAGED-REFERENCE-BODY" in str(h.gateway.payloads)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@KINDS
async def test_git_reference_without_an_executable_never_starts_git_from_the_launch_folder(
    reference_host,  # noqa: F811 - shared pytest fixture
    kind,
):
    """``run_git_reference`` resolves Git itself when it is handed none."""
    h = reference_host
    _staged_repository(h.root)
    real_git = _real_git()

    with planted_program("git", h.root, kind=kind) as plant:
        try:
            diff = refs.run_git_reference("staged", roots=(h.root,), cwd=h.root)
        except RuntimeError:
            diff = None

    _assert_real_git_ran(plant, real_git)
    if real_git is not None:
        assert diff is not None and "STAGED-REFERENCE-BODY" in diff


# ---------------------------------------------------------------------------
# Sites that need a repository built before anything is planted.
# ---------------------------------------------------------------------------


@pytest.fixture
def launch_repository(tmp_path):
    """A one-commit repository that will also be the launch folder."""
    real_git = _real_git()
    if real_git is None:
        pytest.skip(
            "needs Git for Windows on PATH to build the repository the site reads"
        )
    root = tmp_path / "project"
    root.mkdir()

    def run(*args):
        subprocess.run(
            [real_git, "-C", str(root), *args],
            check=True,
            capture_output=True,
            env={
                **os.environ,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@example.invalid",
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@example.invalid",
            },
        )

    run("init", "-q")
    (root / "tracked.txt").write_text("COMMITTED-BODY\n")
    run("add", "tracked.txt")
    run("commit", "-q", "-m", "one")
    return root, real_git


@KINDS
def test_git_tools_repository_preparation_never_starts_git_from_the_launch_folder(
    launch_repository, kind
):
    """The app process prepares a repository with no executable.

    ``local_tool_provider`` does this to name a git tool's path targets
    (``prepare_repository(root, ".")``), and ``code_review_source`` reads review
    history the same way (``_run_git_bytes`` without ``executable``). The
    workspace worker passes its own executable and does not come here.
    """
    from tldw_chatbook.Tools import git_tool_impls

    root, real_git = launch_repository
    with planted_program("git", root, kind=kind) as plant:
        try:
            repo_root = git_tool_impls.prepare_repository(root, ".")
            object_format = git_tool_impls._run_git_bytes(
                ["git", "rev-parse", "--show-object-format"],
                cwd=repo_root,
                immutable_objects=True,
            )
        except git_tool_impls.LocalToolError as failed:
            # Which program ran is the finding; a failure it caused comes second.
            plant.assert_never_ran()
            raise failed

    _assert_real_git_ran(plant, real_git)
    assert repo_root == root.resolve()
    assert object_format.stdout.strip() in (b"sha1", b"sha256")


@KINDS
def test_change_review_workspace_detection_never_starts_git_from_the_launch_folder(
    launch_repository, kind
):
    """Change Review's git modes probe the root with ``detect_git_workspace``."""
    from tldw_chatbook.Workspaces import git_workspace

    root, real_git = launch_repository
    with planted_program("git", root, kind=kind) as plant:
        info = git_workspace.detect_git_workspace(root)

    _assert_real_git_ran(plant, real_git)
    assert isinstance(info, git_workspace.GitWorkspaceInfo), info


@KINDS
def test_change_tracking_shadow_repository_never_starts_git_from_the_launch_folder(
    launch_repository, tmp_path, kind
):
    """``ShadowRepoService()`` resolves Git when built, as the app builds it."""
    from tldw_chatbook.Workspaces.change_tracking import (
        ChangeTrackingError,
        ShadowRepoService,
    )

    root, real_git = launch_repository
    with planted_program("git", root, kind=kind) as plant:
        service = ShadowRepoService(data_dir=tmp_path / "change_review")
        chosen = service._git
        try:
            if service.available:
                service.repo_for_root(root).ensure_initialized()
        except ChangeTrackingError as failed:
            plant.assert_never_ran()  # which program ran is the finding
            raise failed

    _assert_real_git_ran(plant, real_git)
    assert chosen is None or not plant.is_the_plant(chosen), chosen


@pytest.mark.asyncio
@KINDS
async def test_file_notes_repository_discovery_never_starts_git_from_the_launch_folder(
    launch_repository, kind
):
    """The app builds ``FileNotesGitService(owner)`` at start, then discovers a root.

    Built here inside the planted folder with no executable, as
    ``build_file_notes_session_owner`` builds it; ``discover`` is what opening a
    File Notes root in the Library runs.
    """
    from tldw_chatbook.Notes.file_notes_git_service import FileNotesGitService
    from tldw_chatbook.Notes.file_notes_session_owner import FileNotesSessionOwner

    root, real_git = launch_repository
    owner = FileNotesSessionOwner()
    binding = owner.select_root(root)
    with planted_program("git", root, kind=kind) as plant:
        service = FileNotesGitService(owner)
        try:
            chosen = service._git_executable
            result = await service.discover(binding)
        finally:
            await service.shutdown()

    _assert_real_git_ran(plant, real_git)
    assert chosen is None or not plant.is_the_plant(chosen), chosen
    assert result.state == "ready", result
