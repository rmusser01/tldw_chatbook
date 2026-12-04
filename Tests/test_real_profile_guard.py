"""TASK-33665: test runs can never write the real user's tldw profile.

The mechanism tests point the guard at a temporary stand-in for the real profile
(``_roots`` is patched), so a broken guard writes into ``tmp_path``, never into
the owner's home. Each test that trips the guard on purpose takes its recorded
refusals before returning. The ``fake_profile`` teardown drops only refusals
about the stand-in and fails the test on any other refusal.
"""

from __future__ import annotations

import ast
import importlib
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from Tests import real_profile_guard as guard

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER_STATE = '[sidebar]\nsearch_query = "owner"\n'


def _about(root: Path, refusal: str) -> bool:
    return f"{root}{os.sep}" in refusal or f"{root}'" in refusal


def _private_dirs(base: Path, *parts: str) -> Path:
    """Create ``base/parts...`` one level at a time, each directory at 0o700.

    TASK-42654: ``mkdir(parents=True, mode=...)`` gives the mode to the leaf
    only, so under umask 0002 (Ubuntu's default) the parents came out 0775 and
    the app's private-path walk refused them (``shared_writable_parent``).
    """
    path = base
    for part in parts:
        path = path / part
        path.mkdir(mode=0o700, exist_ok=True)
    return path


def _fake_profile_dirs(tmp_path: Path) -> Path:
    """The stand-in profile root and its ``sub/``, every level private."""
    root = _private_dirs(tmp_path, "home", ".config", "tldw_cli")
    _private_dirs(root, "sub")
    return root


def _session_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """The xdist child session's project (with ``ui/``) and its config sandbox."""
    child = _private_dirs(tmp_path, "child")
    _private_dirs(child, "ui")
    return child, _private_dirs(tmp_path, "sandbox")


@pytest.fixture
def fake_profile(tmp_path, monkeypatch):
    """Point the guard at a temporary stand-in for ``~/.config/tldw_cli``.

    The stand-in holds ``existing.txt``, ``ui_state.toml`` and ``sub/``. At
    teardown it drops the refusals about itself and fails the test on any
    other refusal.

    Args:
        tmp_path: The test's temporary directory, which holds the stand-in.
        monkeypatch: Restores the guard's real roots after the test.

    Yields:
        The stand-in profile root, the only path the guard protects meanwhile.
    """
    root = _fake_profile_dirs(tmp_path)
    (root / "existing.txt").write_text("keep")
    (root / "ui_state.toml").write_text(OWNER_STATE)
    monkeypatch.setattr(guard, "_roots", (guard._norm(str(root)),))
    yield root
    others = [r for r in guard.take_violations() if not _about(root, r)]
    if others:
        pytest.fail(
            "refusals outside the stand-in profile:\n" + "\n".join(others),
            pytrace=False,
        )


def _take_about(root: Path) -> list[str]:
    taken = guard.take_violations()
    assert taken and all(_about(root, r) for r in taken), taken
    return taken


def test_the_guard_protects_the_real_homes_profile_dirs_not_home_env():
    real_home = guard._real_home()
    roots = guard.protected_roots()
    assert guard._norm(str(real_home / ".config" / "tldw_cli")) in roots
    assert guard._norm(str(real_home / ".local" / "share" / "tldw_cli")) in roots
    # The suite's HOME is a sandbox; the guard must not follow it.
    assert not os.environ["HOME"].startswith(str(real_home / ".config"))
    assert guard._roots, "the root conftest installs the guard before any test"


def test_the_real_home_is_exported_so_workers_and_children_inherit_it(
    monkeypatch, tmp_path
):
    # The first process exported it before the conftest sandboxed HOME.
    assert os.environ[guard.REAL_HOME_ENV] == str(guard._real_home())
    # A worker or child whose HOME is a sandbox reads the inherited value
    # first, so it never protects its own sandbox instead of the real home.
    monkeypatch.setenv(guard.REAL_HOME_ENV, str(tmp_path))
    assert guard._real_home() == tmp_path


def test_child_snapshot_retains_real_profile_aliases_without_metadata_reads(
    monkeypatch, tmp_path
):
    home = tmp_path / "real-home"
    (home / ".config").mkdir(parents=True)
    target = tmp_path / "profile-target"
    target.mkdir()
    (home / ".config/tldw_cli").symlink_to(target, target_is_directory=True)
    monkeypatch.setenv(guard.REAL_HOME_ENV, str(home))
    expected = guard.protected_roots()
    child_env = guard.child_environment()
    assert guard._norm(str(target)) in expected

    with monkeypatch.context() as contained:
        for name, value in child_env.items():
            contained.setenv(name, value)
        contained.setattr(
            os.path,
            "realpath",
            lambda *_args, **_kwargs: pytest.fail("child probed profile metadata"),
        )
        assert guard.protected_roots() == expected
        assert guard.resolved_real_home() == home
        assert guard.child_environment() == child_env


@pytest.mark.parametrize(
    "snapshot",
    [
        "not-json",
        "[]",
        "{}",
        '{"home":"relative","roots":[]}',
        '{"home":"/tmp","roots":[]}',
        '{"home":"/tmp","roots":["relative"]}',
        '{"home":"/tmp","roots":["/unrelated"]}',
    ],
)
def test_invalid_child_snapshot_fails_without_profile_metadata_fallback(
    monkeypatch, snapshot
):
    with monkeypatch.context() as contained:
        contained.setenv(guard.PROFILE_SNAPSHOT_ENV, snapshot)
        contained.setattr(
            os.path,
            "realpath",
            lambda *_args, **_kwargs: pytest.fail("invalid snapshot probed metadata"),
        )
        with pytest.raises(ValueError, match="invalid real-profile guard snapshot"):
            guard.protected_roots()


def test_child_snapshot_installs_the_real_write_guard(monkeypatch, tmp_path):
    home = tmp_path / "real-home"
    profile = home / ".config/tldw_cli"
    profile.parent.mkdir(parents=True)
    physical_profile = tmp_path / "physical-profile"
    physical_profile.mkdir()
    profile.symlink_to(physical_profile, target_is_directory=True)
    target = profile / "ui_state.toml"
    target.write_text(OWNER_STATE)
    monkeypatch.setenv(guard.REAL_HOME_ENV, str(home))
    environment = {**os.environ, **guard.child_environment()}
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from pathlib import Path
from Tests import real_profile_guard as guard

original_realpath = os.path.realpath

def forbidden_metadata(*args, **kwargs):
    raise AssertionError("guard installation probed real-profile metadata")

os.path.realpath = forbidden_metadata
try:
    guard.install()
    assert guard._roots == guard.protected_roots()
    assert guard.resolved_real_home() == Path(os.environ[guard.REAL_HOME_ENV])
finally:
    os.path.realpath = original_realpath

for raw_target in sys.argv[1:]:
    target = Path(raw_target)
    try:
        target.write_text("overwritten")
    except guard.RealProfileWriteError:
        assert guard.take_violations()
    else:
        raise AssertionError("snapshot disabled the real profile write guard")
""",
            str(target),
            str(physical_profile / "ui_state.toml"),
        ],
        cwd=REPO_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert target.read_text() == OWNER_STATE


def _dir_fd(call):
    def run(root):
        fd = os.open(root, os.O_RDONLY)
        try:
            call(fd)
        finally:
            os.close(fd)

    return run


def _skip_without(name):
    return pytest.mark.skipif(not hasattr(os, name), reason=f"no os.{name} here")


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(lambda r: (r / "ui_state.toml").write_text("x"), id="write_text"),
        pytest.param(lambda r: open(r / "existing.txt", "a").close(), id="append"),
        pytest.param(
            lambda r: os.open(r / "new.bin", os.O_CREAT | os.O_WRONLY), id="os.open"
        ),
        pytest.param(lambda r: os.mkdir(r / "dir"), id="mkdir"),
        pytest.param(lambda r: os.remove(r / "existing.txt"), id="remove"),
        pytest.param(
            lambda r: os.replace(r / "existing.txt", r / "moved.txt"), id="replace"
        ),
        pytest.param(lambda r: shutil.rmtree(r), id="rmtree"),
        pytest.param(
            lambda r: sqlite3.connect(r / "library_collections.db"), id="sqlite"
        ),
        pytest.param(
            lambda r: sqlite3.connect(f"file:{r / 'x.db'}?mode=rwc", uri=True),
            id="sqlite-uri",
        ),
        pytest.param(
            lambda r: sqlite3.connect(
                f"file://localhost{r / 'x.db'}?mode=rwc", uri=True
            ),
            id="sqlite-uri-localhost",
        ),
        pytest.param(
            lambda r: sqlite3.connect(
                "file:" + str(r / "x.db").replace("tldw_cli", "tldw%5Fcli"), uri=True
            ),
            id="sqlite-uri-percent-encoded",
        ),
        # M1: metadata writes.
        pytest.param(lambda r: os.chmod(r / "existing.txt", 0o600), id="chmod"),
        pytest.param(lambda r: os.utime(r / "existing.txt"), id="utime"),
        pytest.param(
            lambda r: os.chown(r / "existing.txt", os.getuid(), -1),
            id="chown",
            marks=_skip_without("chown"),
        ),
        pytest.param(
            lambda r: os.chflags(r / "existing.txt", 0),
            id="chflags",
            marks=_skip_without("chflags"),
        ),
        pytest.param(
            lambda r: os.setxattr(r / "existing.txt", "user.tldw", b"1"),
            id="setxattr",
            marks=_skip_without("setxattr"),
        ),
        pytest.param(
            lambda r: os.removexattr(r / "existing.txt", "user.tldw"),
            id="removexattr",
            marks=_skip_without("removexattr"),
        ),
        # C1: writes relative to a directory fd carry only the leaf name.
        pytest.param(_dir_fd(lambda fd: os.mkdir("dir", dir_fd=fd)), id="mkdir-dirfd"),
        pytest.param(
            _dir_fd(lambda fd: os.remove("existing.txt", dir_fd=fd)), id="remove-dirfd"
        ),
        pytest.param(_dir_fd(lambda fd: os.rmdir("sub", dir_fd=fd)), id="rmdir-dirfd"),
        pytest.param(
            _dir_fd(
                lambda fd: os.replace(
                    "existing.txt", "moved.txt", src_dir_fd=fd, dst_dir_fd=fd
                )
            ),
            id="replace-dirfd",
        ),
        pytest.param(
            _dir_fd(
                lambda fd: os.link(
                    "existing.txt", "linked.txt", src_dir_fd=fd, dst_dir_fd=fd
                )
            ),
            id="link-dirfd",
        ),
        pytest.param(
            _dir_fd(lambda fd: os.symlink("existing.txt", "lnk", dir_fd=fd)),
            id="symlink-dirfd",
        ),
        pytest.param(
            _dir_fd(lambda fd: os.chmod("existing.txt", 0o600, dir_fd=fd)),
            id="chmod-dirfd",
        ),
        pytest.param(
            _dir_fd(lambda fd: os.utime("existing.txt", dir_fd=fd)), id="utime-dirfd"
        ),
        pytest.param(
            _dir_fd(lambda fd: shutil.rmtree("sub", dir_fd=fd)), id="rmtree-dirfd"
        ),
    ],
)
def test_every_write_kind_into_the_profile_is_refused_and_recorded(fake_profile, write):
    with pytest.raises(guard.RealProfileWriteError):
        write(fake_profile)
    assert (fake_profile / "existing.txt").read_text() == "keep"
    assert (fake_profile / "sub").is_dir()
    assert sorted(p.name for p in fake_profile.iterdir()) == [
        "existing.txt",
        "sub",
        "ui_state.toml",
    ]
    assert len(_take_about(fake_profile)) == 1


@pytest.mark.parametrize(
    "destroy",
    [
        pytest.param(lambda a, tmp: shutil.rmtree(a), id="rmtree"),
        pytest.param(lambda a, tmp: os.rename(a, tmp / "moved"), id="rename-src"),
        pytest.param(lambda a, tmp: shutil.move(a, tmp / "moved"), id="move-src"),
        pytest.param(lambda a, tmp: os.rmdir(a), id="rmdir"),
        pytest.param(lambda a, tmp: os.remove(a), id="remove"),
    ],
)
def test_destroying_a_directory_that_holds_the_profile_is_refused(
    fake_profile, tmp_path, destroy
):
    # M2: shutil.rmtree(~/.config) must not get past the guard.
    ancestor = fake_profile.parent
    with pytest.raises(guard.RealProfileWriteError):
        destroy(ancestor, tmp_path)
    assert (fake_profile / "existing.txt").read_text() == "keep"
    taken = guard.take_violations()
    assert len(taken) == 1 and f"'{ancestor}'" in taken[0]


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(
            lambda link, tmp: (link / "ui_state.toml").write_text("x"), id="write"
        ),
        pytest.param(lambda link, tmp: os.mkdir(link / "new_dir"), id="mkdir-into"),
        pytest.param(
            lambda link, tmp: os.rename(tmp / "loose.txt", link / "loose.txt"),
            id="rename-destination",
        ),
        pytest.param(
            lambda link, tmp: shutil.rmtree(link / "sub"), id="rmtree-contents"
        ),
        pytest.param(
            lambda link, tmp: os.remove(link / "existing.txt"), id="remove-inside"
        ),
    ],
)
def test_writes_through_a_symlink_into_the_profile_are_refused(
    fake_profile, tmp_path, write
):
    # M3: the abspath is outside the profile; only the realpath is inside.
    link = tmp_path / "innocent"
    link.symlink_to(fake_profile)
    (tmp_path / "loose.txt").write_text("loose")
    with pytest.raises(guard.RealProfileWriteError):
        write(link, tmp_path)
    assert (fake_profile / "ui_state.toml").read_text() == OWNER_STATE
    assert sorted(p.name for p in fake_profile.iterdir()) == [
        "existing.txt",
        "sub",
        "ui_state.toml",
    ]
    assert len(_take_about(fake_profile)) == 1


def test_an_outside_symlink_into_the_profile_can_be_removed_or_renamed(
    fake_profile, tmp_path
):
    """Unlink and rename act on the link entry, not on what it points to."""
    file_link = tmp_path / "file_link"
    file_link.symlink_to(fake_profile / "existing.txt")
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(fake_profile)
    os.rename(file_link, tmp_path / "renamed_link")
    shutil.move(tmp_path / "renamed_link", tmp_path / "moved_link")
    os.remove(tmp_path / "moved_link")
    os.replace(dir_link, tmp_path / "dir_link_2")
    os.unlink(tmp_path / "dir_link_2")
    assert guard.take_violations() == []
    assert (fake_profile / "existing.txt").read_text() == "keep"


def test_removing_a_symlink_that_lives_inside_the_profile_is_refused(
    fake_profile, tmp_path, monkeypatch
):
    target = tmp_path / "outside_target.txt"
    target.write_text("t")
    with monkeypatch.context() as unguarded:
        unguarded.setattr(guard, "_roots", ())
        (fake_profile / "inside_link").symlink_to(target)
    with pytest.raises(guard.RealProfileWriteError):
        os.remove(fake_profile / "inside_link")
    with pytest.raises(guard.RealProfileWriteError):
        os.rename(fake_profile / "inside_link", tmp_path / "taken")
    assert (fake_profile / "inside_link").is_symlink()
    assert len(_take_about(fake_profile)) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS is case-insensitive")
def test_a_case_variant_of_the_profile_path_is_refused_on_apfs(fake_profile):
    variant = Path(str(fake_profile).replace("tldw_cli", "TLDW_CLI"))
    with pytest.raises(guard.RealProfileWriteError):
        (variant / "ui_state.toml").write_text("x")
    assert (fake_profile / "ui_state.toml").read_text() == OWNER_STATE
    assert len(guard.take_violations()) == 1


def test_reads_and_writes_elsewhere_are_untouched(fake_profile, tmp_path):
    assert (fake_profile / "existing.txt").read_text() == "keep"
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("ok")
    # Next to the profile, not over it: still allowed.
    (fake_profile.parent / "sibling.txt").write_text("ok")
    os.mkdir(fake_profile.parent / "sibling")
    shutil.rmtree(fake_profile.parent / "sibling")
    sqlite3.connect(tmp_path / "ok.db").close()
    sqlite3.connect(":memory:").close()
    sqlite3.connect("file::memory:?cache=shared", uri=True).close()
    assert guard.take_violations() == []


def test_the_fake_profile_teardown_only_drops_its_own_refusals(tmp_path):
    root = tmp_path / "home" / ".config" / "tldw_cli"
    own = f"open on the real profile path '{root / 'x'}' in thread 'MainThread'"
    whole = f"shutil.rmtree on the real profile path '{root}' in thread 'MainThread'"
    other = "open on the real profile path '/Users/someone/.config/tldw_cli/x'"
    assert [r for r in (own, whole, other) if not _about(root, r)] == [other]


def test_a_late_thread_is_refused_and_still_recorded_when_it_swallows_the_error(
    fake_profile,
):
    def late_writer():
        try:
            (fake_profile / "ui_state.toml").write_text("[sidebar]\n")
        except Exception:  # noqa: BLE001, S110 - production writers log and move on
            pass

    thread = threading.Thread(target=late_writer, name="late-writer-33665")
    thread.start()
    thread.join()
    assert (fake_profile / "ui_state.toml").read_text() == OWNER_STATE
    (refusal,) = _take_about(fake_profile)
    assert "late-writer-33665" in refusal  # M5: which thread wrote


def test_the_incidents_own_dir_fd_writer_cannot_replace_the_profile_file(
    fake_profile, monkeypatch
):
    """C1: ChatScreen's sidebar writer publishes with dir-fd renames.

    It opens its temporary with ``os.open(name, dir_fd=parent)``, whose audit
    event carries only the leaf name, so a stray ``ui_state.toml.tmp`` can
    remain. The replace and the cleanup carry dir fds the guard resolves, so
    the owner's file is never replaced.
    """
    from types import SimpleNamespace as NS

    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    monkeypatch.setenv("TLDW_CONFIG_PATH", str(fake_profile / "config.toml"))
    screen = ChatScreen.__new__(ChatScreen)
    screen._console_rail_first_use_seeds = {}
    screen.ui_state = NS(
        collapsible_states={}, sidebar_search_query="", last_active_section=None
    )
    assert screen._save_sidebar_state() is False  # it swallows the refusal
    assert (fake_profile / "ui_state.toml").read_text() == OWNER_STATE
    assert _take_about(fake_profile)


def test_an_open_relative_to_a_dir_fd_is_invisible_to_the_guard(fake_profile):
    """Documents the known gap: the ``open`` audit event has no dir fd.

    Not restoring the real environment after the session (Tests/conftest.py)
    is what keeps such a writer out of the real profile.
    """
    fd = os.open(fake_profile, os.O_RDONLY)
    try:
        os.close(os.open("stray.tmp", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=fd))
    finally:
        os.close(fd)
    assert (fake_profile / "stray.tmp").exists()
    assert guard.take_violations() == []


def _sandbox_env(monkeypatch, names):
    """Let monkeypatch restore ``names`` however the code under test sets them."""
    for name in names:
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)
    return {name: os.environ.get(name) for name in names}


def test_session_end_leaves_the_environment_in_the_sandbox(monkeypatch, tmp_path):
    """C1(a): late threads must write into the dead sandbox, never the profile."""
    root_conftest = sys.modules["Tests.conftest"]
    names = root_conftest._SANDBOXED_ENV_NAMES
    before = _sandbox_env(monkeypatch, names)
    sandbox = tmp_path / "owned_sandbox"
    sandbox.mkdir()
    monkeypatch.setattr(root_conftest, "_XDIST_WORKER", None)
    monkeypatch.setattr(root_conftest, "_OWNS_BOOTSTRAP_CONFIG_ROOT", True)
    monkeypatch.setattr(root_conftest, "_BOOTSTRAP_CONFIG_ROOT", sandbox)
    # Stand-in "caller" values, so a regression restores these, not real ones.
    monkeypatch.setattr(
        root_conftest, "_PREVIOUS_TEST_ENV", {n: f"/previous/{n}" for n in names}
    )
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=0)
    root_conftest.pytest_sessionfinish(session, 0)
    assert {n: os.environ.get(n) for n in names} == before
    assert not sandbox.exists(), "the owned sandbox is still removed"


def _ui_conftest(monkeypatch):
    _sandbox_env(
        monkeypatch,
        ("HOME", "USERPROFILE", "TLDW_CONFIG_PATH", "TLDW_TEST_CONFIG_ROOT"),
    )
    return importlib.import_module("Tests.UI.conftest")


def _run_ui_bootstrap(monkeypatch, *, real_home, root, home, tempdir):
    """Execute Tests/UI/conftest.py's module code as a run rooted there would.

    Returns the module namespace and the roots it handed to
    ``remove_sandbox_at_exit``, which is recorded instead of run: the real
    one would register an exit removal and signal handlers in this worker.
    """
    _sandbox_env(
        monkeypatch,
        (
            "HOME",
            "USERPROFILE",
            "TLDW_CONFIG_PATH",
            "TLDW_TEST_CONFIG_ROOT",
            "TLDW_TEST_CONFIG_ROOT_OWNER",
        ),
    )
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv(guard.REAL_HOME_ENV, str(real_home))
    monkeypatch.setenv("TLDW_TEST_CONFIG_ROOT", str(root))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tempfile, "tempdir", str(tempdir))
    removals: list[Path] = []
    monkeypatch.setattr(guard, "remove_sandbox_at_exit", removals.append)
    namespace = runpy.run_path(str(REPO_ROOT / "Tests" / "UI" / "conftest.py"))
    return namespace, removals


@pytest.mark.parametrize(
    "case",
    ["home-beside-the-root", "root-is-the-real-home", "root-holds-the-real-home"],
)
def test_the_ui_conftest_bootstrap_moves_home_into_a_sandbox_away_from_the_real_home(
    monkeypatch, tmp_path, case
):
    real_home = tmp_path / "real_home"
    sandbox = tmp_path / "sandbox"
    fresh = tmp_path / "fresh"
    for path in (real_home, sandbox, fresh):
        path.mkdir()
    root, home = {
        # A prefix match took "sandbox_other" for a home inside "sandbox".
        "home-beside-the-root": (sandbox, tmp_path / "sandbox_other"),
        "root-is-the-real-home": (real_home, real_home),
        "root-holds-the-real-home": (tmp_path, real_home),
    }[case]
    namespace, removals = _run_ui_bootstrap(
        monkeypatch, real_home=real_home, root=root, home=home, tempdir=fresh
    )
    used_root = Path(namespace["_BOOTSTRAP_CONFIG_ROOT"]).resolve()
    if case == "home-beside-the-root":
        assert used_root == sandbox
        assert removals == [], "an inherited root is not this process's to remove"
    else:  # never the real home or a directory that holds it
        assert fresh in used_root.parents
        assert namespace["_OWNS_BOOTSTRAP_CONFIG_ROOT"] is True
        # TASK-42145: the fresh root it owns goes at exit, whatever the exit.
        assert removals == [namespace["_BOOTSTRAP_CONFIG_ROOT"]]
        assert os.environ["TLDW_TEST_CONFIG_ROOT"] == str(
            namespace["_BOOTSTRAP_CONFIG_ROOT"]
        )
    assert Path(os.environ["HOME"]).resolve() == used_root / "home"
    assert os.environ["USERPROFILE"] == os.environ["HOME"]


def test_ui_bootstrap_uses_parent_snapshot_without_real_home_metadata(
    monkeypatch, tmp_path
):
    home, sandbox, fresh = (
        tmp_path / name for name in ("real-home", "sandbox", "fresh")
    )
    for path in (home, sandbox, fresh):
        path.mkdir()
    monkeypatch.setenv(guard.REAL_HOME_ENV, str(home))
    for name, value in guard.child_environment().items():
        monkeypatch.setenv(name, value)
    original_resolve = Path.resolve

    def contained_resolve(path, *args, **kwargs):
        if path == home:
            pytest.fail("UI bootstrap probed real-home metadata")
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", contained_resolve)
    namespace, removals = _run_ui_bootstrap(
        monkeypatch, real_home=home, root=sandbox, home=sandbox / "home", tempdir=fresh
    )
    assert namespace["_BOOTSTRAP_CONFIG_ROOT"] == sandbox
    assert removals == []


def test_the_ui_conftest_session_end_keeps_tldw_config_path(monkeypatch, tmp_path):
    ui_conftest = _ui_conftest(monkeypatch)
    sandbox = tmp_path / "ui_sandbox"
    config_path = sandbox / "config" / "config.toml"
    config_path.parent.mkdir(parents=True)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    monkeypatch.setattr(ui_conftest, "_OWNS_BOOTSTRAP_CONFIG_ROOT", True)
    monkeypatch.setattr(ui_conftest, "_BOOTSTRAP_CONFIG_ROOT", sandbox)
    monkeypatch.setattr(ui_conftest, "_BOOTSTRAP_CONFIG_PATH", config_path)
    ui_conftest.pytest_sessionfinish(SimpleNamespace(config=SimpleNamespace()), 0)
    assert os.environ["TLDW_CONFIG_PATH"] == str(config_path)
    assert not sandbox.exists()


def test_the_ui_conftest_session_end_fails_the_run_on_a_refusal(
    fake_profile, monkeypatch, capsys
):
    # M6: a run rooted at Tests/UI still fails on an unclaimed refusal.
    ui_conftest = _ui_conftest(monkeypatch)
    monkeypatch.setattr(ui_conftest, "_OWNS_BOOTSTRAP_CONFIG_ROOT", False)
    with pytest.raises(guard.RealProfileWriteError):
        (fake_profile / "ui_state.toml").write_text("x")
    session = SimpleNamespace(config=SimpleNamespace(), exitstatus=0)
    ui_conftest.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1
    assert str(fake_profile) in capsys.readouterr().out
    assert guard.take_violations() == []


_CHILD_HOOKS = """
import importlib
import inspect

# Register exactly the hooks {module} defines, as a run that loads it would.
_conftest = importlib.import_module({module!r})
globals().update(
    {{
        name: hook
        for name, hook in vars(_conftest).items()
        if name.startswith("pytest_") and inspect.isfunction(hook)
    }}
)
"""

_CHILD_WRITERS = """
import atexit
from pathlib import Path

import pytest

from Tests import real_profile_guard as guard

FAKE = Path({fake!r})
guard._roots = guard._roots + (guard._norm(str(FAKE)),)


@pytest.fixture(scope="session")
def late_session_writer():
    yield
    try:
        (FAKE / "session_end.toml").write_text("late")
    except OSError:
        pass  # production writers log and move on


@atexit.register  # runs before the guard's own exit report (LIFO)
def _after_the_session():
    try:
        (FAKE / "after_exit.toml").write_text("after exit")
    except OSError:
        pass
"""


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(("Tests.conftest",), id="root-conftest-only"),
        pytest.param(("Tests.UI.conftest",), id="ui-rooted"),
        pytest.param(("Tests.conftest", "Tests.UI.conftest"), id="both-conftests"),
    ],
)
def test_an_xdist_workers_session_end_refusal_fails_the_run(
    fake_profile, tmp_path, layout
):
    """I1: a worker's own exit status and stdout are discarded by xdist.

    ``child/conftest.py`` stands for Tests/conftest.py and
    ``child/ui/conftest.py`` for Tests/UI/conftest.py; each registers the real
    module's hooks when the layout loads it. "ui-rooted" is a run with
    ``--confcutdir=Tests/UI``. The refusal must be reported exactly once,
    and a refusal after the session-end check is still reported at exit.
    """
    child, sandbox = _session_dirs(tmp_path)
    (child / "pytest.ini").write_text("[pytest]\n")
    if "Tests.conftest" in layout:
        (child / "conftest.py").write_text(_CHILD_HOOKS.format(module="Tests.conftest"))
    ui_hooks = (
        _CHILD_HOOKS.format(module="Tests.UI.conftest")
        if "Tests.UI.conftest" in layout
        else ""
    )
    (child / "ui" / "conftest.py").write_text(
        ui_hooks + _CHILD_WRITERS.format(fake=str(fake_profile))
    )
    (child / "ui" / "test_late.py").write_text(
        "def test_ok(late_session_writer):\n    pass\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env.pop("TLDW_TEST_CONFIG_ROOT_OWNER", None)
    env["TLDW_TEST_CONFIG_ROOT"] = str(sandbox)
    env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))
    )
    # The path argument makes ui/conftest.py an initial conftest, so the
    # controller (which collects nothing) loads it, as `pytest Tests/UI/...` does.
    # Its own --basetemp keeps it from running pytest's at-exit cleanup of the
    # shared pytest-of-<user> directory, which other sessions fill.
    pytest_args = [
        *("-n", "2", "-p", "no:cacheprovider", "-q"),
        f"--basetemp={tmp_path / 'basetemp'}",
        "ui/test_late.py",
    ]
    # TASK-42654: the session runs under Ubuntu's default umask on every
    # machine, so the conftests' own sandbox directories must be private too.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args],
        cwd=child,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        umask=0o002,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "1 passed" in output, output
    assert "were refused:" in output, output
    assert output.count("session_end.toml' in thread") == 1, output
    assert "refused after the session-end check" in output, output
    assert "after_exit.toml' in thread" in output, output
    assert sorted(p.name for p in fake_profile.iterdir()) == [
        "existing.txt",
        "sub",
        "ui_state.toml",
    ]


def test_the_guard_tests_directories_stay_private_under_a_shared_umask(tmp_path):
    """TASK-42654: under umask 0002 the fixture's and the xdist test's own
    directories must still be private, or the app refuses them before the
    guard is ever exercised. The umask is set around the setup only."""
    previous = os.umask(0o002)
    try:
        root = _fake_profile_dirs(tmp_path)
        child, sandbox = _session_dirs(tmp_path)
    finally:
        os.umask(previous)
    assert root == tmp_path / "home" / ".config" / "tldw_cli"
    assert (child, sandbox) == (tmp_path / "child", tmp_path / "sandbox")
    made = [root.parent.parent, root.parent, root, root / "sub", child, child / "ui"]
    made.append(sandbox)
    shared = {
        str(p.relative_to(tmp_path)): oct(p.stat().st_mode & 0o777)
        for p in made
        if p.stat().st_mode & 0o022
    }
    assert shared == {}


@pytest.mark.bootstrap_profile
def test_the_factory_app_keeps_every_database_in_its_own_user_data_dir():
    from Tests.UI import app_factory

    app = app_factory._build_test_app()
    user_data_dir = app_factory._created_dirs[-1]
    held = {}
    for name, value in vars(app).items():
        if isinstance(value, Path) and name.endswith("_path"):
            held[name] = value
        db_path = vars(value).get("db_path") if hasattr(value, "__dict__") else None
        if isinstance(db_path, (str, Path)) and str(db_path) != ":memory:":
            held[f"{name}.db_path"] = Path(db_path)
    assert "local_library_collections_db.db_path" in held
    assert "_tts_profile_repository_path" in held
    outside = {
        name: path
        for name, path in held.items()
        if user_data_dir not in Path(path).resolve().parents
    }
    assert outside == {}


def test_the_ui_conftest_moves_home_before_any_tldw_import():
    source = Path(__file__).parent.joinpath("UI", "conftest.py").read_text()
    tree = ast.parse(source)
    home_line = next(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript) and getattr(t.slice, "value", None) == "HOME"
            for t in node.targets
        )
    )
    first_tldw_import = min(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and any(
            name in ast.unparse(node) for name in ("tldw_chatbook", "Tests.", "textual")
        )
    )
    assert home_line < first_tldw_import
