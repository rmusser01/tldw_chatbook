"""Two processes that start together on a new profile both get in (TASK-66273).

The first process on a new profile creates the recovery control folder in a
dozen durable steps. Every test here stops that creation somewhere and lets a
second one arrive. The rival runs in a thread: ``admission_authority`` has no
in-process lock, so it meets the same files a second process would.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import (
    admission,
    bootstrap,
    control_records,
    native_files,
)
from tldw_chatbook.Utils.platform_files import fcntl

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return _profile(tmp_path / "home")


def _selector(root: Path) -> Path:
    return root.parent / "config.toml"


def _pause_every_barrier(monkeypatch: pytest.MonkeyPatch, pause) -> None:
    """Call ``pause`` before each directory barrier of a creation.

    Creation flushes the parent after every name it adds or retires, so each
    durable state is stopped at once.
    """
    for module in (control_records, admission, native_files):
        real = module.flush_directory

        def paused(fd, *args, _real=real, **kwargs):
            pause()
            return _real(fd, *args, **kwargs)

        monkeypatch.setattr(module, "flush_directory", paused)


def _profile(home: Path) -> Path:
    """A new home and the control folder two missing levels below it."""
    home.mkdir()
    return home / "tldw_cli" / "recovery-bootstrap"


def _barriers(root: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    seen = []
    with monkeypatch.context() as patch:
        _pause_every_barrier(patch, lambda: seen.append(1))
        control_records.admission_authority(root)
    return len(seen)


def test_a_second_start_waits_out_every_step_of_the_first_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _barriers(_profile(tmp_path / "count"), monkeypatch)
    assert steps > 10  # Otherwise this would pass without stopping anything.
    refused = []
    for step in range(steps):
        root = _profile(tmp_path / str(step))
        stopped, resume = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        count = 0

        def pause() -> None:
            nonlocal count
            if threading.current_thread() is not rival:
                return
            if count == step:
                stopped.set()
                resume.wait(10)
            count += 1

        def create() -> None:
            try:
                control_records.admission_authority(root)
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        def looked(seconds: float) -> None:
            resume.set()  # The second start has met the half-made folder.
            time.sleep(seconds)

        with monkeypatch.context() as patch:
            _pause_every_barrier(patch, pause)
            patch.setattr(
                bootstrap,
                "time",
                SimpleNamespace(monotonic=time.monotonic, sleep=looked),
            )
            rival = threading.Thread(target=create)
            rival.start()
            assert stopped.wait(10), step
            # Only for the steps at which the first creation holds a lock.
            fallback = threading.Timer(0.5, resume.set)
            fallback.start()
            try:
                allowed = bootstrap.startup_permission(_selector(root), root)
                control_records.admission_authority(root)
            except Exception as error:  # noqa: BLE001 - reported below
                refused.append((step, "second", repr(error)))
            else:
                if not allowed[0]:
                    refused.append((step, "second", allowed[1]))
            fallback.cancel()
            resume.set()
            rival.join(20)
        refused.extend((step, "first", repr(error)) for error in errors)
        assert not list(tmp_path.joinpath(str(step)).rglob("*.pending")), step
        assert bootstrap.startup_permission(_selector(root), root)[0], step
    assert refused == []


def test_a_folder_settled_after_the_check_leaves_no_intent_behind(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leftover intent refused every later start of the profile."""
    real = admission.Admission._write_new_record
    rivals = []

    def rival_first(parent, name, data, **options):
        if name == control_records._DIRECTORY_CREATION_INTENT and not rivals:
            rivals.append(name)
            control_records.admission_authority(root)
        return real(parent, name, data, **options)

    monkeypatch.setattr(
        admission.Admission, "_write_new_record", staticmethod(rival_first)
    )
    control_records.admission_authority(root)
    assert rivals
    assert not list(root.parent.parent.rglob("*.pending"))
    control_records.admission_authority(root)


def test_a_folder_that_appears_during_the_check_is_not_used_yet(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its creation is still open, so nothing may be written into it."""
    monkeypatch.setattr(bootstrap, "CREATION_WAIT_SECONDS", 0.05)
    root.parent.mkdir(mode=0o700)
    real = control_records._require_settled_ancestry

    def rival_starts_after_the_walk(path):
        real(path)
        if path == root and not root.exists():
            (root.parent / control_records._DIRECTORY_CREATION_INTENT).touch(0o600)
            root.mkdir(mode=0o700)

    monkeypatch.setattr(
        control_records, "_require_settled_ancestry", rival_starts_after_the_walk
    )
    with pytest.raises(
        bootstrap.RecoveryRequired, match="bootstrap_creation_unsettled"
    ):
        control_records.admission_authority(root)
    assert os.listdir(root) == []


def test_a_creation_that_finished_right_after_the_refused_look_counts(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control_records.admission_authority(root)
    real = bootstrap._registry
    looks = []

    def first_look_too_early(*args, **options):
        looks.append(args)
        if len(looks) == 1:
            raise ValueError("registry_pending")
        return real(*args, **options)

    monkeypatch.setattr(bootstrap, "_registry", first_look_too_early)
    assert bootstrap.startup_permission(_selector(root), root)[0]


@pytest.mark.parametrize("left", ["intent", "marker", "empty-registry"])
def test_an_abandoned_creation_still_refuses_and_keeps_its_evidence(
    root: Path, monkeypatch: pytest.MonkeyPatch, left: str
) -> None:
    monkeypatch.setattr(bootstrap, "CREATION_WAIT_SECONDS", 0.05)
    root.mkdir(mode=0o700, parents=True)
    if left == "intent":
        evidence = root.parent / control_records._DIRECTORY_CREATION_INTENT
        evidence.touch(mode=0o600)
        reason = "bootstrap_creation_unsettled"
    else:
        reason = "recovery_scope_uncertain"
        evidence = root / "unbound-owner"
        evidence.touch(mode=0o600)
        if left == "empty-registry":
            admission.Admission(root / "admission")
    before = sorted(str(path) for path in root.parent.rglob("*"))
    with pytest.raises(bootstrap.RecoveryRequired, match=reason):
        control_records.admission_authority(root)
    created = {str(root / "ancestry-settled.json")}
    assert set(before) <= {str(path) for path in root.parent.rglob("*")}
    assert {str(path) for path in root.parent.rglob("*")} - set(before) <= created

    # One wait is enough: this process does not wait for that creation again.
    monkeypatch.setattr(bootstrap, "CREATION_WAIT_SECONDS", 60.0)
    started = time.monotonic()
    with pytest.raises(bootstrap.RecoveryRequired, match=reason):
        control_records.admission_authority(root)
    assert time.monotonic() - started < 30.0


def test_the_registry_is_looked_at_under_its_lock(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to replace a file another process has open.

    Without the lock the look could make the first registration fail and leave
    ``registry.pending.json`` behind, which refuses every later start.
    """
    control_records.admission_authority(root)
    real = bootstrap._read
    looks = []

    def read(parent, name, *args, **options):
        looks.append(name)
        writer = os.open("registry.lock", os.O_RDWR, dir_fd=parent)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(writer)
        return real(parent, name, *args, **options)

    monkeypatch.setattr(bootstrap, "_read", read)
    assert bootstrap._half_created(root) is False
    assert looks == ["registry.json"]


_DAMAGED_REGISTRIES = {
    "cut-off": "{",
    "entries-not-a-table": '{"version": 1, "entries": []}',
    "too-deep": "[" * 200_000,
}


@pytest.mark.parametrize(
    "damage", [*_DAMAGED_REGISTRIES, "interrupted-registration", "marker"]
)
def test_a_settled_profile_that_refuses_does_not_wait(root: Path, damage: str) -> None:
    """Damage that no first creation leaves behind is refused at once."""
    control_records.admission_authority(root)
    if damage in _DAMAGED_REGISTRIES:
        (root / "admission" / "registry.json").write_text(
            _DAMAGED_REGISTRIES[damage], encoding="utf-8"
        )
    elif damage == "interrupted-registration":
        (root / "admission" / "registry.pending.json").touch(mode=0o600)
    else:
        (root / "unbound-owner").unlink()
    started = time.monotonic()
    assert bootstrap.startup_permission(_selector(root), root) == (
        False,
        "recovery_scope_uncertain",
    )
    with pytest.raises(bootstrap.RecoveryRequired, match="recovery_scope_uncertain"):
        control_records.admission_authority(root)
    assert time.monotonic() - started < bootstrap.CREATION_WAIT_SECONDS / 2


def test_real_processes_that_start_together_on_a_new_profile_all_start(
    tmp_path: Path,
) -> None:
    """``admit_startup`` is what the app runs before its first other import."""
    home = tmp_path / "home"
    home.mkdir()
    go = tmp_path / "go"
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("TLDW_", "XDG_"))
    } | {"HOME": str(home), "USERPROFILE": str(home), "PYTHONPATH": str(_REPO_ROOT)}
    code = (
        "import os, sys, time\n"
        "from tldw_chatbook.Backup_Recovery.storage_admission import admit_startup\n"
        "print('ready', flush=True)\n"
        f"while not os.path.exists({str(go)!r}): time.sleep(0.001)\n"
        "admit_startup()\n"
    )
    starts = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=_REPO_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    try:
        for start in starts:
            assert start.stdout.readline() == "ready\n", start.stderr.read()
        go.touch()
        outcomes = [start.communicate(timeout=60)[1] for start in starts]
    finally:
        for start in starts:
            start.kill()
            start.communicate()  # reap it and close its pipes
    assert [start.returncode for start in starts] == [0, 0, 0], outcomes
