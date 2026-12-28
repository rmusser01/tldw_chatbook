"""Source pin lifetime on the pin paths that ship (TASK-45924).

Off Windows, `_pin_sqlite_source` pins through a `pin_source` helper process
(ADR-125). The helper holds the original descriptors. This process holds only
the helper lease and the pin job's storage exclusion, so a pin's lifetime here
is the lease's: nothing in this process allocates or closes a descriptor of the
source. Windows launches no helper and pins in-process, through the descriptor
branch after `_prepare_source_artifacts`.
"""

import os
import subprocess
import sys

import pytest

from Tests.TTS.test_profile_repository_maintenance import _run_private_child

POSIX_HELPER = pytest.mark.skipif(
    os.name == "nt", reason="Windows pins in-process; no pin_source helper there"
)


def _probe(control, names):
    """Ask from another process: "entered", or "blocked" by a refused lock.

    A timeout whose last lock request was granted only says the machine is slow,
    so the child asks again with more time.
    """
    import json

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
from pathlib import Path
from tldw_chatbook.Backup_Recovery.admission import Admission, AdmissionTimeout, fcntl
native, refused, limit = fcntl.flock, False, .15
def flock(fd, mode):
    global refused
    refused = True  # stays so when the call raises
    native(fd, mode)
    refused = False
fcntl.flock = flock
while True:
    try:
        with Admission(Path(sys.argv[1])).maintenance(tuple(json.loads(sys.argv[2])), limit):
            print("entered")
            break
    except AdmissionTimeout:
        if refused:
            print("blocked")
            break
        limit *= 2
""",
            str(control),
            json.dumps(names),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _source(root):
    import sqlite3

    source = root / "source.sqlite"
    db = sqlite3.connect(source)
    db.execute("CREATE TABLE records(value)")
    db.execute("INSERT INTO records VALUES ('kept')")
    db.commit()
    db.close()
    source.chmod(0o600)
    return source


def _pin_jobs():
    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.DB import private_sqlite as private

    return [
        j for j in storage._raw_operations if type(j) is private._SQLiteSourcePinJob
    ]


def _drains():
    import time

    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    pause = storage._begin_local_pause()
    try:
        return pause.drain(time.monotonic() + 0.05)
    finally:
        pause.resume()


def _pin_child(root, mode, cleanup):
    import contextlib
    import time

    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.DB import private_sqlite_process as process

    source = _source(root)
    named = source.stat()
    real_close = process.HelperLease.close
    leases, faked, seen = [], [], {}

    def close(lease):
        # The pin's own cleanup is the first close of its lease. When it comes
        # back uncertain, the helper's exit is unconfirmed: still running, or
        # reaped behind a failed report. Every later close is the real one.
        if cleanup != "certain" and leases and lease is leases[0] and not faked:
            faked.append(lease)
            if cleanup == "reaped":
                real_close(lease)
            raise process.HelperCleanupError()
        real_close(lease)

    process.HelperLease.close = close
    body = ValueError("original body")
    deadline = process.OperationDeadline(time.monotonic() + 30)
    owner = "recovery.files.tts" if mode == "capture" else "tts.profile_backup"

    def pin(reservation):
        # Observed here, asserted after the pin: a failing assertion inside it
        # would become the pin's own error.
        with private._pin_sqlite_source(
            owner,
            source,
            allow_memory=False,
            reservation=reservation,
            deadline=deadline,
        ) as pinned:
            leases.append(pinned.lease)
            seen.update(
                running=pinned.lease._child.poll() is None,
                descriptors=(pinned.parent_fd, pinned.file_fd),
                identity=(pinned.identity.dev, pinned.identity.ino),
                probe=_probe(*group) if mode != "capture" else "blocked",
            )
            if mode == "body":
                raise body

    def pin_and_settle():
        with private._helper_operation(2, deadline) as reservation:
            try:
                pin(reservation)
            except BaseException as error:  # noqa: BLE001 - the outcome is asserted below
                caught = error
            else:
                caught = None
            if not seen:
                raise AssertionError("the pin never came up") from caught
            # A live helper held the original inode; this process held none.
            # Maintenance of the source was excluded while the pin lived (in
            # capture mode this process holds that maintenance itself).
            assert seen == {
                "running": True,
                "descriptors": (-1, -1),
                "identity": (named.st_dev, named.st_ino),
                "probe": "blocked",
            }, seen
            if cleanup == "certain":
                assert caught is (body if mode == "body" else None)
                assert not _pin_jobs()
            else:
                assert type(caught) is process.HelperCleanupError
                assert caught.__cause__ is (body if mode == "body" else None)
                [job] = _pin_jobs()
                assert job.body_error is (body if mode == "body" else None)
                # The job keeps its original lease; it never drops or replaces it.
                assert job.source.lease is leases[0]
                if cleanup == "running":
                    # That helper still holds the original inode.
                    result = private._helper_result(
                        source, leases[0].request("recheck_source", deadline=deadline)
                    )
                    assert (result.main_identity.dev, result.main_identity.ino) == (
                        named.st_dev,
                        named.st_ino,
                    )
                with pytest.raises(
                    RecoveryRequired, match="sqlite_pin_resources_not_retired"
                ):
                    job.retire()
        # The reservation settled every helper, the uncertain one included ...
        assert [lease.cleanup_state for lease in leases] == ["reaped"]
        if cleanup != "certain":
            # ... and the job still does not retire.
            assert _pin_jobs() == [job]
            with pytest.raises(
                RecoveryRequired, match="sqlite_pin_resources_not_retired"
            ):
                job.retire()

    if mode == "capture":
        from Tests.Backup_Recovery.test_core_owners import application_authority
        from tldw_chatbook.Backup_Recovery.admission import AdmissionError

        authority = application_authority(root, source, pytest.MonkeyPatch())
        stage = root / "stage"
        stage.mkdir(mode=0o700)
        names = ("core", "bootstrap.unbound")
        failures = []
        try:
            with (
                contextlib.nullcontext()
                if cleanup == "certain"
                else pytest.raises(
                    AdmissionError, match="capture_resources_not_retired"
                )
            ):
                with authority.maintenance(names, 1) as session:
                    with session.capture_scope((source,), stage):
                        try:
                            pin_and_settle()
                        except BaseException as error:  # noqa: BLE001 - re-raised below
                            failures.append(error)
        finally:
            if failures:
                # The root failure, not the scope outcome it changed.
                raise failures[0]
        assert bool(storage._failed_capture_holds) is (cleanup != "certain")
        group = (authority.control_root, names)
    else:
        # The admission group that holds the source: free before the pin.
        lease = storage.acquire_storage(source)
        hold = storage._holds[lease._key]
        group = (hold.authority.control_root, hold.names)
        lease.close()
        assert _probe(*group) == "entered"
        pin_and_settle()
    assert _probe(*group) == ("entered" if cleanup == "certain" else "blocked")
    assert _drains() is (cleanup == "certain")


@POSIX_HELPER
@pytest.mark.parametrize("cleanup", ["certain", "running", "reaped"])
@pytest.mark.parametrize("mode", ["plain", "body", "capture"])
def test_pin_keeps_its_lease_and_maintenance_exclusion_until_its_helper_cleanup_is_certain(
    tmp_path, mode, cleanup
):
    _run_private_child(
        tmp_path,
        """
import sys
from pathlib import Path
from Tests.DB.test_sqlite_source_pin_lifetime import _pin_child
_pin_child(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
""",
        mode,
        cleanup,
    )


def _pause_child(root):
    import time

    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.DB import private_sqlite_process as process

    source = _source(root)
    pauses, starts = [], []
    real_admit, real_start = (
        private._SQLiteSourcePinJob.admit,
        process.HelperLease.start,
    )

    def admit(job):
        real_admit(job)
        pauses.append(storage._begin_local_pause())  # once the pin is admitted

    def start(request, **kwargs):
        starts.append(request.path)
        return real_start(request, **kwargs)

    private._SQLiteSourcePinJob.admit = admit
    process.HelperLease.start = start
    deadline = process.OperationDeadline(time.monotonic() + 30)
    with private._helper_operation(2, deadline) as reservation:
        with pytest.raises(RecoveryRequired, match="storage_locally_paused"):
            with private._pin_sqlite_source(
                "tts.profile_backup",
                source,
                allow_memory=False,
                reservation=reservation,
                deadline=deadline,
            ):
                pytest.fail("paused pin admitted")
    # Refused before its helper started; the job retired, so the pause drains.
    assert starts == []
    assert not _pin_jobs()
    try:
        assert pauses[0].drain(time.monotonic() + 0.05)
    finally:
        pauses[0].resume()


@POSIX_HELPER
def test_local_pause_refuses_a_pin_before_its_helper_starts_and_drains(tmp_path):
    _run_private_child(
        tmp_path,
        """
import sys
from pathlib import Path
from Tests.DB.test_sqlite_source_pin_lifetime import _pause_child
_pause_child(Path(sys.argv[1]))
""",
    )


def _trusted_alias(path):
    """`path` through a root-owned platform symlink (macOS `/var`, `/tmp`), or None.

    `private_paths._trusted_symlink` traverses only root-owned links no one else
    can write; Linux reports every symlink as 0o777, so it has none.
    """
    from pathlib import Path

    from tldw_chatbook.Utils import private_paths

    resolved = path.resolve()
    for link in (Path("/var"), Path("/tmp")):
        if link.is_symlink() and private_paths._trusted_symlink(link.lstat()):
            target = link.resolve()
            if resolved.is_relative_to(target) and resolved != target:
                return link / resolved.relative_to(target)
    return None


def _alias_child(root, mode):
    import sqlite3
    from threading import Event

    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.profile_paths import database_path
    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.TTS.recovery import _SCHEMA, recovery_adapters

    root = root.resolve()
    config = {
        "paths": {"data_dir": str(_trusted_alias(root) / "data")},
        "general": {"users_name": "Ada"},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(root / "profile.toml", "p"),
    }
    # The default TTS store path stays lexical (ADR-126 Ruling87).
    source = database_path(config, "tts_profiles_db_path")
    canonical = source.resolve()
    assert source != canonical
    canonical.parent.mkdir(parents=True, mode=0o700)
    db = sqlite3.connect(canonical)
    for sql in sorted(
        _SCHEMA[0][1], key=lambda text: not text.startswith("CREATE TABLE")
    ):
        db.execute(sql)
    db.execute("PRAGMA user_version=4")
    db.close()
    canonical.chmod(0o600)
    adapter = next(a for a in recovery_adapters() if a.owner_id == "tts.profile_store")
    item = next(
        i
        for i in adapter.discover(config)
        if i.path == source and i.status == "included"
    )
    stage = root / "stage"
    stage.mkdir(mode=0o700)
    destination = stage / "tts.db"
    if mode == "ordinary":
        private.copy_private_sqlite("recovery.files.tts", source, destination)
    else:
        # What `capture.py` does: the lexical item path is both the scope's
        # source and the adapter's.
        authority = application_authority(root, source, pytest.MonkeyPatch())
        names = ("core", "bootstrap.unbound")
        # Another private database beside it, reached through the same alias.
        foreign = source.with_name("foreign.sqlite")
        sqlite3.connect(foreign).close()
        foreign.chmod(0o600)
        with authority.maintenance(names, 1) as session:
            with session.capture_scope((item.path,), stage):
                adapter.capture(item, destination, Event())
                # The alias is admitted by identity, not by its spelling.
                with pytest.raises(ValueError, match="capture_sqlite_source_changed"):
                    private.copy_private_sqlite(
                        "recovery.files.tts", foreign, stage / "foreign.db"
                    )
        assert not storage._failed_capture_holds
        assert _probe(authority.control_root, names) == "entered"
    db = sqlite3.connect(destination)
    assert db.execute("PRAGMA user_version").fetchone() == (4,)
    db.close()
    assert not _pin_jobs()
    assert _drains()


@POSIX_HELPER
@pytest.mark.parametrize("mode", ["ordinary", "capture"])
def test_copy_through_a_trusted_alias_retires_its_resources(tmp_path, mode):
    if _trusted_alias(tmp_path) is None:
        pytest.skip("the temp root is under no root-owned symlink (macOS only)")
    _run_private_child(
        tmp_path,
        """
import sys
from pathlib import Path
from Tests.DB.test_sqlite_source_pin_lifetime import _alias_child
_alias_child(Path(sys.argv[1]), sys.argv[2])
""",
        mode,
    )


@POSIX_HELPER
def test_missing_source_is_refused_by_the_helper_and_the_pin_job_retires(
    tmp_path, monkeypatch
):
    import time

    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.DB import private_sqlite_process as process
    from tldw_chatbook.Utils.private_paths import PrivatePathError

    leases = []
    real_start = process.HelperLease.start

    def start(request, **kwargs):
        leases.append(real_start(request, **kwargs))
        return leases[-1]

    monkeypatch.setattr(process.HelperLease, "start", start)
    assert not _pin_jobs()
    deadline = process.OperationDeadline(time.monotonic() + 30)
    with private._helper_operation(2, deadline) as reservation:
        with pytest.raises(PrivatePathError):
            with private._pin_sqlite_source(
                "tts.profile_backup",
                tmp_path / "missing.sqlite",
                allow_memory=False,
                reservation=reservation,
                deadline=deadline,
            ):
                pytest.fail("missing source admitted")
        # The helper's own preflight refused it, and its process is gone.
        assert [lease.initial_response["status"] for lease in leases] == [
            "private_path_error"
        ]
        assert leases[0].cleanup_state == "reaped"
    assert not _pin_jobs()


@POSIX_HELPER
def test_capture_mismatched_pin_refuses_before_any_helper_starts(tmp_path, monkeypatch):
    import sqlite3
    import time

    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.DB import private_sqlite_process as process

    source, foreign = tmp_path / "source.sqlite", tmp_path / "foreign.sqlite"
    for name in (source, foreign):
        db = sqlite3.connect(name)
        db.execute("CREATE TABLE records(value)")
        db.close()
        name.chmod(0o600)
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    starts = []
    real_start = process.HelperLease.start

    def start(request, **kwargs):
        starts.append(request.path)
        return real_start(request, **kwargs)

    monkeypatch.setattr(process.HelperLease, "start", start)
    deadline = process.OperationDeadline(time.monotonic() + 30)
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            with private._helper_operation(2, deadline) as reservation:
                with pytest.raises(
                    RecoveryRequired, match="capture_path_outside_scope"
                ):
                    with private._pin_sqlite_source(
                        "recovery.files.tts",
                        foreign,
                        allow_memory=False,
                        reservation=reservation,
                        deadline=deadline,
                    ):
                        pytest.fail("foreign pin was admitted")
                # No helper started, so no preflight ran and nothing was opened,
                # and the refused pin's job retired.
                assert starts == []
                assert not _pin_jobs()
                # Control: the scope's own source is pinned by a helper.
                with private._pin_sqlite_source(
                    "recovery.files.tts",
                    source,
                    allow_memory=False,
                    reservation=reservation,
                    deadline=deadline,
                ) as pinned:
                    assert pinned.lease is not None
                assert len(starts) == 1


def test_windows_os_facade_satisfies_the_descriptor_pin_guard():
    """On Windows the pin takes its in-process descriptor branch (TASK-45924 AC2).

    `private_paths` takes `os` and its flags from `platform_files.os`, which on
    Windows is the `WindowsOS` facade, not the stdlib module (whose `O_NOFOLLOW`
    is 0 there). Imported under the facade, the guard before that branch holds;
    `_WINDOWS_PLATFORM` is `os.name == "nt"`, true there.
    """
    script = """
import sys
import tldw_chatbook.Utils.platform_files as platform_files
from tldw_chatbook.Utils.windows_files import WindowsOS
assert "tldw_chatbook.Utils.private_paths" not in sys.modules
platform_files.os = WindowsOS()
from tldw_chatbook.Utils import private_paths
assert private_paths.os is platform_files.os
print(private_paths._posix_guards_available())
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "True"


@pytest.mark.skipif(
    os.name != "nt", reason="the descriptor branch is Windows' pin path"
)
def test_windows_pin_holds_its_descriptors_in_process(tmp_path):
    import sqlite3
    import time
    import warnings

    from tldw_chatbook.DB import private_sqlite as private
    from tldw_chatbook.DB.private_sqlite_process import OperationDeadline

    source = tmp_path / "source.sqlite"
    db = sqlite3.connect(source)
    db.execute("CREATE TABLE records(value)")
    db.close()
    assert not _pin_jobs()
    deadline = OperationDeadline(time.monotonic() + 30)
    with warnings.catch_warnings():
        # Windows ACL privacy is unclaimed (ADR-029); the warning is once per owner.
        warnings.simplefilter("ignore", private.SQLitePrivacyUnverifiedWarning)
        with private._helper_operation(2, deadline) as reservation:
            with private._pin_sqlite_source(
                "tts.profile_backup",
                source,
                allow_memory=False,
                reservation=reservation,
                deadline=deadline,
            ) as pinned:
                assert pinned.lease is None
                assert pinned.parent_fd >= 0 and pinned.file_fd >= 0
                assert private.private_paths._same_identity(
                    private.os.fstat(pinned.file_fd),
                    private.os.stat(source, follow_symlinks=False),
                )
    assert not _pin_jobs()
