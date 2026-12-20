"""Download, stage, publish and recover reviewed llama.cpp release bundles."""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import Literal
from uuid import uuid4

import portalocker

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.native_files import (
    create_private_directory,
    create_private_file,
    flush_directory,
    pinned_directory,
)
from tldw_chatbook.Utils.local_process_pins import canonical_uuid4
from tldw_chatbook.Utils.private_paths import open_private_lock_stream

from .llamacpp_runtime_bundle import (
    ReleasePin,
    RuntimeBundleCancelled,
    RuntimeBundleError,
    extract_verified_bundle,
    load_release_pins,
)
from .llamacpp_runtime_download import (
    RuntimeDownloadCancelled,
    RuntimeDownloadError,
    download_pinned_release,
)
from .llamacpp_runtimes import (
    INSTALL_MANIFEST,
    INSTALLS_DIRECTORY,
    RuntimeRef,
    RuntimeRegistryError,
    RuntimeRepository,
    _InstallManifest,
    _Registry,
    _StrictModel,
    _private_directory,
    _read_managed_release,
    _read_model,
    _write_model,
)

_STAGING = "staging"
_STATE = "state.json"
_BUNDLE = "bundle"
_ARCHIVE = "archive.tar.gz"
_ORPHAN = "orphan"
_MAX_STAGES = 128
_MAX_STAGE_ENTRIES = 12
_MAX_BUNDLE_ENTRIES = 2049
_FREE_SPACE_RESERVE = 64 * 1024 * 1024


class RuntimeInstallError(RuntimeRegistryError):
    """A path-free installation refusal suitable for the Lab."""


class RuntimeInstallCancelled(RuntimeInstallError):
    """Installation stopped before committing a runtime."""


class _Operation(_StrictModel):
    version: Literal[1]
    ref: RuntimeRef
    pin: dict[str, object]


def _check_cancel(cancel: Event) -> None:
    if cancel.is_set():
        raise RuntimeInstallCancelled("Installation cancelled.")


def _write_manifest(bundle: Path, ref: RuntimeRef, pin: ReleasePin) -> None:
    manifest = _InstallManifest(version=1, ref=ref, release=pin.model_dump(mode="json"))
    with create_private_file(bundle / INSTALL_MANIFEST) as file:
        with os.fdopen(file, "wb", closefd=False) as output:
            output.write(manifest.model_dump_json().encode("utf-8"))
        os.fchmod(file, 0o400)
    with pinned_directory(bundle) as directory:
        os.fchmod(directory, 0o500)
        flush_directory(directory)


def _assert_owned_bundle(directory: Path, pin: ReleasePin, ref: RuntimeRef) -> None:
    expected = {member.path for member in pin.members} | {INSTALL_MANIFEST}
    with pinned_directory(directory) as root:
        owner = os.fstat(root)
        with os.scandir(root) as files:
            for count, entry in enumerate(files, 1):
                info = entry.stat(follow_symlinks=False)
                if (
                    count > _MAX_BUNDLE_ENTRIES
                    or entry.name not in expected
                    or not stat.S_ISREG(info.st_mode)
                    or info.st_uid != owner.st_uid
                    or info.st_dev != owner.st_dev
                    or info.st_nlink != 1
                ):
                    raise RuntimeInstallError(
                        "Install recovery found unrecognized bundle contents."
                    )
        if directory.name != _BUNDLE:
            _read_managed_release(directory, ref)


def _remove_stage(stage: Path, pin: ReleasePin, ref: RuntimeRef) -> None:
    identity = _private_directory(stage)
    if not shutil.rmtree.avoids_symlink_attacks:
        raise RuntimeInstallError("Safe install staging cleanup is unavailable.")
    with pinned_directory(stage) as directory:
        owner = os.fstat(directory)
        bundles = []
        with os.scandir(directory) as files:
            for count, entry in enumerate(files, 1):
                info = entry.stat(follow_symlinks=False)
                if (
                    count > _MAX_STAGE_ENTRIES
                    or info.st_uid != owner.st_uid
                    or info.st_dev != owner.st_dev
                ):
                    raise RuntimeInstallError(
                        "Install recovery found unrecognized staging contents."
                    )
                if entry.name in {_BUNDLE, _ORPHAN} and stat.S_ISDIR(info.st_mode):
                    _assert_owned_bundle(stage / entry.name, pin, ref)
                    bundles.append(entry.name)
                elif (
                    entry.name not in {_STATE, _ARCHIVE}
                    or not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1
                ):
                    raise RuntimeInstallError(
                        "Install recovery found unrecognized staging contents."
                    )
        # Reviewed bundles are flat. Reopen only the recognized bundle
        # directories to release their read-only mode. Never follow a link.
        for name in bundles:
            fd = os.open(
                name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            try:
                opened = os.fstat(fd)
                if opened.st_uid != owner.st_uid or opened.st_dev != owner.st_dev:
                    raise RuntimeInstallError("Install staging identity changed.")
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
    with pinned_directory(stage.parent) as parent:
        named = os.stat(stage.name, dir_fd=parent, follow_symlinks=False)
        if (named.st_dev, named.st_ino) != identity:
            raise RuntimeInstallError("Install staging identity changed.")
        shutil.rmtree(stage.name, dir_fd=parent)
        flush_directory(parent)


def _run_download(
    pin: ReleasePin, archive: Path, cancel: Event, on_bytes: Callable[[int], None]
) -> None:
    # DNS can still own a blocking resolver thread after its await is cancelled.
    # Close this private loop without waiting for its executor to join.
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(download_pinned_release(pin, archive, cancel, on_bytes))
    finally:
        loop.close()


class RuntimeInstaller:
    """Install catalogued releases into the registry's device-local store."""

    def __init__(
        self,
        repository: RuntimeRepository,
        *,
        pins: tuple[ReleasePin, ...] | None = None,
    ) -> None:
        self.repository = repository
        self._pins = pins

    def available_releases(self) -> tuple[ReleasePin, ...]:
        """Offer reviewed candidates that match this host's install policy."""
        try:
            pins = self._pins if self._pins is not None else load_release_pins()
        except (OSError, ValueError):
            raise RuntimeInstallError(
                "The reviewed release catalog is unavailable."
            ) from None
        return tuple(pin for pin in pins if pin.host_supported())

    @contextmanager
    def _install_lock(self, root: Path) -> Iterator[None]:
        expected = _private_directory(root)
        with open_private_lock_stream(root / "install.lock") as lock:
            try:
                portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
            except portalocker.exceptions.LockException:
                raise RuntimeInstallError(
                    "Another runtime installation is already in progress."
                ) from None
            named = (root / "install.lock").lstat()
            opened = os.fstat(lock.fileno())
            if (named.st_dev, named.st_ino) != (
                opened.st_dev,
                opened.st_ino,
            ) or _private_directory(root) != expected:
                raise RuntimeInstallError("The runtime install store changed.")
            yield

    def install_release(
        self, pin_id: str, cancel: Event, progress: Callable[[str, int, int], None]
    ) -> RuntimeRef:
        """Install one selected pin, reporting phase and byte counts off the UI thread."""
        _check_cancel(cancel)
        pin = next(
            (entry for entry in self.available_releases() if entry.pin_id == pin_id),
            None,
        )
        if pin is None:
            raise RuntimeInstallError(
                "Choose an available reviewed release for this system."
            )
        try:
            root = self.repository._initialize_install_store()
            with self._install_lock(root):
                return self._install_locked(root, pin, cancel, progress)
        except (RuntimeBundleCancelled, RuntimeDownloadCancelled):
            raise RuntimeInstallCancelled("Installation cancelled.") from None
        except (RuntimeBundleError, RuntimeDownloadError) as error:
            raise RuntimeInstallError(str(error)) from None
        except RuntimeInstallError:
            raise
        except RuntimeRegistryError as error:
            raise RuntimeInstallError(str(error)) from None
        except OSError as error:
            message = (
                "There is not enough disk space for this runtime."
                if error.errno == errno.ENOSPC
                else "Private runtime install storage is unavailable."
            )
            raise RuntimeInstallError(message) from None
        except RecoveryRequired:
            raise RuntimeInstallError(
                "Runtime installation needs private storage recovery."
            ) from None

    def _install_locked(
        self,
        root: Path,
        pin: ReleasePin,
        cancel: Event,
        progress: Callable[[str, int, int], None],
    ) -> RuntimeRef:
        staging = root / _STAGING
        _private_directory(staging, create=True)
        _private_directory(root / INSTALLS_DIRECTORY, create=True)
        self._recover_locked(root)
        _check_cancel(cancel)

        existing = self.repository._intact_install(pin.fingerprint)
        if existing is not None:
            _check_cancel(cancel)
            return existing

        required_bytes = pin.archive_size + pin.expanded_size + _FREE_SPACE_RESERVE
        if shutil.disk_usage(staging).free < required_bytes:
            raise RuntimeInstallError(
                "There is not enough disk space for this runtime."
            )

        ref = RuntimeRef(runtime_id=str(uuid4()), fingerprint=pin.fingerprint)
        stage = staging / ref.runtime_id
        create_private_directory(stage)
        try:
            _write_model(
                stage / _STATE,
                _Operation(version=1, ref=ref, pin=pin.model_dump(mode="json")),
            )
        except Exception:
            _remove_stage(stage, pin, ref)
            raise

        try:
            result = self._build_and_publish(pin, ref, stage, cancel, progress)
        except Exception:
            self._reclaim_stage(root, stage, ref, pin)
            raise
        # BaseException simulates a process loss in the transaction tests.
        # A real app restart recovers the durable operation in the same way.
        try:
            _remove_stage(stage, pin, ref)
        except (OSError, RecoveryRequired, RuntimeRegistryError):
            # The registry commit is authoritative. The next recovery can
            # retire the known staging directory without touching this install.
            pass
        return result

    def _build_and_publish(
        self,
        pin: ReleasePin,
        ref: RuntimeRef,
        stage: Path,
        cancel: Event,
        progress: Callable[[str, int, int], None],
    ) -> RuntimeRef:
        archive = stage / _ARCHIVE
        with create_private_file(archive):
            pass
        progress("Verifying release", 0, 0)
        written = 0

        def on_bytes(increment: int) -> None:
            nonlocal written
            _check_cancel(cancel)
            written += increment
            progress("Downloading", written, pin.archive_size)

        _run_download(pin, archive, cancel, on_bytes)
        _check_cancel(cancel)
        progress("Verifying archive", 0, 0)
        bundle = stage / _BUNDLE
        extract_verified_bundle(
            pin,
            archive,
            bundle,
            cancel,
            on_verified=lambda: progress("Extracting", 0, 0),
        )
        _write_manifest(bundle, ref, pin)
        progress("Publishing", 0, 0)
        result = self.repository._commit_install(ref, bundle, pin, cancel)
        if result is None:
            raise RuntimeInstallCancelled("Installation cancelled.")
        return result

    def recover_installs(self) -> None:
        """Reclaim identifiable interrupted operations while holding the installer lock."""
        try:
            root = self.repository.root
            if not os.path.lexists(root / _STAGING):
                return
            with self._install_lock(root):
                self._recover_locked(root)
        except (OSError, RecoveryRequired):
            raise RuntimeInstallError(
                "Private runtime install recovery is unavailable."
            ) from None

    def _recover_locked(self, root: Path) -> None:
        staging = root / _STAGING
        _private_directory(staging)
        for count, stage in enumerate(staging.iterdir(), 1):
            if count > _MAX_STAGES:
                raise RuntimeInstallError(
                    "Runtime install staging needs review before another install."
                )
            try:
                canonical_uuid4(stage.name)
                _private_directory(stage)
                operation = _read_model(stage / _STATE, _Operation)
                pin = ReleasePin.model_validate(operation.pin)
                if (
                    operation.ref.runtime_id != stage.name
                    or pin.fingerprint != operation.ref.fingerprint
                ):
                    continue
            except (ValueError, OSError, RuntimeRegistryError):
                continue
            self._reclaim_stage(root, stage, operation.ref, pin)

    def _reclaim_stage(
        self, root: Path, stage: Path, ref: RuntimeRef, pin: ReleasePin
    ) -> None:
        target = root / INSTALLS_DIRECTORY / ref.runtime_id
        if os.path.lexists(target):
            with self.repository._lock(create=False) as current_root:
                if current_root != root:
                    raise RuntimeInstallError("The runtime install store changed.")
                current = self.repository._read_registry(root)
                try:
                    previous = _read_model(root / "previous.json", _Registry)
                except FileNotFoundError:
                    previous = _Registry()
                referenced = any(
                    row.ref.runtime_id == ref.runtime_id
                    for document in (current, previous)
                    for row in document.records
                ) or any(
                    ref.runtime_id in document.tombstones
                    for document in (current, previous)
                ) or any(
                    marker.ref.runtime_id == ref.runtime_id
                    for marker in self.repository._pins(root)
                )
                if not referenced:
                    try:
                        info = target.lstat()
                        if (
                            not stat.S_ISDIR(info.st_mode)
                            or info.st_uid != os.geteuid()
                            or stat.S_IMODE(info.st_mode) not in {0o500, 0o700}
                        ):
                            raise ValueError("unknown install directory")
                        _read_managed_release(target, ref)
                        _assert_owned_bundle(target, pin, ref)
                    except (OSError, ValueError):
                        raise RuntimeInstallError(
                            "Install recovery found unrecognized runtime contents."
                        ) from None
                    self.repository._publish_install(target, stage / _ORPHAN)
        _remove_stage(stage, pin, ref)
