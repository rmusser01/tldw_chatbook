"""An install puts a damaged voice detector right, and nothing else does (TASK-45163).

The detector is shared by every managed Parakeet model. The repair belongs to
the install itself: it needs proof of damage, runs only after the user agreed
to the plan, and leaves the models that share the detector usable.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from Tests.Local_Ingestion.test_parakeet_v2_artifact import _tiny_files, _trusted
from Tests.Model_Artifacts.fixture_http import FixtureArtifactServer
from tldw_chatbook.Local_Ingestion import parakeet_v2_artifact as artifact
from tldw_chatbook.Local_Ingestion import parakeet_v2_installer as installer
from tldw_chatbook.Model_Artifacts.acquisition import (
    AcquisitionCancelledError,
    ArtifactAcquisitionService,
    ConsentMismatchError,
    TransferError,
)
from tldw_chatbook.Model_Artifacts.dependency_repair import DependencyState
from tldw_chatbook.Model_Artifacts.download_control import DownloadControl
from tldw_chatbook.Model_Artifacts.idle_users import register_idle_release
from tldw_chatbook.Model_Artifacts.leases import ArtifactOperationLease, LeaseMode
from tldw_chatbook.Model_Artifacts.model_browser_state import install_failure_message
from tldw_chatbook.Model_Artifacts.service import (
    _LIFECYCLE_LEASE_KEY,
    ArtifactStateError,
    ModelArtifactService,
)
from tldw_chatbook.STT.parakeet_sources import (
    ParakeetSourceKey,
    ParakeetSourceService,
    managed_vad_ready,
    managed_vad_state,
)

pytestmark = [
    pytest.mark.allow_network,
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
]

V2 = "nemo-parakeet-tdt-0.6b-v2"
V3 = "nemo-parakeet-tdt-0.6b-v3"
VAD = "silero_vad.onnx"


class Store:
    """A small Parakeet store and the server its installs download from."""

    def __init__(self, root: Path, server: FixtureArtifactServer) -> None:
        self.core = ModelArtifactService(root, lease_timeout_seconds=0.2)
        self.server = server
        self.acquisition = ArtifactAcquisitionService(
            self.core,
            free_bytes_probe=lambda _path: 10**12,
            trusted_origins=_trusted(server),
        )
        self.detector = self.core.artifact_path(artifact.parakeet_vad_reference())

    async def plan(self, model: str):
        """The plan as Lab > Models makes it: straight from the shared service."""
        return await self.acquisition.preflight(
            artifact.parakeet_reference(model, "int8"),
            artifact.ParakeetCatalog(),
            sources=artifact.parakeet_source_map(),
        )

    async def install(self, model: str, report=None, **options):
        report = report if report is not None else await self.plan(model)
        return await self.acquisition.provision(
            report.root,
            report.grant(),
            artifact.ParakeetCatalog(),
            sources=artifact.parakeet_source_map(),
            **options,
        )

    def usable(self) -> dict[str, tuple[bool, bool]]:
        """Every installed Parakeet model with its ready and active flags."""
        return {
            item.descriptor.model_id: (item.ready, item.active)
            for item in self.core.list_installed()
            if item.descriptor is not None and item.descriptor.dependencies
        }

    def damage(self, how: str) -> None:
        name = "manifest.json" if how.startswith("manifest") else VAD
        if how.endswith("gone"):
            (self.detector / name).unlink()
        else:
            (self.detector / name).write_bytes(b"{")

    @contextlib.contextmanager
    def unreadable(self, name: str, monkeypatch):
        """Another program has one detector file open, on every platform."""
        real_open = Path.open

        def refused(path: Path, *args, **kwargs):
            if path == self.detector / name:
                raise PermissionError(13, "in use by another program")
            return real_open(path, *args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(Path, "open", refused)
            yield

    def describe_differently(self) -> None:
        """Give the installed detector the manifest of another app version."""
        path = self.detector / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["descriptor"]["usage_notice"] = "Written by another version."
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def contents(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.detector).as_posix(): path.read_bytes()
            for path in sorted(self.detector.rglob("*"))
        }


def _message(error: BaseException) -> str:
    return install_failure_message(error, model_label="Parakeet v2")


class IdleUser:
    """What the app's speech process is to the store while nobody dictates."""

    def __init__(self, store: Store, *, busy: bool = False) -> None:
        self.asked: list[object] = []
        self.busy = busy
        self.lease = store.core.acquire(artifact.parakeet_v2_reference())

    def release(self, reference) -> bool:
        self.asked.append(reference)
        if not self.busy:
            self.lease.close()
        return not self.busy


@pytest.fixture
def store(tmp_path: Path, monkeypatch):
    v2 = {
        "config.json": b"tiny-config",
        "vocab.txt": b"tiny-vocab",
        "encoder-model.int8.onnx": b"tiny-encoder",
        "decoder_joint-model.int8.onnx": b"tiny-decoder",
    }
    v3 = {name: payload + b"3" for name, payload in v2.items()}
    vad = {VAD: b"tiny-vad-bytes"}
    monkeypatch.setattr(installer, "PARAKEET_V2_FILES", _tiny_files(v2))
    monkeypatch.setattr(artifact, "_V3_INT8_FILES", _tiny_files(v3))
    monkeypatch.setattr(artifact, "_VAD_FILES", _tiny_files(vad))
    with FixtureArtifactServer() as server:
        monkeypatch.setattr(
            artifact,
            "_source_url",
            lambda repository, _revision, name: server.url(
                f"/{'v3' if 'v3' in repository else 'v2'}/{name}"
            ),
        )
        for folder, payloads in (("v2", {**v2, **vad}), ("v3", {**v3, **vad})):
            for name, payload in payloads.items():
                server.serve(
                    f"/{folder}/{name}", payload, etag=f'"{name}"', support_range=True
                )
        yield Store(tmp_path / "root", server)


@pytest.mark.parametrize(
    ("damage", "delete_first"),
    [
        ("altered", True),
        ("altered", False),
        ("file gone", False),
        ("manifest gone", True),
        ("manifest altered", False),
    ],
)
async def test_any_install_screen_replaces_a_damaged_detector(
    store: Store, damage: str, delete_first: bool
) -> None:
    """Lab > Models plans installs itself, so the shared service must repair."""
    await store.install(V2)
    store.damage(damage)
    if delete_first:
        store.core.delete(artifact.parakeet_v2_reference())

    await store.install(V2)

    assert managed_vad_ready(store.core)
    assert store.usable() == {V2: (True, True)}


@pytest.mark.parametrize("damage", ["altered", "manifest gone"])
async def test_a_repair_leaves_the_other_model_usable(store: Store, damage) -> None:
    await store.install(V3)
    await store.install(V2)
    before = store.usable()
    assert before == {V2: (True, True), V3: (True, True)}
    store.damage(damage)

    await store.install(V2)

    assert managed_vad_ready(store.core)
    assert store.usable() == before


@pytest.mark.parametrize("damage", ["file gone", "manifest altered"])
async def test_a_plan_lists_the_damage_and_changes_nothing(
    store: Store, damage: str
) -> None:
    """Looking at the plan, and closing it, is not an agreement to delete."""
    await store.install(V2)
    store.damage(damage)
    before = store.contents(), store.usable()

    report = await store.plan(V2)

    assert {entry.ref: entry.already_installed for entry in report.entries} == {
        artifact.parakeet_v2_reference(): True,
        artifact.parakeet_vad_reference(): False,
    }
    assert report.download_bytes == len(b"tiny-vad-bytes")
    assert (store.contents(), store.usable()) == before


async def test_a_failed_download_leaves_the_store_as_it_was(store: Store) -> None:
    await store.install(V2)
    store.damage("altered")
    before = store.contents(), store.usable()
    report = await store.plan(V2)
    store.server.serve(f"/v2/{VAD}", b"not the detector", etag='"x"')

    with pytest.raises(TransferError):
        await store.install(V2, report)

    assert (store.contents(), store.usable()) == before


async def test_cancelling_the_repair_discards_its_download(store: Store) -> None:
    """The damaged files are still installed, but nothing was installed by it."""
    await store.install(V2)
    store.damage("altered")
    before = store.contents(), store.usable()
    report = await store.plan(V2)
    control = DownloadControl(label="Parakeet")
    gate = threading.Event()
    store.server.serve(f"/v2/{VAD}", b"tiny-vad-bytes", pause_after=4, pause_event=gate)
    store.server.requests.clear()
    install = asyncio.create_task(store.install(V2, report, control=control))
    while not store.server.requests:
        await asyncio.sleep(0.01)
    control.cancel()

    try:
        with pytest.raises(AcquisitionCancelledError) as caught:
            await install
    finally:
        gate.set()

    assert caught.value.installed_refs == ()
    assert list(store.core.staging_path.iterdir()) == []
    assert (store.contents(), store.usable()) == before


async def test_a_healthy_detector_is_not_replaced(store: Store) -> None:
    await store.install(V2)
    store.server.requests.clear()

    report = await store.plan(V2)
    assert all(entry.already_installed for entry in report.entries)
    await store.install(V2, report)

    assert store.server.requests == {}


async def test_damage_found_after_the_plan_asks_again(store: Store) -> None:
    await store.install(V2)
    report = await store.plan(V2)
    store.damage("altered")

    with pytest.raises(ConsentMismatchError):
        await store.install(V2, report)


@pytest.mark.skipif(sys.platform != "win32", reason="exclusive handles are Windows'")
@pytest.mark.parametrize("name", [VAD, "manifest.json"])
async def test_a_detector_another_program_has_open_is_not_damaged(
    store: Store, name: str
) -> None:
    """A virus scan or a backup holding the file is no proof of damage."""
    import ctypes

    await store.install(V2)
    before = store.contents(), store.usable()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(
        kernel.CreateFileW(str(store.detector / name), 0x80000000, 0, None, 3, 0, None)
    )
    try:
        with pytest.raises(OSError):
            (store.detector / name).read_bytes()
        with pytest.raises(TransferError) as caught:
            await store.plan(V2)
    finally:
        kernel.CloseHandle(handle)

    assert "could not be read" in _message(caught.value)
    assert (store.contents(), store.usable()) == before


@pytest.mark.parametrize("name", [VAD, "manifest.json"])
async def test_a_detector_that_cannot_be_read_is_not_replaced(
    store: Store, name: str, monkeypatch
) -> None:
    """The same on every platform. The plan said 0 bytes, and that it worked."""
    await store.install(V2)
    before = store.contents(), store.usable()

    with store.unreadable(name, monkeypatch):
        assert managed_vad_state(store.core) is DependencyState.UNREADABLE
        with pytest.raises(TransferError) as caught:
            await store.plan(V2)

    assert caught.value.retryable
    assert "could not be read" in _message(caught.value)
    assert (store.contents(), store.usable()) == before
    assert managed_vad_state(store.core) is DependencyState.INTACT


async def test_a_detector_locked_after_the_plan_is_not_a_success(
    store: Store, monkeypatch
) -> None:
    await store.install(V2)
    report = await store.plan(V2)

    with store.unreadable(VAD, monkeypatch):
        with pytest.raises(TransferError) as caught:
            await store.install(V2, report)

    assert "could not be read" in _message(caught.value)


@pytest.mark.parametrize("name", [VAD, "manifest.json"])
async def test_a_detector_locked_at_the_last_step_can_be_retried(
    store: Store, name: str, monkeypatch
) -> None:
    """It sent the user to Repair, which switches the models off, or blamed
    the download."""
    await store.install(V2)
    store.damage("altered")
    before = store.contents(), store.usable()
    report = await store.plan(V2)
    finalize = store.core._finalize_download_stage

    def locked(*args):
        with store.unreadable(name, monkeypatch):
            return finalize(*args)

    with monkeypatch.context() as patched:
        patched.setattr(store.core, "_finalize_download_stage", locked)
        with pytest.raises(TransferError) as caught:
            await store.install(V2, report)

    assert caught.value.retryable
    assert "could not be read" in _message(caught.value)
    assert (store.contents(), store.usable()) == before
    await store.install(V2, report)
    assert managed_vad_ready(store.core)


async def test_a_damaged_detector_of_another_app_version_is_replaced(
    store: Store,
) -> None:
    """The plan offered the download, and the last step then refused it."""
    await store.install(V3)
    await store.install(V2)
    before = store.usable()
    store.describe_differently()
    store.damage("altered")

    await store.install(V2)

    assert managed_vad_ready(store.core)
    assert store.usable() == before


async def test_an_intact_detector_of_another_app_version_stays(store: Store) -> None:
    await store.install(V2)
    store.describe_differently()
    before = store.contents()

    await store.install(V2)

    assert store.contents() == before


async def test_a_detector_in_use_says_so(store: Store) -> None:
    await store.install(V2)
    with store.core.acquire(artifact.parakeet_v2_reference()):
        store.damage("altered")
        report = await store.plan(V2)
        with pytest.raises(TransferError) as caught:
            await store.install(V2, report)
        message = _message(caught.value)
        assert "voice detection files are in use" in message
        assert "Stop dictation" in message
        assert store.usable() == {V2: (True, True)}

    await store.install(V2, report)
    assert managed_vad_ready(store.core)


async def test_an_idle_speech_process_makes_room_for_the_repair(store: Store) -> None:
    """Stopping dictation left the detector in use: the process keeps it loaded."""
    await store.install(V2)
    user = IdleUser(store)
    register_idle_release(user.release)
    store.damage("altered")

    await store.install(V2)

    assert managed_vad_ready(store.core)
    assert user.asked == [artifact.parakeet_vad_reference()]


async def test_a_busy_speech_process_is_not_stopped(store: Store) -> None:
    await store.install(V2)
    user = IdleUser(store, busy=True)
    register_idle_release(user.release)
    store.damage("altered")
    try:
        with pytest.raises(TransferError) as caught:
            await store.install(V2)
    finally:
        user.lease.close()

    assert "Stop dictation" in _message(caught.value)
    assert user.asked == [artifact.parakeet_vad_reference()]


@pytest.mark.parametrize("repair", [False, True])
async def test_an_install_during_a_store_check_does_not_blame_dictation(
    store: Store, repair: bool
) -> None:
    if repair:
        await store.install(V2)
        store.damage("altered")
    report = await store.plan(V2)
    with ArtifactOperationLease(
        store.core._locks_path, _LIFECYCLE_LEASE_KEY, LeaseMode.EXCLUSIVE
    ):
        with pytest.raises(TransferError) as caught:
            await store.install(V2, report)

    message = _message(caught.value)
    assert "dictation" not in message
    assert "busy" in message
    await store.install(V2, report)
    assert store.usable() == {V2: (True, True)}


async def test_retrying_an_interrupted_install_is_not_a_repair(store: Store) -> None:
    """The model is stored before its detector, so a retry finds it installed.
    Lab then took the retry for a repair and did not switch to the model."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import only_repairs

    await store.install(V2)
    store.damage("altered")
    with store.core.acquire(artifact.parakeet_v2_reference()):
        with pytest.raises(TransferError):
            await store.install(V3)

    retry = await store.plan(V3)
    planned = {entry.ref: entry.already_installed for entry in retry.entries}
    assert planned[retry.root] is True
    assert store.usable()[V3] == (False, False)
    assert only_repairs(store.core, retry) is False

    assert only_repairs(store.core, await store.plan(V2)) is True


async def test_a_first_install_is_not_a_repair(store: Store) -> None:
    from tldw_chatbook.Model_Artifacts.dependency_repair import only_repairs

    assert only_repairs(store.core, await store.plan(V2)) is False


@pytest.mark.parametrize(
    "damage", ["altered", "file gone", "manifest gone", "manifest altered"]
)
async def test_every_kind_of_damage_leaves_a_repair(store: Store, damage: str) -> None:
    from tldw_chatbook.Model_Artifacts.dependency_repair import only_repairs

    await store.install(V2)
    store.damage(damage)

    assert only_repairs(store.core, await store.plan(V2)) is True


# -- ninth review of TASK-45163 ---------------------------------------------------


def _only_repairs(store: Store, report) -> bool:
    from tldw_chatbook.Model_Artifacts.dependency_repair import only_repairs

    return only_repairs(store.core, report)


async def _interrupt_v3(store: Store) -> None:
    """V3 is stored, then its install stops: V2 has the damaged detector open."""
    await store.install(V2)
    store.damage("altered")
    with store.core.acquire(artifact.parakeet_v2_reference()):
        with pytest.raises(TransferError):
            await store.install(V3)
    assert store.usable()[V3] == (False, False)


def _own_folder(store: Store, folder: Path, model: str) -> Path:
    """The files of an installed model, as a folder of the user's own."""
    shutil.copytree(
        store.core.artifact_path(artifact.parakeet_reference(model, "int8")), folder
    )
    (folder / "manifest.json").unlink()
    return folder


def _sources(store: Store) -> ParakeetSourceService:
    saved: dict = {}
    return ParakeetSourceService(
        read_setting=lambda section, key, default: saved.get(section, {}).get(
            key, default
        ),
        write_settings=lambda values: saved.update(values) or True,
        managed_service=store.core,
    )


async def test_repairing_a_managed_copy_is_a_repair(
    store: Store, tmp_path: Path
) -> None:
    """The user dictates from their folder; the copy was never activated."""
    await store.install(V2)
    folder = _own_folder(store, tmp_path / "own", V2)
    store.core.delete(artifact.parakeet_v2_reference())
    sources = _sources(store)
    own = sources.prepare_external(ParakeetSourceKey.V2_INT8, folder)
    sources.commit_external(own)
    plan = sources.plan_managed_copy(own.verified)
    sources.copy_into_managed(own.verified, plan.grant())
    assert store.usable() == {V2: (False, False)}

    store.damage("altered")

    assert _only_repairs(store, await store.plan(V2)) is True


async def test_a_store_check_does_not_make_a_finished_model_a_new_choice(
    store: Store,
) -> None:
    """Repair in the Installed list takes the ready mark of every model that
    needs the damaged detector; the user had finished installing this one."""
    await store.install(V2)
    store.damage("altered")
    store.core.reconcile()
    assert store.usable() == {V2: (False, False)}

    assert _only_repairs(store, await store.plan(V2)) is True


async def test_an_interrupted_install_is_remembered_until_it_is_finished(
    store: Store, tmp_path: Path
) -> None:
    await _interrupt_v3(store)
    store.core.reconcile()
    store.core = ModelArtifactService(tmp_path / "root", lease_timeout_seconds=0.2)

    assert _only_repairs(store, await store.plan(V3)) is False

    await store.install(V3)
    store.damage("altered")
    assert _only_repairs(store, await store.plan(V3)) is True


async def test_an_install_cancelled_while_the_model_is_stored_is_remembered(
    store: Store, monkeypatch
) -> None:
    """The store keeps a model that finished installing before the cancel landed."""
    report = await store.plan(V2)
    loop, real = asyncio.get_running_loop(), store.core._finalize_download_stage

    def cancel_meanwhile(descriptor, stage, **options):
        loop.call_soon_threadsafe(install.cancel)
        return real(descriptor, stage, **options)

    monkeypatch.setattr(store.core, "_finalize_download_stage", cancel_meanwhile)
    install = asyncio.create_task(store.install(V2, report))
    with pytest.raises((asyncio.CancelledError, AcquisitionCancelledError)):
        await install
    assert store.usable() == {V2: (False, False)}

    assert _only_repairs(store, await store.plan(V2)) is False


@pytest.mark.parametrize("choice", ["own folder", "another variant", "copy"])
async def test_a_later_choice_outranks_an_interrupted_install(
    store: Store, tmp_path: Path, choice: str
) -> None:
    """The user gave the install up and picked something else for that model."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    reference = artifact.parakeet_reference(V3, "int8")
    await _interrupt_v3(store)
    assert install_unfinished(store.core, reference)
    await store.install(V2)  # a detector that works again
    folder = _own_folder(store, tmp_path / "own", V3)
    sources = _sources(store)
    own = sources.prepare_external(ParakeetSourceKey.V3_INT8, folder)
    if choice == "own folder":
        sources.commit_external(own)
    elif choice == "copy":
        store.core.delete(reference)
        plan = sources.plan_managed_copy(own.verified)
        sources.copy_into_managed(own.verified, plan.grant())
    else:
        descriptor = artifact.ParakeetCatalog().descriptor(reference)
        other = replace(
            descriptor,
            reference=replace(reference, variant="f32"),
            precision="f32",
        )
        store.core.install(other, folder)
        store.core.activate(other.reference)

    store.damage("altered")

    assert _only_repairs(store, await store.plan(V3)) is True


async def test_choosing_an_own_folder_works_while_a_backup_has_the_store(
    store: Store, tmp_path: Path, monkeypatch
) -> None:
    """The choice is saved; only the store's record stays behind."""
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.STT import parakeet_sources

    await store.install(V2)
    folder = _own_folder(store, tmp_path / "own", V2)
    sources = _sources(store)
    own = sources.prepare_external(ParakeetSourceKey.V2_INT8, folder)

    def paused(*_args: object) -> None:
        raise RecoveryRequired("storage_locally_paused")

    monkeypatch.setattr(parakeet_sources, "forget_unfinished", paused)
    sources.commit_external(own)

    saved = sources.records()[ParakeetSourceKey.V2_INT8]
    assert saved.directory == own.verified.directory


async def test_repairing_the_version_in_use_keeps_the_record_of_another(
    store: Store,
) -> None:
    """A repair activates the version that is active already: no new choice."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import (
        install_unfinished,
        remember_unfinished,
    )

    await store.install(V2)
    other = replace(artifact.parakeet_v2_reference(), variant="f32")
    remember_unfinished(store.core, other)  # its install stopped at the detector
    store.damage("altered")

    await store.install(V2)

    assert store.usable() == {V2: (True, True)}
    assert install_unfinished(store.core, other)


# -- tenth review of TASK-45163 ----------------------------------------------------


@pytest.mark.parametrize("problem", ["disk full", "folder blocked"])
async def test_an_install_that_cannot_be_recorded_stops_before_it_stores_the_model(
    store: Store, monkeypatch, problem: str
) -> None:
    """A retry skips a stored model, so nothing would ever record it later."""
    from tldw_chatbook.Model_Artifacts import dependency_repair

    in_the_way = store.core.locks_path.parent / "unfinished"

    def disk_full(*_args: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        if problem == "disk full":
            patched.setattr(dependency_repair, "atomic_write_json", disk_full)
        else:
            in_the_way.write_text("in the way")
        with pytest.raises(TransferError) as stopped:
            await store.install(V2)
    assert stopped.value.retryable
    assert "Select Retry install" in _message(stopped.value)
    assert store.usable() == {}

    if problem == "folder blocked":
        in_the_way.unlink()
    report = await store.plan(V2)
    fetched = {path: len(asked) for path, asked in store.server.requests.items()}
    await store.install(V2, report)

    assert store.usable() == {V2: (True, True)}
    now = {path: len(asked) for path, asked in store.server.requests.items()}
    assert {path for path in now if now[path] != fetched.get(path)} == {f"/v2/{VAD}"}


async def test_a_stop_right_after_the_model_is_stored_is_remembered(
    store: Store, monkeypatch
) -> None:
    """The app can be killed at any point between two steps of the store."""
    real = ModelArtifactService._promote

    def stop_after(self, staging: Path, destination: Path) -> None:
        real(self, staging, destination)
        raise OSError("the app stops here")

    with monkeypatch.context() as patched:
        patched.setattr(ModelArtifactService, "_promote", stop_after)
        with pytest.raises(TransferError):
            await store.install(V2)
    assert store.usable() == {V2: (False, False)}

    assert _only_repairs(store, await store.plan(V2)) is False


async def test_a_model_that_could_not_be_selected_stays_unfinished(
    store: Store, monkeypatch
) -> None:
    """Every file is there, but the write that puts the model in use failed."""
    from tldw_chatbook.Model_Artifacts import service

    real = service.atomic_write_json
    selector = store.core.active_path(artifact.parakeet_v2_reference().artifact_id)

    def refused(path, *args, **kwargs):
        if path == selector:
            raise OSError(28, "No space left on device")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(service, "atomic_write_json", refused)
        with pytest.raises(TransferError):
            await store.install(V2)
    assert store.usable() == {V2: (True, False)}
    store.damage("altered")

    assert _only_repairs(store, await store.plan(V2)) is False

    await store.install(V2)
    assert store.usable() == {V2: (True, True)}
    store.damage("altered")
    assert _only_repairs(store, await store.plan(V2)) is True


# -- eleventh review of TASK-45163 -------------------------------------------------


def _unfinished_f32(store: Store):
    """The f32 precision of V2 was stored, then its install stopped."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import remember_unfinished

    f32 = replace(artifact.parakeet_v2_reference(), variant="f32")
    remember_unfinished(store.core, f32)
    return f32


async def test_a_model_that_could_not_be_stored_does_not_erase_another_record(
    store: Store, monkeypatch
) -> None:
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    f32 = _unfinished_f32(store)

    def refused(*_args: object) -> None:
        raise PermissionError(13, "Access is denied")

    with monkeypatch.context() as patched:
        patched.setattr(ModelArtifactService, "_promote", refused)
        with pytest.raises(TransferError):
            await store.install(V2)
    assert store.usable() == {}
    assert install_unfinished(store.core, f32)

    await store.install(V2)  # a finished install outranks every stopped one
    assert store.usable() == {V2: (True, True)}
    assert not install_unfinished(store.core, f32)
    assert not install_unfinished(store.core, artifact.parakeet_v2_reference())


async def test_a_leftover_entry_of_the_model_in_use_is_not_kept(
    store: Store, monkeypatch
) -> None:
    """The app stopped after selecting V2, before it removed the record."""
    from tldw_chatbook.Model_Artifacts import dependency_repair

    with monkeypatch.context() as patched:
        patched.setattr(dependency_repair, "_drop_unfinished", lambda *_args: None)
        await store.install(V2)
    v2 = artifact.parakeet_v2_reference()
    assert dependency_repair.install_unfinished(store.core, v2)

    f32 = _unfinished_f32(store)
    store.damage("altered")
    assert _only_repairs(store, await store.plan(V2)) is True
    await store.install(V2)

    assert store.usable() == {V2: (True, True)}
    assert dependency_repair.install_unfinished(store.core, f32)


async def test_a_record_that_cannot_be_read_is_not_replaced(
    store: Store, monkeypatch
) -> None:
    """Another program has it open; writing it anew would lose what it says."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    f32 = _unfinished_f32(store)
    record = store.core.locks_path.parent / "unfinished" / f"{f32.artifact_id}.json"
    real = Path.read_text

    def refused(path: Path, *args, **kwargs):
        if path == record:
            raise PermissionError(13, "in use by another program")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "read_text", refused)
        with pytest.raises(TransferError) as stopped:
            await store.install(V2)
    assert stopped.value.retryable
    assert store.usable() == {}
    assert install_unfinished(store.core, f32)


@pytest.mark.parametrize("contents", ["{", "[]", '{"roots": 5}', '{"roots": [5]}'])
async def test_a_damaged_record_does_not_stop_an_install(
    store: Store, monkeypatch, contents: str
) -> None:
    f32 = _unfinished_f32(store)
    record = store.core.locks_path.parent / "unfinished" / f"{f32.artifact_id}.json"
    record.write_text(contents, encoding="utf-8")
    assert _only_repairs(store, await store.plan(V2)) is False

    await store.install(V2)

    assert store.usable() == {V2: (True, True)}
    assert not record.exists()


# -- twelfth review of TASK-45163 --------------------------------------------------


async def _select_without_settling(store: Store, monkeypatch) -> None:
    """The app stopped after selecting V2, before it removed the record."""
    from tldw_chatbook.Model_Artifacts import dependency_repair

    with monkeypatch.context() as patched:
        patched.setattr(dependency_repair, "_drop_unfinished", lambda *_args: None)
        await store.install(V2)


async def test_a_record_left_behind_does_not_revive_an_older_install(
    store: Store, monkeypatch
) -> None:
    """Selecting V2 outranked the f32 install, whether or not the record went."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import (
        install_unfinished,
        remember_unfinished,
    )

    f32 = _unfinished_f32(store)
    await _select_without_settling(store, monkeypatch)
    assert store.usable() == {V2: (True, True)}
    assert not install_unfinished(store.core, f32)

    later = replace(f32, revision="a-later-version")
    remember_unfinished(store.core, later)
    assert install_unfinished(store.core, later)
    assert not install_unfinished(store.core, f32)


async def test_a_selected_model_that_is_gone_outranks_nothing(
    store: Store, monkeypatch
) -> None:
    """Its files were deleted by hand, and storing them again fails."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(artifact.parakeet_v2_reference()))
    f32 = _unfinished_f32(store)

    def refused(*_args: object) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(ModelArtifactService, "_promote", refused)
    with pytest.raises(TransferError):
        await store.install(V2)

    assert install_unfinished(store.core, f32)


async def test_a_choice_made_while_a_record_is_written_is_not_undone(
    store: Store, monkeypatch
) -> None:
    """The user picks an own folder while an install adds itself to the record."""
    from tldw_chatbook.Model_Artifacts import dependency_repair

    f32 = _unfinished_f32(store)
    reader = ModelArtifactService(store.core.locks_path.parent)
    choice = threading.Thread(
        target=dependency_repair.forget_unfinished, args=(reader, f32.artifact_id)
    )
    real = dependency_repair.atomic_write_json

    def choose_first(*args: object) -> None:
        choice.start()
        choice.join(1)  # enough to remove the record when nothing holds it back
        real(*args)

    monkeypatch.setattr(dependency_repair, "atomic_write_json", choose_first)
    dependency_repair.remember_unfinished(store.core, artifact.parakeet_v2_reference())
    choice.join(10)

    assert not choice.is_alive()
    assert not dependency_repair.install_unfinished(store.core, f32)


async def test_a_choice_counts_when_the_record_stays_in_use(store: Store) -> None:
    """Waiting for the record's lease has an end; the user's choice is made."""
    from tldw_chatbook.Model_Artifacts import dependency_repair

    f32 = _unfinished_f32(store)
    with ModelArtifactService(store.core.locks_path.parent)._unfinished_record_lease():
        dependency_repair.forget_unfinished(store.core, f32.artifact_id)

    assert not dependency_repair.install_unfinished(store.core, f32)


# -- thirteenth review of TASK-45163 -----------------------------------------------


async def test_a_stopped_reinstall_does_not_answer_an_older_install(
    store: Store, monkeypatch
) -> None:
    """V2 was in use, its files were deleted by hand, and storing it again stopped."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    v2, real = artifact.parakeet_v2_reference(), ModelArtifactService._promote
    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(v2))
    f32 = _unfinished_f32(store)

    def stop_after(self, staging: Path, destination: Path) -> None:
        real(self, staging, destination)
        raise OSError("the app stops here")

    with monkeypatch.context() as patched:
        patched.setattr(ModelArtifactService, "_promote", stop_after)
        with pytest.raises(TransferError):
            await store.install(V2)
    assert store.core.artifact_path(v2).is_dir()

    assert install_unfinished(store.core, f32)
    assert install_unfinished(store.core, v2)

    await store.install(V2)  # finished now, which does answer the other one
    assert store.usable() == {V2: (True, True)}
    assert not install_unfinished(store.core, f32)


# -- fourteenth review of TASK-45163 -----------------------------------------------


def _install_f32(store: Store, folder: Path):
    """V2 in f32, finished and in use, made of the files of the int8 install."""
    descriptor = artifact.ParakeetCatalog().descriptor(artifact.parakeet_v2_reference())
    f32 = replace(descriptor.reference, variant="f32")
    store.core.install(
        replace(descriptor, reference=f32, precision="f32"),
        _own_folder(store, folder, V2),
    )
    store.core.activate(f32)
    return f32


def _refuse_activation(*_args: object) -> None:
    raise ArtifactStateError("failed to acquire artifact activation leases")


def _in_use(store: Store) -> list[object]:
    return [
        item.descriptor.reference
        for item in store.core.list_installed()
        if item.active and item.descriptor is not None
    ]


async def test_a_stopped_reinstall_keeps_another_precision_from_taking_over(
    store: Store, tmp_path: Path
) -> None:
    """Lab repairs f32 without selecting it while another version is in use."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import (
        another_variant_active,
        install_unfinished,
    )

    v2 = artifact.parakeet_v2_reference()
    await store.install(V2)
    f32 = _install_f32(store, tmp_path / "f32")
    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(v2))
    store.damage("altered")
    store.server.serve(f"/v2/{VAD}", b"not the detector", etag='"x"')
    with pytest.raises(TransferError):
        await store.install(V2)
    assert store.core.artifact_path(v2).is_dir()

    assert _in_use(store) == [v2]
    assert another_variant_active(store.core, f32)
    assert not install_unfinished(store.core, f32)
    assert install_unfinished(store.core, v2)


async def test_a_model_in_use_works_once_its_files_are_back(
    store: Store, monkeypatch
) -> None:
    """Every file is there again, but the last step of the reinstall failed."""
    v2 = artifact.parakeet_v2_reference()
    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(v2))

    with monkeypatch.context() as patched:
        patched.setattr(ModelArtifactService, "activate", _refuse_activation)
        with pytest.raises(TransferError):
            await store.install(V2)

    assert managed_vad_ready(store.core)
    assert store.usable() == {V2: (True, True)}
    assert artifact.active_managed_parakeet_dir(V2, service=store.core) is not None
    assert _only_repairs(store, await store.plan(V2)) is False


async def test_a_finished_reinstall_answers_an_older_install(
    store: Store, monkeypatch
) -> None:
    """Also when the app stops before it removes the record."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(artifact.parakeet_v2_reference()))
    f32 = _unfinished_f32(store)

    await _select_without_settling(store, monkeypatch)

    assert not install_unfinished(store.core, f32)


async def test_a_stopped_reinstall_is_not_forgotten_for_a_later_install(
    store: Store, monkeypatch
) -> None:
    """The version in use drops out of the record only when it is finished."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    v2 = artifact.parakeet_v2_reference()
    await store.install(V2)
    shutil.rmtree(store.core.artifact_path(v2))
    with monkeypatch.context() as patched:
        patched.setattr(ModelArtifactService, "activate", _refuse_activation)
        with pytest.raises(TransferError):
            await store.install(V2)

    f32 = _unfinished_f32(store)

    assert install_unfinished(store.core, v2)
    assert install_unfinished(store.core, f32)


async def test_an_answered_install_stays_answered_when_the_model_in_use_is_gone(
    store: Store, monkeypatch
) -> None:
    """A record left behind says the same as one that was removed."""
    from tldw_chatbook.Model_Artifacts.dependency_repair import install_unfinished

    f32 = _unfinished_f32(store)
    await _select_without_settling(store, monkeypatch)
    shutil.rmtree(store.core.artifact_path(artifact.parakeet_v2_reference()))

    assert not install_unfinished(store.core, f32)
