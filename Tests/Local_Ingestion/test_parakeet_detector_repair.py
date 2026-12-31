"""An install puts a damaged voice detector right, and nothing else does (TASK-45163).

The detector is shared by every managed Parakeet model. The repair belongs to
the install itself: it needs proof of damage, runs only after the user agreed
to the plan, and leaves the models that share the detector usable.
"""

from __future__ import annotations

import asyncio
import sys
import threading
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
from tldw_chatbook.Model_Artifacts.download_control import DownloadControl
from tldw_chatbook.Model_Artifacts.model_browser_state import install_failure_message
from tldw_chatbook.Model_Artifacts.service import ModelArtifactService
from tldw_chatbook.STT.parakeet_sources import managed_vad_ready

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

    def contents(self) -> dict[str, bytes]:
        return {
            path.relative_to(self.detector).as_posix(): path.read_bytes()
            for path in sorted(self.detector.rglob("*"))
        }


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
        await store.plan(V2)
    finally:
        kernel.CloseHandle(handle)

    assert (store.contents(), store.usable()) == before


@pytest.mark.parametrize("name", [VAD, "manifest.json"])
async def test_a_detector_that_cannot_be_read_is_not_replaced(
    store: Store, name: str, monkeypatch
) -> None:
    """The same on every platform, through the plan and the install."""
    await store.install(V2)
    before = store.contents(), store.usable()
    real_open = Path.open

    def refused(path: Path, *args, **kwargs):
        if path == store.detector / name:
            raise PermissionError(13, "in use by another program")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", refused)
        report = await store.plan(V2)

    vad = artifact.parakeet_vad_reference()
    planned = {entry.ref: entry.already_installed for entry in report.entries}
    # A manifest nobody can read is not in the store's list, as for any artifact.
    assert planned[vad] is (name == VAD)
    assert (store.contents(), store.usable()) == before


async def test_a_detector_in_use_says_so(store: Store) -> None:
    await store.install(V2)
    with store.core.acquire(artifact.parakeet_v2_reference()):
        store.damage("altered")
        report = await store.plan(V2)
        with pytest.raises(TransferError) as caught:
            await store.install(V2, report)
        message = install_failure_message(caught.value, model_label="Parakeet v2")
        assert "in use" in message
        assert store.usable() == {V2: (True, True)}

    await store.install(V2, report)
    assert managed_vad_ready(store.core)
