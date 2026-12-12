"""Verify lasting model protection for registered local server processes."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from Tests.Model_Artifacts.test_service import installed_root_and_dependency
from tldw_chatbook.Model_Artifacts.service import (
    ArtifactInUseError,
    ArtifactPathError,
    ArtifactRemovalAvailability,
    ArtifactStateError,
    ModelArtifactService,
)

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="registry pins require POSIX private paths"
)


def test_durable_claim_protects_exact_closure_after_lease_closes(tmp_path):
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    writer, root, dependency = installed_root_and_dependency(tmp_path)
    sibling = ModelArtifactService(writer.locks_path.parent)
    writer.activate(root.reference)
    with writer.acquire(root.reference) as leased:
        pin = writer.pin_local_server_artifacts(leased, ProcessPin.begin())

    try:
        for reference in (root.reference, dependency.reference):
            assert (
                sibling.probe_removal_availability(reference)
                is ArtifactRemovalAvailability.BUSY
            )
            with pytest.raises(ArtifactInUseError):
                sibling.delete(reference)
            assert sibling.artifact_path(reference).is_dir()
    finally:
        pin.close()

    assert (
        sibling.probe_removal_availability(dependency.reference)
        is ArtifactRemovalAvailability.AVAILABLE
    )
    sibling.delete(dependency.reference)
    assert not sibling.artifact_path(dependency.reference).exists()


def test_corrupt_claim_refuses_artifact_mutation(tmp_path):
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    writer, root, _ = installed_root_and_dependency(tmp_path)
    writer.activate(root.reference)
    marker = ProcessPin.begin()
    with writer.acquire(root.reference) as leased:
        writer.pin_local_server_artifacts(leased, marker)
    claim = writer.locks_path / "local-server-claims" / f"{marker.claim_id}.json"
    claim.write_text('{"version": 1, "version": 1}', encoding="utf-8")

    with pytest.raises(ArtifactStateError):
        writer.delete(root.reference)
    assert writer.artifact_path(root.reference).is_dir()
    assert claim.read_text(encoding="utf-8") == '{"version": 1, "version": 1}'


def test_child_publication_updates_exact_marker_and_close_clears_it(tmp_path):
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    service, root, dependency = installed_root_and_dependency(tmp_path)
    service.activate(root.reference)
    marker = ProcessPin.begin()
    with service.acquire(root.reference) as leased:
        pin = service.pin_local_server_artifacts(leased, marker)
        try:
            claim = (
                service.locks_path / "local-server-claims" / f"{marker.claim_id}.json"
            )
            child_marker = marker.with_child(os.getpid())
            pin.record_child(child_marker)
            recorded = json.loads(claim.read_text(encoding="utf-8"))
            assert recorded["process"] == child_marker.model_dump(mode="json")
            assert recorded["references"] == [
                item.to_dict()
                for item in sorted((root.reference, dependency.reference))
            ]
            assert claim.stat().st_mode & 0o077 == 0
        finally:
            pin.close()
            pin.close()
    assert not claim.exists()


def test_consume_source_cannot_move_installed_artifact_payload(tmp_path):
    service, root, dependency = installed_root_and_dependency(tmp_path)
    installed = service.artifact_path(dependency.reference)
    candidate_ref = replace(root.reference, revision="other-revision")
    candidate = replace(
        root,
        reference=candidate_ref,
        files=dependency.files,
        expected_installed_bytes=dependency.expected_installed_bytes,
    )

    with pytest.raises(ArtifactPathError):
        service.install(
            candidate, installed, consume_source=True, declared_files_only=True
        )
    assert (installed / dependency.files[0].path).read_bytes() == b"dependency"


def test_model_claims_are_device_local_backup_state(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
        DiscoverySelections,
        StorageItem,
    )
    from tldw_chatbook.Model_Artifacts import recovery
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    data = tmp_path / "profile"
    service = ModelArtifactService(data / "models" / "managed")
    claims = service.locks_path / "local-server-claims"
    claims.mkdir(mode=0o700)
    marker = ProcessPin.begin()
    claim = claims / f"{marker.claim_id}.json"
    claim.write_text(marker.model_dump_json(), encoding="utf-8")
    owner = recovery._Artifacts("models.artifacts")
    config = {
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(
            tmp_path / "config.toml", "test", DiscoverySelections()
        )
    }
    monkeypatch.setattr(recovery, "user_data_dir", lambda _: data)
    rows = {item.path: item for item in owner.discover(config)}
    assert rows[claims].status == "intentionally_excluded"
    assert claim not in rows
    foreign = StorageItem(
        owner.owner_id,
        "forged-claim",
        claim,
        "included",
        (),
        metadata=replace(
            rows[claims].metadata,
            relative_path=f"managed/locks/local-server-claims/{claim.name}",
            kind="file",
        ),
    )
    topology = {
        foreign.logical_id: (
            foreign.metadata.root_id,
            foreign.metadata.parent_id,
            foreign.metadata.relative_path,
            foreign.metadata.kind,
        )
    }
    assert owner.validate_restore_dependencies(foreign, claim, {}, topology=topology)


def test_live_local_server_blocks_bulk_replacement_of_exact_model(tmp_path):
    from Tests.Model_Artifacts.test_service import artifact_file, descriptor
    from tldw_chatbook.Model_Artifacts.local_server_pins import (
        require_idle_for_replacement,
    )
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    service = ModelArtifactService(tmp_path / "profile" / "models" / "managed")
    source = tmp_path / "source"
    source.mkdir()
    payload = b"model"
    (source / "model.onnx").write_bytes(payload)
    item = descriptor(files=(artifact_file(payload),))
    service.install(item, source)
    service.activate(item.reference)
    with service.acquire(item.reference) as leased:
        pin = service.pin_local_server_artifacts(leased, ProcessPin.begin())

    try:
        model = service.artifact_path(item.reference)
        sibling = model.with_name("other-variant")
        require_idle_for_replacement((sibling / "model.onnx",))
        for affected in (model / "model.onnx", model.parents[3], model.parents[4]):
            with pytest.raises(
                ArtifactStateError, match="model_local_server_artifact_in_use"
            ):
                require_idle_for_replacement((affected,))
    finally:
        pin.close()

    require_idle_for_replacement((model,))


@pytest.mark.parametrize("typed_projector", (False, True))
def test_orphaned_server_claim_waits_for_real_process_exit(
    tmp_path, monkeypatch, typed_projector
):
    import subprocess
    import sys
    import time

    from Tests.Model_Artifacts.gguf_test_helpers import BOOL, MetadataFixture, make_gguf
    from tldw_chatbook.Utils import local_process_pins

    # Stable synthetic host evidence makes this exercise real process identity
    # even in sandboxes that deny native machine/boot metadata reads.
    monkeypatch.setattr(
        local_process_pins, "_machine_boot", lambda: ("a" * 64, "b" * 64)
    )
    if typed_projector:
        service = ModelArtifactService(tmp_path / "store")
        model = tmp_path / "model.gguf"
        model.write_bytes(make_gguf(architecture="llama"))
        reference = service.import_local_gguf(model).reference
        projector = tmp_path / "projector.gguf"
        projector.write_bytes(
            make_gguf(
                architecture="clip",
                extra_metadata=(
                    MetadataFixture("clip.has_vision_encoder", BOOL, True),
                ),
            )
        )
        references = (reference, service.import_local_projector(projector).reference)
    else:
        service, root, _ = installed_root_and_dependency(tmp_path)
        reference = root.reference
        references = (reference,)
    service.activate(reference)
    store = service.locks_path.parent
    child = subprocess.Popen(  # noqa: S603 - owned Python fixture
        (sys.executable, "-c", "import sys; sys.stdin.buffer.read()"),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    script = r"""
import sys
from pathlib import Path
from tldw_chatbook.Model_Artifacts.service import ArtifactRef, ModelArtifactService
from tldw_chatbook.Utils import local_process_pins

local_process_pins._machine_boot = lambda: ("a" * 64, "b" * 64)
store, child, *reference = sys.argv[1:]
service = ModelArtifactService(Path(store))
model = ArtifactRef(*reference[:3])
lease = (
    service.acquire_llamacpp_artifacts(model, ArtifactRef(*reference[3:]))
    if len(reference) == 6
    else service.acquire(model)
)
with lease as leased:
    marker = local_process_pins.ProcessPin.begin()
    pin = service.pin_local_server_artifacts(leased, marker)
    pin.record_child(marker.with_child(int(child)))
"""
    try:
        launcher = subprocess.run(  # noqa: S603 - owned Python fixture
            (
                sys.executable,
                "-c",
                script,
                str(store),
                str(child.pid),
                *(part for ref in references for part in ref.to_dict().values()),
            ),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert launcher.returncode == 0, launcher.stderr
        assert child.poll() is None
        (marker,) = (service.locks_path / "local-server-claims").glob("*.json")
        payload = json.loads(marker.read_bytes())
        assert set(payload["process"]) >= {"child_pid", "owner_pid"}
        assert payload["process"]["child_pid"] == child.pid
        if typed_projector:
            assert payload["references"] == [
                ref.to_dict() for ref in sorted(references)
            ]
        else:
            assert reference.to_dict() in payload["references"]
        for ref in references:
            with pytest.raises(ArtifactInUseError):
                service.delete(ref)
    finally:
        child.communicate(timeout=5)

    deadline = time.monotonic() + 5
    while (
        not local_process_pins.child_group_absent(child.pid)
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert local_process_pins.child_group_absent(child.pid)
    for ref in references:
        service.delete(ref)
        assert not service.artifact_path(ref).exists()


def test_download_publication_respects_an_exact_durable_model_claim(tmp_path):
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    service, root, dependency = installed_root_and_dependency(tmp_path)
    service.activate(root.reference)
    with service.acquire(root.reference) as leased:
        pin = service.pin_local_server_artifacts(leased, ProcessPin.begin())

    installed = service.artifact_path(dependency.reference)
    # Simulate missing installed bytes despite a still-owned process.
    installed.rename(tmp_path / "displaced")
    stage = service._download_stage_for(dependency, create=True)
    assert stage is not None
    for info in dependency.files:
        payload = stage.payload / info.path
        payload.parent.mkdir(parents=True, exist_ok=True)
        payload.write_bytes((tmp_path / "displaced" / info.path).read_bytes())

    try:
        with pytest.raises(ArtifactInUseError):
            service._finalize_download_stage(dependency, stage)
        assert not installed.exists()
    finally:
        pin.close()
    assert service._finalize_download_stage(dependency, stage) == dependency.reference
