"""Verify explicit projector roles, source evidence and launch leases."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from Tests.Model_Artifacts.gguf_test_helpers import BOOL, MetadataFixture, make_gguf
from Tests.Model_Artifacts.test_service import artifact_file, descriptor
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    managed_gguf_choices,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_projector_sources import (
    ProjectorMode,
    ProjectorSelection,
    ProjectorSourceError,
    inspect_projector,
    observe_external_projector,
    projector_choices,
    projector_identity_is_current,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactFormat,
    ArtifactInUseError,
    ArtifactIntegrityError,
    ArtifactLeaseCancelledError,
    ArtifactLeaseTimeoutError,
    ArtifactOperationLease,
    ArtifactRef,
    ArtifactRole,
    InstalledArtifact,
    LeaseMode,
    ModelArtifactService,
    ProvenanceClass,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import MAX_PROJECTOR_BYTES

_REPOSITORY = "example/paired-gguf"
_COMMIT = "b" * 40


def _projector(name: str = "Vision projector") -> bytes:
    return make_gguf(
        architecture="clip",
        name=name,
        extra_metadata=(MetadataFixture("clip.has_vision_encoder", BOOL, True),),
    )


def _installed(descriptor_) -> InstalledArtifact:
    return InstalledArtifact(Path("/private/source"), descriptor_, False, False)


def _projector_descriptor(
    identity: str,
    revision: str = _COMMIT,
    repository: str = _REPOSITORY,
    **overrides,
):
    fields = {
        "reference": ArtifactRef(identity, revision, "bf16"),
        "role": ArtifactRole.DEPENDENCY,
        "consumer": "llamacpp-projector",
        "model_id": "Vision companion",
        "format": ArtifactFormat.GGUF,
        "precision": "bf16",
        "upstream_repository": repository,
        "upstream_revision": revision,
        "source_url": (
            f"https://huggingface.co/{repository}/resolve/{revision}/mmproj.gguf"
        ),
        "files": (artifact_file(_projector(), "projector.gguf"),),
    }
    return descriptor(**(fields | overrides))


def test_external_selection_binds_a_private_stamp_and_checks_the_exact_file(tmp_path):
    service = ModelArtifactService(tmp_path / "store")
    source = tmp_path / "private vision projector.gguf"
    payload = _projector()
    source.write_bytes(payload)
    before = source.stat()

    selection = observe_external_projector(source, service)
    assert selection.mode is ProjectorMode.EXTERNAL
    assert selection.external_path == source.resolve()
    assert selection.external_stamp is not None
    assert source.name not in repr(selection) and "external_stamp" not in repr(
        selection
    )
    with pytest.raises(ValueError, match="incomplete"):
        ProjectorSelection(ProjectorMode.EXTERNAL, external_path=source)
    with pytest.raises(ValueError, match="incomplete"):
        ProjectorSelection(
            ProjectorMode.UNSET,
            external_path=source,
            external_stamp=selection.external_stamp,
        )
    with pytest.raises(ValueError, match="conflicting"):
        replace(selection, managed_stamp=selection.external_stamp)
    managed_choice = ProjectorSelection(
        ProjectorMode.MANAGED,
        managed_ref=ArtifactRef("projector", _COMMIT, "bf16"),
        managed_stamp=selection.external_stamp,
    )
    assert "managed_stamp" not in repr(managed_choice)
    assert service.list_installed() == ()

    identity = inspect_projector(source, expected_stamp=selection.external_stamp)
    assert identity.path == source.resolve()
    assert identity.sha256 == hashlib.sha256(payload).hexdigest()
    assert identity.inode == before.st_ino
    assert projector_identity_is_current(identity)
    assert (
        source.read_bytes() == payload
        and source.stat().st_mtime_ns == before.st_mtime_ns
    )

    replacement = tmp_path / "replacement.gguf"
    replacement.write_bytes(payload)
    replacement.replace(source)
    with pytest.raises(ProjectorSourceError, match="changed") as error:
        inspect_projector(source, expected_stamp=selection.external_stamp)
    assert source.name not in str(error.value)
    assert not projector_identity_is_current(identity)


def test_projector_rejects_links_and_managed_path_aliases(tmp_path):
    service = ModelArtifactService(tmp_path / "store")
    source = tmp_path / "source.gguf"
    source.write_bytes(_projector())
    alias = tmp_path / "source-link.gguf"
    alias.symlink_to(source)
    with pytest.raises(ProjectorSourceError, match="unavailable"):
        observe_external_projector(alias, service)

    imported = service.import_local_projector(source)
    managed = service.artifact_path(imported.reference) / "projector.gguf"
    alias_root = tmp_path / "alias-root"
    alias_root.symlink_to(service.artifacts_path, target_is_directory=True)
    via_parent_alias = alias_root / managed.relative_to(service.artifacts_path)
    alternate_case = tmp_path / "STORE" / managed.relative_to(tmp_path / "store")
    aliases = [managed, via_parent_alias]
    if alternate_case.is_file():
        aliases.append(alternate_case)
    for path in aliases:
        with pytest.raises(ProjectorSourceError, match="managed picker") as error:
            observe_external_projector(path, service)
        assert str(path) not in str(error.value)


def test_managed_import_keeps_model_and_projector_roles_separate(tmp_path):
    service = ModelArtifactService(tmp_path / "store")
    source = tmp_path / "private-name.gguf"
    payload = _projector()
    source.write_bytes(payload)
    model = service.import_local_gguf(source)
    service.activate(model.reference)
    result = service.import_local_projector(source)
    repeated = service.import_local_projector(source)
    assert repeated.already_installed and repeated.reference == result.reference
    assert (
        result.reference != model.reference
        and result.reference.revision == model.reference.revision
    )

    installed = service.list_installed()
    assert tuple(choice.reference for choice in managed_gguf_choices(installed)) == (
        model.reference,
    )
    (choice,) = projector_choices(None, installed)
    assert choice.reference == result.reference and choice.evidence == "manual"
    projector = next(
        item.descriptor
        for item in installed
        if item.descriptor is not None and item.descriptor.reference == result.reference
    )
    assert projector.role is ArtifactRole.DEPENDENCY
    assert projector.consumer == "llamacpp-projector" and not projector.dependencies
    assert not projector.source_url
    assert source.name not in str(projector.to_dict())
    assert source.read_bytes() == payload

    with service.acquire_llamacpp_artifacts(None, result.reference) as leased:
        handle = leased.handle
        assert handle.closure == (result.reference,)
        assert handle.model_paths == () and handle.projector_path is not None
        assert "projector.gguf" not in repr(handle)
        identity = inspect_projector(
            handle.projector_path,
            expected_sha256=handle.projector_sha256,
            expected_size_bytes=handle.projector_size_bytes,
        )
        assert identity.sha256 == projector.files[0].sha256
        # Modify only the byte value. Size and GGUF structure stay admissible,
        # so the manifest digest supplies the distinction.
        assert handle.projector_path.read_bytes() == payload
        changed = bytearray(payload)
        changed[-1] ^= 1
        handle.projector_path.write_bytes(changed)
        with pytest.raises(ProjectorSourceError, match="digest"):
            inspect_projector(
                handle.projector_path,
                expected_sha256=handle.projector_sha256,
                expected_size_bytes=handle.projector_size_bytes,
            )
        assert not projector_identity_is_current(identity)


@pytest.mark.parametrize(
    "payload",
    [
        make_gguf(architecture="llama"),
        make_gguf(architecture="clip"),
        make_gguf(
            architecture="clip",
            extra_metadata=(MetadataFixture("clip.has_vision_encoder", BOOL, False),),
        ),
    ],
    ids=("text-model", "missing-encoder", "disabled-encoder"),
)
def test_projector_requires_clip_with_a_declared_encoder(tmp_path, payload):
    service = ModelArtifactService(tmp_path / "store")
    source = tmp_path / "source.gguf"
    source.write_bytes(payload)
    with pytest.raises(ProjectorSourceError, match="invalid"):
        observe_external_projector(source, service)
    with pytest.raises(ValueError, match="declared encoder"):
        service.import_local_projector(source)
    assert not service.list_installed()
    assert not tuple(service.staging_path.iterdir())


def test_size_and_cancellation_bound_inspection_and_import(tmp_path, monkeypatch):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llamacpp_projector_sources as sources,
    )

    service = ModelArtifactService(tmp_path / "store")
    source = tmp_path / "source.gguf"
    source.write_bytes(_projector())
    monkeypatch.setattr(sources, "_HASH_CHUNK_BYTES", 17)
    checks = iter((False, False, False, True))
    with pytest.raises(ProjectorSourceError, match="cancelled"):
        inspect_projector(source, cancelled=lambda: next(checks))

    with source.open("r+b") as stream:
        stream.truncate(MAX_PROJECTOR_BYTES + 1)
    with pytest.raises(ProjectorSourceError, match="invalid"):
        observe_external_projector(source, service)
    with pytest.raises(ArtifactIntegrityError, match="8 GiB"):
        service.import_local_projector(source)
    assert not service.list_installed()
    assert not tuple(service.staging_path.iterdir())


def test_suggestions_require_exact_reviewed_bundle_or_pinned_revision():
    same = _projector_descriptor("same")
    bundle = _projector_descriptor("bundle", "a" * 40)
    different_revision = _projector_descriptor("other-revision", "c" * 40)
    different_repository = _projector_descriptor(
        "other-repo", repository="another/gguf"
    )
    branch = _projector_descriptor("branch", "main")
    matching_title = _projector_descriptor(
        "filename-only",
        model_id="paired-gguf-mmproj",
        source_url="",
        license_id="unknown",
        license_url="",
        provenance=(ProvenanceClass.LOCAL_INTEGRITY_RECORDED,),
    )
    unverifiable_url = _projector_descriptor(
        "other-source", source_url=f"https://example.test/{_REPOSITORY}/mmproj.gguf"
    )
    redirected_source = _projector_descriptor(
        "redirected-source",
        source_url=f"https://huggingface.co/{_REPOSITORY}/resolve/{_COMMIT}/%2e%2e/mmproj.gguf",
    )
    untyped = _projector_descriptor("untyped", consumer="unassigned")
    extra_file = _projector_descriptor(
        "extra-file",
        files=(
            artifact_file(_projector(), "mmproj.gguf"),
            artifact_file(b"x", "extra.txt"),
        ),
    )
    unsafe_label = _projector_descriptor("private-label", model_id="/absolute/secret")
    unavailable = _projector_descriptor("unavailable")
    model = descriptor(
        reference=ArtifactRef("model", _COMMIT, "bf16"),
        format=ArtifactFormat.GGUF,
        precision="bf16",
        upstream_repository=_REPOSITORY,
        upstream_revision=_COMMIT,
        source_url=f"https://huggingface.co/{_REPOSITORY}/resolve/{_COMMIT}/model.gguf",
        files=(artifact_file(make_gguf(architecture="llama"), "model.gguf"),),
        dependencies=(bundle.reference,),
    )
    inventory = tuple(
        map(
            _installed,
            (
                same,
                bundle,
                different_revision,
                different_repository,
                branch,
                matching_title,
                unverifiable_url,
                redirected_source,
                untyped,
                extra_file,
                unsafe_label,
            ),
        )
    ) + (replace(_installed(unavailable), error="unavailable"),)
    choices = projector_choices(model, inventory)
    evidence = {choice.reference: choice.evidence for choice in choices}
    assert choices[0].reference == bundle.reference
    assert {choice.reference for choice in choices[1:3]} == {
        same.reference,
        unsafe_label.reference,
    }
    assert evidence == {
        bundle.reference: "bundle",
        same.reference: "same_revision",
        unsafe_label.reference: "same_revision",
        different_revision.reference: "manual",
        different_repository.reference: "manual",
        branch.reference: "manual",
        matching_title.reference: "manual",
        unverifiable_url.reference: "manual",
        redirected_source.reference: "manual",
    }
    assert all("absolute/secret" not in choice.label for choice in choices)
    assert len({choice.label for choice in choices}) == len(choices)
    assert all(
        choice.evidence == "manual" for choice in projector_choices(None, inventory)
    )


def _install_model_shards(service, tmp_path, *, names, dependencies=()):
    source = tmp_path / "shards"
    source.mkdir()
    payload = make_gguf(architecture="llama")
    for name in names:
        (source / name).write_bytes(payload)
    model = descriptor(
        reference=ArtifactRef("model", _COMMIT, "q4"),
        format=ArtifactFormat.GGUF,
        precision="q4",
        files=tuple(artifact_file(payload, name) for name in names),
        dependencies=dependencies,
    )
    service.install(model, source)
    service.activate(model.reference)
    return model.reference


def test_union_orders_manifest_shards_and_deduplicates_a_bundled_projector(tmp_path):
    service = ModelArtifactService(tmp_path / "store", lease_timeout_seconds=0.2)
    source = tmp_path / "projector.gguf"
    source.write_bytes(_projector())
    projector = service.import_local_projector(source).reference
    names = ("model-00002-of-00002.gguf", "model-00001-of-00002.gguf")
    model = _install_model_shards(
        service, tmp_path, names=names, dependencies=(projector,)
    )

    lease = service.acquire_llamacpp_artifacts(model, projector)
    assert lease.handle.closure == tuple(sorted((model, projector)))
    assert tuple(path.name for path in lease.handle.model_paths) == tuple(sorted(names))
    with pytest.raises(ArtifactInUseError):
        service.delete(model)
    with pytest.raises(ArtifactInUseError):
        service.delete(projector)
    lease.close()
    lease.close()

    (service.artifact_path(model) / "extra-00003-of-00003.gguf").write_bytes(b"x")
    with pytest.raises(ArtifactIntegrityError, match="unavailable"):
        service.acquire_llamacpp_artifacts(model, projector)
    service.delete(model)
    service.delete(projector)
    with pytest.raises(ArtifactIntegrityError, match="projector is unavailable"):
        service.acquire_llamacpp_artifacts(None, projector)


@pytest.mark.parametrize(
    "names",
    [
        ("model-00002-of-00002.gguf",),
        ("model-00001-of-00002.gguf", "different-00002-of-00002.gguf"),
        ("model-00001-of-00065.gguf",),
    ],
)
def test_incomplete_or_ambiguous_shards_are_refused(tmp_path, names):
    service = ModelArtifactService(tmp_path / "store")
    model = _install_model_shards(service, tmp_path, names=names)
    with pytest.raises(ArtifactIntegrityError, match="shard group"):
        service.acquire_llamacpp_artifacts(model, None)
    service.delete(model)


def test_union_contended_or_cancelled_releases_earlier_keys(tmp_path):
    service = ModelArtifactService(tmp_path / "store", lease_timeout_seconds=0.1)
    source = tmp_path / "projector.gguf"
    source.write_bytes(_projector())
    projector = service.import_local_projector(source).reference
    model = _install_model_shards(service, tmp_path, names=("model.gguf",))
    first, later = sorted((model, projector))
    with ArtifactOperationLease(
        service.locks_path, later.lease_key(), LeaseMode.EXCLUSIVE
    ):
        with pytest.raises(ArtifactLeaseTimeoutError):
            service.acquire_llamacpp_artifacts(model, projector)
    checks = iter((False, False, True))
    with pytest.raises(ArtifactLeaseCancelledError):
        service.acquire_llamacpp_artifacts(
            model, projector, cancelled=lambda: next(checks)
        )
    service.delete(first)
    service.delete(later)
