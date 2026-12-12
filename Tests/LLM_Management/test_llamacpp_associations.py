from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from tldw_chatbook.LLM_Management import llamacpp_associations as associations
from tldw_chatbook.LLM_Management.llamacpp_associations import (
    LlamaCppAssociation,
    LlamaCppAssociationConflict,
    LlamaCppAssociationError,
    LlamaCppAssociationRepository,
    resolve_association,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppLaunchProfileV1,
    LlamaCppProfileDocumentV1,
    LlamaCppTuning,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeCatalog,
    RuntimeRef,
    RuntimeView,
)
from tldw_chatbook.Model_Artifacts import ArtifactRef

MODEL = ArtifactRef("model", "a" * 40, "q4")
OTHER_MODEL = ArtifactRef("model", "b" * 40, "q4")
pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="private saved setup storage requires POSIX"
)


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    path.chmod(0o600)


def test_reopen_and_concurrent_edits_keep_exact_references(tmp_path):
    root = tmp_path / "setups"
    first = LlamaCppAssociationRepository(root)
    second = LlamaCppAssociationRepository(root)
    row = LlamaCppAssociation(
        MODEL, str(uuid4()), RuntimeRef(runtime_id=str(uuid4()), fingerprint="a" * 64)
    )
    assert first.load().revision == 0
    assert not root.exists()
    saved = first.remember(row, expected_revision=0)
    assert second.load() == saved
    with pytest.raises(LlamaCppAssociationConflict):
        second.remember(replace(row, model_ref=OTHER_MODEL), expected_revision=0)
    with pytest.raises(LlamaCppAssociationConflict):
        second.forget(MODEL, expected_revision=0)
    assert first.load() == saved

    payload = json.loads((root / "associations.json").read_bytes())
    assert set(payload) == {"version", "revision", "associations"}
    assert payload["associations"] == [
        {
            "model_ref": MODEL.to_dict(),
            "profile_id": row.profile_id,
            "runtime_ref": row.runtime_ref.model_dump(),
        }
    ]
    assert (root.stat().st_mode & 0o777) == 0o700
    assert all((path.stat().st_mode & 0o777) == 0o600 for path in root.iterdir())
    cleared = second.forget(MODEL, expected_revision=saved.revision)
    assert cleared.revision > saved.revision and cleared.associations == ()
    assert first.load() == cleared


def test_interrupted_commit_and_explicit_recovery_keep_revision_order(
    tmp_path, monkeypatch
):
    root = tmp_path / "setups"
    repo = LlamaCppAssociationRepository(root)
    row = LlamaCppAssociation(MODEL, None, None)
    saved = repo.remember(row, expected_revision=0)
    write = associations.atomic_private_write_bytes

    def interrupt_primary(path, *args, **kwargs):
        if path.name == "associations.json":
            raise OSError("synthetic interruption")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(associations, "atomic_private_write_bytes", interrupt_primary)
        with pytest.raises(LlamaCppAssociationError):
            repo.remember(replace(row, model_ref=OTHER_MODEL), expected_revision=1)
    assert repo.load() == saved
    with pytest.raises(LlamaCppAssociationError, match="readable"):
        repo.recover_previous()
    attempted = json.loads((root / "revision.json").read_bytes())["revision"]
    _write(root / "associations.json", b"broken")
    recovered = repo.recover_previous()
    assert recovered.revision > attempted
    assert recovered.associations == (row,)
    with pytest.raises(LlamaCppAssociationConflict):
        repo.forget(MODEL, expected_revision=attempted)


@pytest.mark.parametrize(
    "contents",
    [
        b'{"version":2,"revision":1,"associations":[]}',
        b'{"version":true,"revision":1,"associations":[]}',
        b'{"version":1,"version":1,"revision":1,"associations":[]}',
        b'{"version":1,"revision":1,"associations":[],"external":"/private/gguf"}',
        b" " * (256 * 1024 + 1),
    ],
)
def test_invalid_or_future_documents_are_preserved(tmp_path, contents):
    root = tmp_path / "setups"
    repo = LlamaCppAssociationRepository(root)
    row = LlamaCppAssociation(MODEL, None, None)
    repo.remember(row, expected_revision=0)
    primary = root / "associations.json"
    _write(primary, contents)
    with pytest.raises(LlamaCppAssociationError):
        repo.remember(row, expected_revision=1)
    assert primary.read_bytes() == contents
    if b'"version":2' in contents:
        with pytest.raises(LlamaCppAssociationError, match="newer"):
            repo.recover_previous()
        assert primary.read_bytes() == contents


def test_corrupt_watermark_and_unsafe_leaf_refuse_recovery(tmp_path):
    root = tmp_path / "setups"
    repo = LlamaCppAssociationRepository(root)
    repo.remember(LlamaCppAssociation(MODEL, None, None), expected_revision=0)
    primary = root / "associations.json"
    _write(primary, b"bad")
    watermark = root / "revision.json"
    _write(watermark, b"damaged")
    with pytest.raises(LlamaCppAssociationError):
        repo.recover_previous()
    assert primary.read_bytes() == b"bad"
    assert watermark.read_bytes() == b"damaged"
    primary.unlink()
    target = tmp_path / "unrelated"
    _write(target, b"untouched")
    primary.symlink_to(target)
    with pytest.raises(LlamaCppAssociationError):
        repo.recover_previous()
    assert primary.is_symlink() and target.read_bytes() == b"untouched"


def test_publication_refusal_preserves_the_committed_setup(tmp_path):
    repo = LlamaCppAssociationRepository(tmp_path / "setups")
    saved = repo.remember(LlamaCppAssociation(MODEL, None, None), expected_revision=0)

    @contextmanager
    def abandoned():
        if repo.root.is_dir():
            raise LlamaCppAssociationConflict("Draft changed")
        yield

    with pytest.raises(LlamaCppAssociationConflict, match="Draft changed"):
        repo.forget(
            MODEL, expected_revision=saved.revision, publication_scope=abandoned
        )
    assert repo.load() == saved


def test_missing_primary_needs_explicit_recovery(tmp_path):
    root = tmp_path / "setups"
    repo = LlamaCppAssociationRepository(root)
    row = LlamaCppAssociation(MODEL, None, None)
    first = repo.remember(row, expected_revision=0)
    revised = repo.remember(
        replace(row, model_ref=OTHER_MODEL), expected_revision=first.revision
    )
    primary = root / "associations.json"
    primary.unlink()
    with pytest.raises(LlamaCppAssociationError):
        repo.remember(row, expected_revision=0)
    restored = repo.recover_previous()
    assert restored.revision > revised.revision and restored.associations == (row,)


def test_resolution_uses_current_profile_and_exact_ready_owner_refs():
    runtime = RuntimeRef(runtime_id=str(uuid4()), fingerprint="a" * 64)
    view = RuntimeView(runtime, "registered", None, None)
    profile = LlamaCppLaunchProfileV1(
        str(uuid4()), "Renamed", LlamaCppTuning(context_size=1536)
    )
    row = LlamaCppAssociation(MODEL, profile.profile_id, runtime)
    profiles = LlamaCppProfileDocumentV1(1, 2, (profile,))
    runtimes = RuntimeCatalog(2, (view,), runtime)
    resolved = resolve_association(
        row, managed_models=frozenset({MODEL}), profiles=profiles, runtimes=runtimes
    )
    assert resolved.tuning == profile.tuning and resolved.unresolved == ()
    namesake = replace(profile, profile_id=str(uuid4()))
    new_runtime = RuntimeRef(runtime_id=str(uuid4()), fingerprint=runtime.fingerprint)
    different_shard_group = replace(MODEL, artifact_id="other-shard-group")
    other_models = frozenset(
        {OTHER_MODEL, replace(MODEL, variant="q8"), different_shard_group}
    )
    missing = resolve_association(
        row,
        managed_models=other_models,
        profiles=replace(profiles, profiles=(namesake,)),
        runtimes=replace(runtimes, records=(replace(view, ref=new_runtime),)),
    )
    assert missing.unresolved == ("model", "profile", "runtime")
    restored = resolve_association(
        row,
        managed_models=other_models | {MODEL},
        profiles=profiles,
        runtimes=runtimes,
    )
    assert restored == resolved
    changed = resolve_association(
        row,
        managed_models=frozenset({MODEL}),
        profiles=profiles,
        runtimes=replace(runtimes, records=(replace(view, status="changed"),)),
    )
    assert changed.unresolved == ("runtime",)
    defaults = resolve_association(
        LlamaCppAssociation(MODEL, None, None),
        managed_models=frozenset({MODEL}),
        profiles=profiles,
        runtimes=RuntimeCatalog(),
    )
    assert defaults.tuning == LlamaCppTuning() and defaults.unresolved == ()
