"""Exercise the real private registry and owned-runtime deletion transactions."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.LLM_Management.test_llamacpp_runtime_bundle import make_bundle_archive
from tldw_chatbook.LLM_Management import llamacpp_runtimes as rt

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX private runtime storage"
)


def _add_custom(repository, path, *, revision):
    path.write_bytes(path.name.encode())
    path.chmod(0o700)
    return repository.register_custom(path, expected_revision=revision)


@contextmanager
def _live_runtime(repo, ref, *, server=True):
    use = repo.resolve_for_launch(ref)
    process = None
    try:
        use.prepare_spawn([] if server else None)
        process = subprocess.Popen(
            (sys.executable, "-c", "import time; time.sleep(60)"),
            start_new_session=True,
        )
        use.record_child(process.pid)
        yield use
    finally:
        if process is not None:
            process.terminate()
            process.wait(timeout=5)
        use.close()


def _context(model="a", settings="1"):
    return rt.QualificationContext(
        model_sha256=model * 64, settings_sha256=settings * 64
    )


def _qualify(repo, use, context, build, **guards):
    return repo.record_qualified(
        rt.RuntimeQualificationReceipt(
            ref=use.ref, context=context, build=build, claim_id=use.marker.claim_id
        ),
        expected_revision=repo.load().revision,
        **guards,
    )


def test_rollback_uses_the_retained_generation_for_the_named_context(tmp_path):
    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    a = _add_custom(repo, tmp_path / "build-a", revision=0)
    b = _add_custom(repo, tmp_path / "build-b", revision=1)
    context = _context()
    another_model = _context(model="b")
    another_tuning = _context(settings="2")
    repo.select_next(a, expected_revision=2)
    with _live_runtime(repo, a) as running_a:
        _qualify(repo, running_a, context, "b1")
    repo.select_next(b, expected_revision=repo.load().revision)

    # A failed B does not rotate history, so A is still available for this model and tuning.
    for different in (another_model, another_tuning):
        with pytest.raises(rt.RuntimeRegistryError, match="qualif"):
            repo.rollback(different, expected_revision=repo.load().revision)
    assert repo.load().selected == b
    assert repo.rollback(context, expected_revision=repo.load().revision).selected == a
    repo.select_next(b, expected_revision=repo.load().revision)

    with _live_runtime(repo, b) as running_b:
        _qualify(repo, running_b, context, "b2")
        qualified = _qualify(repo, running_b, context, "b2")
        assert [item.ref for item in qualified.history[0].receipts] == [b, a]
        restarted = rt.RuntimeRepository(repo.root)
        with pytest.raises(rt.RuntimeRegistryError, match="changed"):
            restarted.rollback(context, expected_revision=qualified.revision - 1)
        rolled_back = restarted.rollback(context, expected_revision=qualified.revision)
        assert rolled_back.selected == a
        assert [item.ref for item in rolled_back.history[0].receipts] == [b, a]
        assert not running_b.child_group_gone()


def test_qualification_rejects_probe_markers_and_stale_inference(tmp_path):
    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    ref = _add_custom(repo, tmp_path / "build-a", revision=0)
    context = _context()
    probe = repo.resolve_for_launch(ref)
    try:
        with pytest.raises(rt.RuntimeRegistryError, match="live"):
            _qualify(repo, probe, context, "b1")
    finally:
        probe.close()
    with _live_runtime(repo, ref, server=False) as probe:
        with pytest.raises(rt.RuntimeRegistryError, match="live"):
            _qualify(repo, probe, context, "b1")
    with _live_runtime(repo, ref) as use:
        with pytest.raises(rt.RuntimeRegistryError, match="changed"):
            _qualify(repo, use, context, "b1", is_current=lambda: False)
        stopped = rt.RuntimeQualificationReceipt(
            ref=ref, context=context, build="b1", claim_id=use.marker.claim_id
        )
        receipt = rt.RuntimeQualificationReceipt(
            ref=ref, context=context, build="b1", claim_id=str(uuid4())
        )
        with pytest.raises(rt.RuntimeRegistryError, match="live"):
            repo.record_qualified(receipt, expected_revision=repo.load().revision)
    with pytest.raises(rt.RuntimeRegistryError, match="live"):
        repo.record_qualified(stopped, expected_revision=repo.load().revision)
    assert repo.load().history == ()


def test_missing_custom_bytes_cannot_be_restored_by_rollback(tmp_path):
    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    external = tmp_path / "build-a"
    ref = _add_custom(repo, external, revision=0)
    context = _context()
    with _live_runtime(repo, ref) as use:
        _qualify(repo, use, context, "b1")
    before = repo.load()
    with pytest.raises(rt.RuntimeRegistryError, match="retained"):
        repo.unregister(ref, expected_revision=before.revision)
    external.unlink()
    with pytest.raises(rt.RuntimeRegistryError, match="unavailable"):
        repo.rollback(context, expected_revision=before.revision)
    assert repo.load().selected is None
    forgotten = repo.forget_history(context, expected_revision=before.revision)
    assert repo.unregister(ref, expected_revision=forgotten.revision).records == ()


def test_v1_registry_is_read_and_upgraded_on_a_write(tmp_path):
    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    ref = _add_custom(repo, tmp_path / "build-a", revision=0)
    registry = repo.root / "registry.json"
    old = json.loads(registry.read_text())
    old.pop("tombstones", None)
    old.update(version=1, qualification_contexts={})
    registry.write_text(json.dumps(old))
    assert repo.load().selected is None
    assert repo.select_next(ref, expected_revision=1).selected == ref
    assert json.loads(registry.read_text())["version"] == 2


@pytest.fixture
def managed_install(tmp_path, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_bundle as bundle
    from tldw_chatbook.LLM_Management import llamacpp_runtime_install as install

    pin, archive = make_bundle_archive(tmp_path)
    monkeypatch.setattr(bundle.ReleasePin, "host_supported", lambda _: True)

    async def download(_pin, destination, _cancel, on_bytes):
        shutil.copyfile(archive, destination)
        on_bytes(pin.archive_size)

    monkeypatch.setattr(install, "download_pinned_release", download)
    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    ref = install.RuntimeInstaller(repo, pins=(pin,)).install_release(
        pin.pin_id, Event(), lambda *_: None
    )
    directory = repo.root / "installs" / ref.runtime_id
    yield repo, ref, directory
    for child in directory.parent.iterdir():
        if not child.is_symlink() and child.is_dir():
            child.chmod(0o700)


def test_removal_requires_unused_unselected_unretained_exact_install(managed_install):
    repo, ref, directory = managed_install
    context = _context()
    a = _add_custom(
        repo, directory.parents[2] / "build-a", revision=repo.load().revision
    )
    repo.select_next(ref, expected_revision=repo.load().revision)
    with pytest.raises(rt.RuntimeRegistryError, match="Choose a different"):
        repo.remove_owned(ref, expected_revision=repo.load().revision)
    repo.select_next(None, expected_revision=repo.load().revision)
    with _live_runtime(repo, ref) as use:
        # Closing while the child may still be running leaves the durable lease.
        use.close()
        with pytest.raises(rt.RuntimeRegistryError, match="in use"):
            rt.RuntimeRepository(repo.root).remove_owned(
                ref, expected_revision=repo.load().revision
            )
        with pytest.raises(rt.RuntimeRegistryError, match="differs"):
            _qualify(repo, use, context, "b12345 (2222222)")
        _qualify(repo, use, context, "b12345 (1111111)")
    with _live_runtime(repo, a) as use:
        qualified = _qualify(repo, use, context, "b1")
    assert [receipt.ref for receipt in qualified.history[0].receipts] == [a, ref]
    with pytest.raises(rt.RuntimeRegistryError, match="retained"):
        repo.remove_owned(ref, expected_revision=repo.load().revision)
    forgotten = repo.forget_history(context, expected_revision=repo.load().revision)
    assert directory.is_dir()
    with pytest.raises(rt.RuntimeRegistryError, match="changed"):
        repo.remove_owned(ref, expected_revision=forgotten.revision - 1)
    forged = rt.RuntimeRef(runtime_id=ref.runtime_id, fingerprint="0" * 64)
    with pytest.raises(rt.RuntimeRegistryError, match="available"):
        repo.remove_owned(forged, expected_revision=forgotten.revision)
    removed = repo.remove_owned(ref, expected_revision=forgotten.revision)
    assert [row.ref for row in removed.records] == [a]
    assert removed.pending_removals == 0
    assert not directory.exists()
    with pytest.raises(rt.RuntimeRegistryError, match="available"):
        repo.resolve_for_launch(ref)


def test_removal_rejects_symlink_replacing_owned_generation(managed_install, tmp_path):
    repo, ref, directory = managed_install
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep").write_text("unrelated")
    directory.chmod(0o700)
    retained = directory.with_name("moved-aside")
    directory.rename(retained)
    directory.symlink_to(outside, target_is_directory=True)
    with pytest.raises(rt.RuntimeRegistryError, match="changed"):
        repo.remove_owned(ref, expected_revision=repo.load().revision)
    assert (outside / "keep").read_text() == "unrelated"
    assert directory.is_symlink()
    assert retained.is_dir()
    assert len(repo.load().records) == 1


@pytest.mark.parametrize("replace_member", [False, True])
def test_tombstone_recovers_partial_removal_without_following_links(
    managed_install, tmp_path, monkeypatch, replace_member
):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_removal as removal

    repo, ref, directory = managed_install
    outside = tmp_path / "unrelated"
    outside.write_text("keep")
    real_unlink = os.unlink

    class PowerLoss(BaseException):
        pass

    def interrupt(name, *args, **kwargs):
        real_unlink(name, *args, **kwargs)
        if name == "LICENSE" and kwargs.get("dir_fd") is not None:
            raise PowerLoss

    with monkeypatch.context() as patch:
        patch.setattr(
            removal, "os", SimpleNamespace(**(vars(os) | {"unlink": interrupt}))
        )
        with pytest.raises(PowerLoss):
            repo.remove_owned(ref, expected_revision=repo.load().revision)
    assert not (directory / "LICENSE").exists()
    assert (directory / "manifest.json").exists()
    assert repo.load().pending_removals == 1
    with pytest.raises(rt.RuntimeRegistryError, match="available"):
        repo.resolve_for_launch(ref)

    # Explicit recovery may read the previous revision after removal has started.
    # Neither it nor tombstone retry should grant launch authority.
    if replace_member:
        directory.chmod(0o700)
        (directory / "LICENSE").symlink_to(outside)
        directory.chmod(0o500)
    (repo.root / "registry.json").write_bytes(b"invalid")
    assert repo.recover().records == ()
    assert outside.read_text() == "keep"
    result = repo.reconcile_removals()
    assert result.pending_removals == int(replace_member)
    assert directory.exists() is replace_member
    if replace_member:
        assert (directory / "LICENSE").is_symlink()
        assert (directory / "manifest.json").is_file()
        # Permit teardown of this intentionally unremoved fixture directory.
        directory.chmod(0o700)


def test_launch_acquisition_and_removal_are_serialized(managed_install, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_removal as removal

    repo, ref, directory = managed_install
    ready = Event()
    release = Event()
    revision = repo.load().revision
    capture = removal.capture_removal

    def pause_after_removal_admission(root, record):
        result = capture(root, record)
        ready.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(removal, "capture_removal", pause_after_removal_admission)
    with ThreadPoolExecutor(max_workers=1) as pool:
        deleting = pool.submit(repo.remove_owned, ref, expected_revision=revision)
        try:
            assert ready.wait(timeout=5)
            with pytest.raises(rt.RuntimeRegistryError, match="busy"):
                rt.RuntimeRepository(repo.root).resolve_for_launch(ref)
        finally:
            release.set()
        assert deleting.result(timeout=5).pending_removals == 0
    assert not directory.exists()
    with pytest.raises(rt.RuntimeRegistryError, match="available"):
        repo.resolve_for_launch(ref)


def test_receipt_is_not_published_when_server_changes_during_registry_write(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Utils import private_paths

    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    ref = _add_custom(repo, tmp_path / "build-a", revision=0)
    current_identity = True
    original = private_paths.os.fsync

    def write_in_progress(fd):
        nonlocal current_identity
        original(fd)
        # The previous and watermark writes have finished. The primary file's
        # temp is open and flushed, but the receipt is not visible yet.
        if any(repo.root.glob(".registry.json.*.tmp")):
            current_identity = False

    with _live_runtime(repo, ref) as use:
        before = repo.load()
        monkeypatch.setattr(private_paths.os, "fsync", write_in_progress)
        with pytest.raises(
            rt.RuntimeRegistryError, match="changed during qualification"
        ):
            _qualify(repo, use, _context(), "b1", is_current=lambda: current_identity)
        assert repo.load().revision == before.revision
        assert repo.load().history == ()


def test_receipt_publication_holds_the_caller_authority_until_atomic_replace(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager
    from tldw_chatbook.Utils import private_paths

    repo = rt.RuntimeRepository(tmp_path / "runtimes")
    ref = _add_custom(repo, tmp_path / "build-a", revision=0)
    accepted = False
    replace = private_paths.os.replace

    @contextmanager
    def serialize_acceptance():
        nonlocal accepted
        accepted = True
        try:
            yield
        finally:
            accepted = False

    def replace_with_assertion(src, dst, **kwargs):
        if str(dst) == "registry.json":
            assert accepted, "The receipt was published outside the authority fence"
        return replace(src, dst, **kwargs)

    with _live_runtime(repo, ref) as use:
        monkeypatch.setattr(private_paths.os, "replace", replace_with_assertion)
        updated = _qualify(
            repo, use, _context(), "b1", publication_scope=serialize_acceptance
        )
    assert len(updated.history) == 1
    assert not accepted
