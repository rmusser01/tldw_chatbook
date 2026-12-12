from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest

from Tests.LLM_Management.test_llamacpp_profile_comparison import (
    make_valid_comparison_result,
)
from tldw_chatbook.LLM_Management import llamacpp_comparison_store as storage
from tldw_chatbook.LLM_Management.llamacpp_comparison_store import (
    ComparisonConflict,
    ComparisonRepository,
    ComparisonStoreError,
)
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    ComparisonError,
    ComparisonSubmission,
)
from tldw_chatbook.Utils import private_paths

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="private comparison history requires POSIX"
)


def _private_write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)
    path.chmod(0o600)


def test_catalog_retains_newest_twenty_by_insertion_and_reopens(tmp_path):
    root = tmp_path / "comparisons"
    repo = ComparisonRepository(root)
    assert repo.list().revision == 0
    assert not root.exists()

    records = [make_valid_comparison_result(str(uuid4())) for _ in range(21)]
    for record in records:
        submission = ComparisonSubmission()
        catalog = repo.publish(record, submission)
        assert submission.published

    view = ComparisonRepository(root).list()
    assert view == catalog
    assert view.revision == 21
    assert tuple(record.result_id for record in view.results) == tuple(
        record.result_id for record in reversed(records[1:])
    )
    assert root.stat().st_mode & 0o777 == 0o700
    assert {path.name for path in root.iterdir()} == {"results.lock", "results.json"}
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in root.iterdir())
    payload = (root / "results.json").read_bytes()
    assert len(payload) <= 512 * 1024
    assert set(json.loads(payload)) == {"revision", "results", "version"}


def test_exact_replay_is_idempotent_and_deletion_uses_displayed_revision(tmp_path):
    repo = ComparisonRepository(tmp_path / "comparisons")
    record = make_valid_comparison_result()
    first_submission = ComparisonSubmission()
    first = repo.publish(record, first_submission)
    second = repo.publish(make_valid_comparison_result(), ComparisonSubmission())

    assert repo.publish(record, first_submission) == second
    retry = ComparisonSubmission()
    assert repo.publish(record, retry) == second
    assert retry.published
    differently = record.model_copy(update={"model_sha256": "f" * 64})
    with pytest.raises(ComparisonConflict):
        repo.publish(differently, ComparisonSubmission())
    with pytest.raises(ComparisonConflict):
        repo.delete(record.result_id, expected_revision=first.revision)
    assert repo.list() == second

    removed = repo.delete(UUID(record.result_id), expected_revision=second.revision)
    assert removed.revision == second.revision + 1
    assert removed.results == second.results[:1]
    assert repo.delete(record.result_id, expected_revision=removed.revision) == removed
    assert ComparisonRepository(repo.root).list() == removed


def test_concurrent_publishers_preserve_both_results_and_stale_delete_loses(tmp_path):
    root = tmp_path / "comparisons"
    records = [make_valid_comparison_result(), make_valid_comparison_result()]
    start = Barrier(2)

    def publish(record):
        start.wait(timeout=5)
        return ComparisonRepository(root).publish(record, ComparisonSubmission())

    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(publish, records))

    repo = ComparisonRepository(root)
    assert sorted(row.revision for row in receipts) == [1, 2]
    before = repo.list()
    assert {row.result_id for row in before.results} == {
        row.result_id for row in records
    }

    def delete(record):
        start.wait(timeout=5)
        try:
            return ComparisonRepository(root).delete(
                record.result_id, expected_revision=before.revision
            )
        except ComparisonConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(delete, records))
    assert receipts.count(None) == 1
    after = repo.list()
    assert after in receipts and after.revision == 3
    assert len(after.results) == 1


def test_catalog_honors_a_lock_held_by_another_process(tmp_path, monkeypatch):
    root = tmp_path / "comparisons"
    repo = ComparisonRepository(root)
    existing = repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    script = (
        "import fcntl, sys\n"
        "with open(sys.argv[1]) as stream:\n"
        "    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)\n"
        "    print('locked', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    monkeypatch.setattr(storage, "_LOCK_TIMEOUT", 0.05)
    with subprocess.Popen(
        [sys.executable, "-c", script, str(root / "results.lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(child.stdout, selectors.EVENT_READ)
                assert ready.select(timeout=5)
            assert child.stdout.readline() == "locked\n"
            with pytest.raises(ComparisonStoreError, match="busy"):
                repo.publish(make_valid_comparison_result(), ComparisonSubmission())
        finally:
            child.stdin.close()
    assert child.returncode == 0
    assert repo.list() == existing


@pytest.mark.parametrize(
    "payload",
    [
        b'{"version":2,"revision":1,"results":[]}',
        b'{"version":true,"revision":1,"results":[]}',
        b'{"version":1,"version":1,"revision":1,"results":[]}',
        b'{"version":1,"revision":1,"results":[],"extra":"private"}',
        b'{"version":1,"revision":1,"results":[{"path":"/private/result"}]}',
        b'{"version":1,"revision":true,"results":[]}',
        b'{"version":1,"revision":0,"results":[]}',
        b" " * (512 * 1024 + 1),
    ],
)
def test_malformed_or_future_catalog_is_preserved(tmp_path, payload):
    root = tmp_path / "comparisons"
    root.mkdir(mode=0o700)
    path = root / "results.json"
    _private_write(path, payload)
    repo = ComparisonRepository(root)

    with pytest.raises(ComparisonStoreError) as error:
        repo.list()
    assert "/private/result" not in str(error.value)
    with pytest.raises(ComparisonStoreError):
        repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    with pytest.raises(ComparisonStoreError):
        repo.delete(str(uuid4()), expected_revision=1)
    assert path.read_bytes() == payload


def test_rejects_duplicate_ids_and_records_over_the_limits(tmp_path, monkeypatch):
    root = tmp_path / "comparisons"
    repo = ComparisonRepository(root)
    record = make_valid_comparison_result()
    repo.publish(record, ComparisonSubmission())
    path = root / "results.json"
    original = path.read_bytes()
    doc = json.loads(original)
    doc["results"] *= 2
    duplicates = json.dumps(doc).encode()
    _private_write(path, duplicates)
    with pytest.raises(ComparisonStoreError, match="damaged"):
        repo.list()
    assert path.read_bytes() == duplicates

    doc["results"] = [
        dict(doc["results"][0], result_id=str(uuid4())) for _ in range(21)
    ]
    oversized = json.dumps(doc).encode()
    _private_write(path, oversized)
    with pytest.raises(ComparisonStoreError, match="damaged"):
        repo.list()
    assert path.read_bytes() == oversized

    _private_write(path, original)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_MAX_CATALOG_BYTES", len(original) + 1)
        with pytest.raises(ComparisonStoreError, match="limit"):
            repo.publish(make_valid_comparison_result(), ComparisonSubmission())
        assert path.read_bytes() == original

    monkeypatch.setattr(storage, "_MAX_RESULT_BYTES", 1)
    with pytest.raises(ComparisonStoreError, match="limit"):
        repo.list()
    with pytest.raises(ComparisonStoreError, match="limit"):
        repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    assert path.read_bytes() == original


def test_unvalidated_or_invalid_result_cannot_create_history(tmp_path):
    root = tmp_path / "comparisons"
    repo = ComparisonRepository(root)
    submission = ComparisonSubmission()
    invalid = make_valid_comparison_result().model_copy(update={"cache_prompt": True})

    with pytest.raises(ComparisonStoreError, match="Invalid comparison result"):
        repo.publish(invalid, submission)
    assert not submission.published and not root.exists()


@pytest.mark.parametrize("link", ["directory", "result-symlink", "result-hardlink"])
def test_private_history_rejects_linked_roots_and_results(tmp_path, link):
    root = tmp_path / "comparisons"
    target_dir = tmp_path / "outside"
    target_dir.mkdir(mode=0o700)
    target = target_dir / "results.json"
    _private_write(target, b"untouched")
    if link == "directory":
        root.symlink_to(target_dir, target_is_directory=True)
    else:
        root.mkdir(mode=0o700)
        path = root / "results.json"
        if link == "result-symlink":
            path.symlink_to(target)
        else:
            path.hardlink_to(target)
    repo = ComparisonRepository(root)
    with pytest.raises(ComparisonStoreError, match="unavailable"):
        repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    assert target.read_bytes() == b"untouched"
    assert tuple(target_dir.iterdir()) == (target,)


def test_cancel_during_temporary_write_cannot_publish_or_prune(tmp_path, monkeypatch):
    repo = ComparisonRepository(tmp_path / "comparisons")
    previous = repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    submission = ComparisonSubmission()
    write = storage.atomic_private_write_bytes

    def cancel_before_write(path, payload, **kwargs):
        assert submission.cancel()
        return write(path, payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_private_write_bytes", cancel_before_write)
        with pytest.raises(ComparisonError):
            repo.publish(make_valid_comparison_result(), submission)
    assert not submission.published
    assert repo.list() == previous
    assert {path.name for path in repo.root.iterdir()} == {
        "results.json",
        "results.lock",
    }


@pytest.mark.parametrize("stage", ["before_replace", "at_replace", "after_replace"])
def test_recognizes_only_an_exact_commit_after_write_failure(
    tmp_path, monkeypatch, stage
):
    repo = ComparisonRepository(tmp_path / "comparisons")
    first = repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    submission = ComparisonSubmission()
    result = make_valid_comparison_result()
    write = storage.atomic_private_write_bytes
    replace = os.replace

    def fail_write(*args, **kwargs):
        if stage == "after_replace":
            write(*args, **kwargs)
        raise OSError("simulated failed write")

    def fail_replace(source, destination, **kwargs):
        replace(source, destination, **kwargs)
        if destination == "results.json":
            raise OSError("simulated failed replace receipt")

    with monkeypatch.context() as patch:
        if stage == "at_replace":
            patch.setattr(private_paths.os, "replace", fail_replace)
        else:
            patch.setattr(storage, "atomic_private_write_bytes", fail_write)
        if stage == "before_replace":
            with pytest.raises(ComparisonStoreError, match="unavailable"):
                repo.publish(result, submission)
            assert not submission.published
            assert repo.list() == first
            return
        committed = repo.publish(result, submission)

    assert submission.published and not submission.cancel()
    assert committed.revision == first.revision + 1
    assert committed.results == (result, *first.results)
    assert repo.list() == committed


def test_atomic_replacement_refuses_a_changed_catalog_target(tmp_path, monkeypatch):
    repo = ComparisonRepository(tmp_path / "comparisons")
    repo.publish(make_valid_comparison_result(), ComparisonSubmission())
    write = storage.atomic_private_write_bytes
    submission = ComparisonSubmission()

    def replace_target(path, payload, **kwargs):
        path.rename(path.with_suffix(".old"))
        _private_write(path, b"new owner")
        return write(path, payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_private_write_bytes", replace_target)
        with pytest.raises(ComparisonStoreError, match="unavailable"):
            repo.publish(make_valid_comparison_result(), submission)
    assert not submission.published
    assert (repo.root / "results.json").read_bytes() == b"new owner"
