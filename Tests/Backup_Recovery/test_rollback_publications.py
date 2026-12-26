"""Which restored folders a later rollback leaves alone or takes apart (TASK-48975).

TASK-49612 added the review folder of restored voice files.

Pure classification over small stand-ins; the real service runs are in
``test_rollback_restored_run_files.py``. A folder that stays unchanged in the
evidence meets the rollback's existing refusals.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import later_rollback, staging
from tldw_chatbook.Backup_Recovery.destinations import hashlib_root
from tldw_chatbook.Backup_Recovery.journal import _Artifact
from tldw_chatbook.Backup_Recovery.models import StorageItem


def _artifact(key, path, info=None):
    return _Artifact(
        logical_id=key,
        candidate={
            "path": "/staged",
            "device": info.st_dev if info else 1,
            "inode": info.st_ino if info else 1,
            "kind": "directory",
            "sha256": "0" * 64,
            "size": 0,
        },
        target=str(path),
        previous=None,
        retained=None,
    )


def _installed(*paths):
    """What publication records for every restored path, also inside a folder."""
    return [
        SimpleNamespace(path=str(path), device=info.st_dev, inode=info.st_ino)
        for path in paths
        for info in (os.stat(path),)
    ]


def _classify(
    monkeypatch,
    artifact,
    items,
    *,
    synthetic=(),
    current=(),
    earlier=(),
    installed=(),
    others=(),
    shared=(),
):
    path = Path(artifact.target)
    monkeypatch.setattr(
        later_rollback,
        "_created_manifest",
        lambda *args: (
            SimpleNamespace(
                directories=[
                    SimpleNamespace(logical_id=key, synthetic=key in synthetic)
                    for key in (artifact.logical_id,)
                ]
            ),
            "",
        ),
    )
    monkeypatch.setattr(
        staging, "_items", lambda *args: {item.logical_id: item for item in items}
    )
    original = SimpleNamespace(
        target=SimpleNamespace(items=tuple(earlier)),
        destinations=tuple((key, path) for key in (artifact.logical_id, *shared)),
    )
    prepared = SimpleNamespace(
        artifacts=[*others[:1], artifact, *others[1:]], installed_paths=list(installed)
    )
    prepared.model_copy = lambda update: SimpleNamespace(**update)
    return later_rollback._rollback_publications(
        None,
        original,
        prepared,
        [SimpleNamespace(event="committed")],
        SimpleNamespace(items=tuple(current)),
    ).artifacts


@pytest.mark.parametrize(
    "change", [None, "removed", "shared", "name", "owner", "member", "used", "earlier"]
)
@pytest.mark.parametrize(
    ("review", "single"),
    [("agents.history", False), ("tts.voices", False), ("tts.voices", True)],
)
def test_only_the_review_folder_of_run_or_voice_files_is_left_alone(
    tmp_path, monkeypatch, review, single, change
):
    # A saved single file (kokoro_voice_blends.json) has a synthetic root.
    root = "root:one" if single else f"profile:one:{review}:tree"
    # Several roots can share one folder, which then has the first root's name.
    name = "other" if change in {"name", "shared"} else root
    path = tmp_path / ("inert-" + hashlib_root(name))
    if change != "removed":
        path.mkdir()
    owner = "eval.definitions" if change == "owner" else review
    items = [
        StorageItem(owner, root, path, "included_directory", ()),
        StorageItem(
            "db.agent_runs" if change == "member" else owner,
            f"profile:one:{review}:file",
            path / "saved-file",
            "included",
            (),
        ),
    ]
    used = [StorageItem(review, "now", path / "current", "included", ())]
    artifact = _artifact(root, path)
    others = [
        _artifact("published", tmp_path / "published").model_copy(
            update={"action": "retire"}
        ),
        _artifact("elsewhere", tmp_path / "elsewhere"),
    ]
    kept = _classify(
        monkeypatch,
        artifact,
        items,
        synthetic=(root,) if single else (),
        current=used if change == "used" else (),
        earlier=used if change == "earlier" else (),
        shared=("other",) if change == "shared" else (),
        others=others,
    )
    left_alone = change in {None, "removed", "shared"}
    assert kept == (others if left_alone else [others[0], artifact, others[1]])


@pytest.mark.parametrize(
    "change",
    [
        None,
        "removed",
        "one-removed",
        "replaced",
        "link",
        "swapped",
        "unrecorded",
        "file",
        "identity",
        "not-synthetic",
    ],
)
def test_only_the_published_mobile_folder_is_taken_apart(tmp_path, monkeypatch, change):
    path = tmp_path / "mobile"
    path.mkdir()
    info = os.stat(path)
    for leaf in ("chat.db", "runs.db"):
        (path / leaf).touch()
    installed = _installed(path, path / "chat.db", path / "runs.db")
    if change == "removed":
        path.rename(tmp_path / "away")
    elif change == "replaced":
        path.rename(tmp_path / "away")
        path.mkdir()
    elif change == "link":
        (path / "chat.db").unlink()
        (path / "chat.db").symlink_to(path / "runs.db")
    elif change == "one-removed":
        (path / "chat.db").unlink()
    elif change == "swapped":
        # The user moved another database over the restored one.
        (tmp_path / "another.db").touch()
        (tmp_path / "another.db").replace(path / "chat.db")
    elif change == "unrecorded":
        installed = [row for row in installed if not row.path.endswith("chat.db")]
    chat, runs = "db.chachanotes.primary", "db.agent_runs"
    suffix = "" if change == "identity" else ":legacy-mobile"
    items = [
        StorageItem(chat, "root:one", path, "included_directory", ()),
        StorageItem(
            chat,
            f"profile:one:{chat}{suffix}",
            path / ("other.db" if change == "file" else "chat.db"),
            "included",
            (),
        ),
        StorageItem(
            runs,
            f"profile:one:{runs}:legacy-mobile",
            path / "runs.db",
            "included",
            (),
        ),
    ]
    artifact = _artifact("root:one", path, info)
    synthetic = () if change == "not-synthetic" else ("root:one",)
    options = {"synthetic": synthetic, "installed": installed}
    if change in {"replaced", "link", "swapped", "unrecorded"}:
        with pytest.raises(ValueError, match="local_snapshot_created_root_changed"):
            _classify(monkeypatch, artifact, items, **options)
        return
    kept = _classify(monkeypatch, artifact, items, **options)
    if change in {"file", "identity", "not-synthetic"}:
        assert kept == [artifact]
        return
    assert [(row.logical_id, row.target, row.candidate.kind) for row in kept] == (
        []
        if change == "removed"
        else [
            (item.logical_id, str(item.path), "file")
            for item in items
            if item.path.name.endswith(".db") and item.path.exists()
        ]
    )
    for row in kept:
        assert row.candidate.inode == os.stat(row.target).st_ino
