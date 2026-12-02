"""Archive group scope is versioned metadata, never destination authority."""

import json

import pytest

from Tests.Backup_Recovery.test_archive_reader import manifest
from tldw_chatbook.Backup_Recovery.archive_reader import _manifest
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits


def _group_manifest():
    doc = manifest()
    doc["format_version"] = 2
    doc["owners"][0]["owner_id"] = "config"
    doc["files"][0]["owner_id"] = "config"
    doc["directories"][0]["synthetic"] = True
    doc["producer_inventory"] = [
        {
            "logical_id": "root",
            "owner_id": "config",
            "status": "included_directory",
            "dependencies": [],
        },
        {
            "logical_id": "file",
            "owner_id": "config",
            "status": "included",
            "dependencies": [],
        },
    ]
    doc["group_scope"] = {
        "requested_groups": ["settings"],
        "effective_groups": ["settings"],
        "support_ids": [],
    }
    return doc


def _read(doc):
    return _manifest(json.dumps(doc).encode(), ArchiveLimits(), encrypted=False)


def test_version_two_reads_explicit_group_scope():
    doc = _read(_group_manifest())
    assert doc.group_scope.requested_groups == ("settings",)
    assert doc.group_scope.effective_groups == ("settings",)


def test_directory_validation_reuses_the_admitted_membership_set(monkeypatch):
    from tldw_chatbook.Backup_Recovery import group_selection

    raw = _group_manifest()
    root = raw["directories"][0]
    root["synthetic"] = False
    for index in range(2_000):
        logical_id = f"child-{index}"
        raw["directories"].append(
            {
                **root,
                "logical_id": logical_id,
                "relative_path": logical_id,
                "parent_id": "root",
                "synthetic": False,
            }
        )
        raw["producer_inventory"].append(
            {
                "logical_id": logical_id,
                "owner_id": "config",
                "status": "included_directory",
                "dependencies": ["root"],
            }
        )
    doc = _read(raw)
    unions = []

    class CountingSet(set):
        def __or__(self, other):
            unions.append(len(self))
            return CountingSet(super().__or__(other))

    monkeypatch.setattr(group_selection, "set", CountingSet, raising=False)
    group_selection.validate_archive_group_scope(doc)
    assert len(unions) <= 2
    # The same validator accepts packaging ancestors and refuses an unknown
    # physical directory even when all other directories are admitted.
    extra = doc.directories[0].model_copy(
        update={"logical_id": "unadmitted", "synthetic": False}
    )
    with pytest.raises(ValueError, match="unexpected_group_scope_directory"):
        group_selection.validate_archive_group_scope(
            doc.model_copy(update={"directories": (*doc.directories, extra)})
        )
    group_selection.validate_archive_group_scope(
        doc.model_copy(
            update={
                "directories": (
                    *doc.directories,
                    extra.model_copy(update={"synthetic": True}),
                )
            }
        )
    )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.pop("group_scope"),
        lambda d: d.update(producer_inventory=[]),
        lambda d: d["group_scope"].update(requested_groups=[]),
        lambda d: d["group_scope"].update(requested_groups=["unknown"]),
        lambda d: d["group_scope"].update(effective_groups=[]),
        lambda d: d["group_scope"].update(support_ids=["file"]),
        lambda d: d["group_scope"].update(extra="untrusted policy"),
    ],
)
def test_version_two_rejects_missing_or_inconsistent_group_scope(mutation):
    doc = _group_manifest()
    mutation(doc)
    with pytest.raises(ValueError):
        _read(doc)


def test_version_one_still_reads_without_new_scope():
    assert _read(manifest()).format_version == 1


def test_version_one_cannot_claim_group_scope():
    doc = _group_manifest()
    doc["format_version"] = 1
    with pytest.raises(ValueError):
        _read(doc)


def test_archive_cannot_attach_an_unrequested_group_payload():
    doc = _group_manifest()
    doc["owners"].append(
        {"owner_id": "db.prompts.primary", "schema_version": 1, "capabilities": []}
    )
    doc["files"].append(
        {
            **doc["files"][0],
            "logical_id": "prompts",
            "relative_path": "prompts.db",
            "payload": "payload/2",
            "owner_id": "db.prompts.primary",
        }
    )
    doc["producer_inventory"].append(
        {
            "logical_id": "prompts",
            "owner_id": "db.prompts.primary",
            "status": "included",
            "dependencies": [],
        }
    )
    doc["dependency_groups"][0]["members"].append("prompts")
    with pytest.raises(ValueError, match="group_scope"):
        _read(doc)
