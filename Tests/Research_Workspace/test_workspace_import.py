from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from tldw_chatbook.Research_Workspace.workspace_import import read_workspace_bundle


def _bundle(tmp_path, items, manifest_path="items/1-note.md"):
    content = BytesIO()
    with ZipFile(content, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.md",
            f"# Research workspace bundle\n\nLocal workspace `source`\n\n- Export content · note `1` · `{manifest_path}`\n",
        )
        for path, body in items:
            archive.writestr(path, body)
    target = tmp_path / "workspace.zip"
    target.write_bytes(content.getvalue())
    return target


def test_import_reads_the_exact_reviewed_markdown_from_a_workspace_bundle(tmp_path):
    bundle = _bundle(
        tmp_path, [("items/1-note.md", "# Field note\n\nCollected samples.\n")]
    )
    imported = read_workspace_bundle(bundle)
    assert len(imported.items) == 1 and len(imported.fingerprint) == 64
    assert imported.items[0].kind == "note" and imported.items[0].title == "Field note"
    assert imported.items[0].body == "Collected samples."


@pytest.mark.parametrize(
    "invalid", ["other.md", "../outside.md", "items/2-artifact.md"]
)
def test_import_rejects_undeclared_or_mismatched_members(tmp_path, invalid):
    bundle = _bundle(
        tmp_path,
        [
            ("items/1-note.md", "# Field note\n\nCollected samples.\n"),
            (invalid, "Ignored"),
        ],
    )
    with pytest.raises(ValueError, match="bundle files"):
        read_workspace_bundle(bundle)


def test_import_rejects_compression_that_can_expand_without_a_bound(tmp_path):
    from zipfile import ZIP_BZIP2

    target = tmp_path / "workspace.zip"
    with ZipFile(target, "w", compression=ZIP_BZIP2) as archive:
        archive.writestr("manifest.md", "# Research workspace bundle\n")
    with pytest.raises(ValueError, match="unsupported compression"):
        read_workspace_bundle(target)


def test_import_reports_corrupt_compressed_data_as_an_invalid_bundle(tmp_path):
    bundle = _bundle(tmp_path, [("items/1-note.md", "# Field note\n\nSamples.\n")])
    with ZipFile(bundle) as archive:
        start = archive.getinfo("manifest.md").header_offset + 30 + len("manifest.md")
    data = bytearray(bundle.read_bytes())
    data[start : start + 8] = b"\xff" * 8
    bundle.write_bytes(data)
    with pytest.raises(ValueError, match="valid Research Workspace export"):
        read_workspace_bundle(bundle)


def _artifact_bundle(tmp_path, *, kind="", title="Title", body="Body"):
    target = tmp_path / "workspace.zip"
    with ZipFile(target, "w") as archive:
        archive.writestr(
            "manifest.md",
            "# Research workspace bundle\n\nLocal workspace `source`\n\n"
            f"- Export content · artifact `1` · version 1{kind} · `items/1-artifact.md`\n",
        )
        archive.writestr("items/1-artifact.md", f"# {title}\n\n{body}\n")
    return target


@pytest.mark.parametrize(
    "unsupported",
    [
        {"title": "T" * 257},
        {"body": "x" * (256 * 1024 + 1)},
        {"kind": " · kind `mind_map`"},
    ],
)
def test_import_refuses_an_artifact_that_could_not_be_copied_again(
    tmp_path, unsupported
):
    with pytest.raises(ValueError, match="unsupported type, title, or size"):
        read_workspace_bundle(_artifact_bundle(tmp_path, **unsupported))


@pytest.mark.parametrize(
    ("kind", "expected"), [("", "report"), (" · kind `summary`", "summary")]
)
def test_import_reads_the_artifact_kind_or_assumes_a_report(tmp_path, kind, expected):
    [entry] = read_workspace_bundle(_artifact_bundle(tmp_path, kind=kind)).items
    assert entry.artifact_kind == expected
