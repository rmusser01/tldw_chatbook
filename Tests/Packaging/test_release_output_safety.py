"""Release operations only modify the selected build products."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from Packaging.common import dist_path
from Packaging import check_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_tracked_output_rejected_without_touching_project_files(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "application"
    source.mkdir()
    file = source / "source.py"
    file.write_text("content")
    subprocess.run(["git", "-C", str(tmp_path), "add", "application"], check=True)

    with pytest.raises(ValueError, match="tracked"):
        dist_path.resolve_dist_dir("application", tmp_path)
    assert file.read_text() == "content"


@pytest.mark.parametrize("out", ["dist", "custom/releases"])
def test_publishing_replaces_only_this_release_in_existing_output(tmp_path, out):
    artifacts = tmp_path / "staged"
    artifacts.mkdir()
    target = tmp_path / out
    target.mkdir(parents=True)
    other = target / "release-notes.txt"
    other.write_text("keep")
    names = ["tldw_chatbook-1.0-py3-none-any.whl", "tldw_chatbook-1.0.tar.gz"]
    for name in names:
        (artifacts / name).write_bytes(b"verified archive")
    dist_path.publish_verified_dist(artifacts, out, tmp_path)
    assert other.read_text() == "keep"
    assert sorted(p.name for p in target.iterdir()) == sorted([other.name, *names])
    assert all((target / name).read_bytes() == b"verified archive" for name in names)


def test_clean_script_removes_loose_and_cached_bytecode_only_in_fixture(tmp_path):
    code = tmp_path / "Packaging"
    code.mkdir()
    cleaner = code / "clean.sh"
    shutil.copyfile(ROOT / "Packaging" / "clean.sh", cleaner)
    for name in (
        "loose.pyc",
        "sub/compiled.pyo",
        "sub/compiled.pyc",
        "pkg/__pycache__/entry.pyc",
        "sub/source.py",
    ):
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_text("fixture")
    completed = subprocess.run(
        ["bash", str(cleaner)], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert list(tmp_path.rglob("*.pyc")) == [] and list(tmp_path.rglob("*.pyo")) == []
    assert (tmp_path / "sub/source.py").read_text() == "fixture"
    assert re.search(r"\b4 \.pyc/\.pyo files", completed.stdout)


def test_wheel_and_sdist_contracts_require_the_pep561_marker():
    marker = "tldw_chatbook/py.typed"
    assert (ROOT / marker).is_file()
    assert marker in check_manifest.REQUIRED_SDIST_PATHS
    assert marker in check_manifest.REQUIRED_WHEEL_PATHS
