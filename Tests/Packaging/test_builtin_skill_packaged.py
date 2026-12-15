"""All pinned built-in skills ship in the wheel and sdist (TASK-32954, TASK-45713).

Mirrors ``test_canvas_guide_manifest.py``: the distribution checker
(``Packaging/check_manifest.py``) is the gate a built wheel/sdist must pass,
so these tests pin that every entry in ``BUILTIN_SKILL_DIGESTS`` is in lockstep
with ``BUILTIN_SKILL_RESOURCE_PATHS``, is required in both wheel and sdist, is
accepted (not rejected as development Markdown), is matched by ``MANIFEST.in``
and ``pyproject.toml`` ``package-data``, and is selected by setuptools
``build_py`` package-data discovery.
"""

import fnmatch
import tomllib
from pathlib import Path

import pytest
from setuptools import Distribution
from setuptools.command.egg_info import manifest_maker
from setuptools.config.pyprojecttoml import apply_configuration

from Packaging import check_manifest
from tldw_chatbook.Skills_Interop.builtin_skills import BUILTIN_SKILL_DIGESTS

REPO = Path(__file__).resolve().parents[2]
BUILTIN_SKILL_PATHS = sorted(
    f"tldw_chatbook/assets/skills/{name}/{rel}"
    for name, files in BUILTIN_SKILL_DIGESTS.items()
    for rel in files
)


def _errors(kind, members):
    required = getattr(check_manifest, f"REQUIRED_{kind.upper()}_PATHS")
    return check_manifest._validate_content(
        kind, members, required_paths=required, required_globs=set()
    )


def test_builtin_skill_manifest_matches_pinned_digests():
    assert BUILTIN_SKILL_PATHS, "no pinned built-in skills found"
    assert check_manifest.BUILTIN_SKILL_RESOURCE_PATHS == set(BUILTIN_SKILL_PATHS)


@pytest.mark.parametrize("skill_path", BUILTIN_SKILL_PATHS)
def test_builtin_skill_accepted_in_wheel(skill_path):
    assert not _errors("wheel", check_manifest.REQUIRED_WHEEL_PATHS | {skill_path})


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("skill_path", BUILTIN_SKILL_PATHS)
def test_builtin_skill_is_required(kind, skill_path):
    required = getattr(check_manifest, f"REQUIRED_{kind.upper()}_PATHS")
    assert skill_path in required
    assert f"{kind}: missing required path: {skill_path}" in _errors(
        kind, required - {skill_path}
    )


def test_unpinned_skill_markdown_is_rejected_in_wheel():
    extra = "tldw_chatbook/assets/skills/unpinned-skill/SKILL.md"
    assert f"wheel: forbidden development Markdown: {extra}" in _errors(
        "wheel", check_manifest.REQUIRED_WHEEL_PATHS | {extra}
    )


@pytest.mark.parametrize("skill_path", BUILTIN_SKILL_PATHS)
def test_package_data_selects_the_skill_file(skill_path):
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["tldw_chatbook"]
    relative = skill_path.removeprefix("tldw_chatbook/")
    assert (REPO / skill_path).is_file()
    assert any(fnmatch.fnmatchcase(relative, p) for p in patterns)


def test_manifest_in_includes_bundled_skill_markdown():
    lines = [
        line.strip()
        for line in (REPO / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    ]
    assert "recursive-include tldw_chatbook/assets/skills *.md" in lines
    for skill_path in BUILTIN_SKILL_PATHS:
        assert skill_path.startswith("tldw_chatbook/assets/skills/")
        assert fnmatch.fnmatchcase(Path(skill_path).name, "*.md")


def test_setuptools_build_py_selects_all_builtin_skills(monkeypatch):
    monkeypatch.chdir(REPO)
    dist = Distribution()
    apply_configuration(dist, REPO / "pyproject.toml")
    cmd = dist.get_command_obj("build_py")
    cmd.ensure_finalized()
    data_files = {
        f"{pkg.replace('.', '/')}/{fname}"
        for pkg, _src_dir, _build_dir, filenames in cmd.data_files
        for fname in filenames
    }
    missing = sorted(set(BUILTIN_SKILL_PATHS) - data_files)
    assert not missing, f"setuptools build_py missed bundled skills: {missing}"


def test_setuptools_sdist_manifest_selects_all_builtin_skills(
    monkeypatch, tmp_path: Path
):
    monkeypatch.chdir(REPO)
    dist = Distribution({"script_name": "pyproject.toml"})
    apply_configuration(dist, REPO / "pyproject.toml")
    maker = manifest_maker(dist)
    maker.manifest = str(tmp_path / "SOURCES.txt")
    maker.ensure_finalized()
    maker.run()
    selected = {path.replace("\\", "/") for path in maker.filelist.files}
    missing = sorted(set(BUILTIN_SKILL_PATHS) - selected)
    assert not missing, f"setuptools sdist manifest missed bundled skills: {missing}"
