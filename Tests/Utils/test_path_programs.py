"""``find_path_program`` never answers with a program from the current directory (TASK-43260).

Most cases run on every system against real files in a temporary directory. The
cases marked ``windows_only`` plant harmless stand-ins in the current directory
and first show that ``shutil.which`` picks them, so they could fail.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from Tests.windows_program_planting import planted_program, windows_only
from tldw_chatbook.Utils.path_programs import (
    find_path_program,
    is_fully_qualified_directory,
)

WINDOWS = sys.platform == "win32"


def _program(directory: Path, name: str = "tool") -> Path:
    """Make a file the resolver should accept as program ``name`` in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".exe" if WINDOWS else name)
    path.write_bytes(b"not run by these tests\n")
    path.chmod(0o755)
    return path


def _search_path(*entries) -> str:
    return os.pathsep.join(str(entry) for entry in entries)


def test_finds_the_program_in_a_fully_qualified_entry(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    expected = _program(second)
    _program(tmp_path / "third")

    found = find_path_program(
        "tool", path=_search_path(first, second, tmp_path / "third")
    )

    assert found == str(expected)
    assert os.path.isabs(found)


def test_relative_dot_and_empty_entries_are_never_searched(tmp_path, monkeypatch):
    here = tmp_path / "here"
    _program(here)
    _program(here / "bin")
    _program(here / "sub" / "bin")
    monkeypatch.chdir(here)

    for entry in ("", ".", os.curdir, "bin", os.path.join("sub", "bin"), "..", "./bin"):
        assert find_path_program("tool", path=entry) is None, entry
    assert find_path_program("tool", path=_search_path("", ".", "bin")) is None
    assert find_path_program("tool", path="") is None


def test_an_absolute_entry_that_is_the_current_directory_is_skipped(
    tmp_path, monkeypatch
):
    here = tmp_path / "here"
    elsewhere = tmp_path / "elsewhere"
    _program(here)
    expected = _program(elsewhere)
    monkeypatch.chdir(here)
    spellings = [str(here), str(here) + os.sep, os.path.join(str(here), ".")]
    if WINDOWS:
        spellings.append(str(here).upper())

    for spelling in spellings:
        assert find_path_program("tool", path=_search_path(spelling, elsewhere)) == str(
            expected
        ), spelling


def _directory_alias(target: Path, alias: Path) -> None:
    """Another spelling of ``target``: a junction on Windows, a symlink elsewhere.

    A junction needs no privilege on Windows, unlike a directory symlink.
    """
    if WINDOWS:
        import _winapi

        _winapi.CreateJunction(str(target), str(alias))
    else:
        alias.symlink_to(target, target_is_directory=True)


def test_the_current_directory_is_skipped_by_identity_not_only_by_spelling(
    tmp_path, monkeypatch
):
    here = tmp_path / "here"
    _program(here)
    alias = tmp_path / "alias"
    _directory_alias(here, alias)
    monkeypatch.chdir(here)
    # Control: the alias does reach the program, under another spelling.
    assert os.path.isfile(alias / (("tool.exe") if WINDOWS else "tool"))
    assert os.path.normcase(str(alias)) != os.path.normcase(os.getcwd())

    assert find_path_program("tool", path=str(alias)) is None


def test_the_current_directory_is_judged_at_each_search(tmp_path, monkeypatch):
    one = tmp_path / "one"
    two = tmp_path / "two"
    in_one = _program(one)
    in_two = _program(two)
    search = _search_path(one, two)

    monkeypatch.chdir(one)
    assert find_path_program("tool", path=search) == str(in_two)
    monkeypatch.chdir(two)
    assert find_path_program("tool", path=search) == str(in_one)


def test_without_PATH_the_default_path_is_searched_without_its_relative_entries(
    tmp_path, monkeypatch
):
    here = tmp_path / "here"
    _program(here)
    expected = _program(tmp_path / "bin")
    monkeypatch.chdir(here)
    monkeypatch.delenv("PATH", raising=False)
    monkeypatch.setattr(os, "defpath", _search_path(".", "", tmp_path / "bin"))

    assert find_path_program("tool") == str(expected)


def test_PATH_from_the_environment_is_used_by_default(tmp_path, monkeypatch):
    expected = _program(tmp_path / "bin")
    monkeypatch.setenv("PATH", _search_path(".", tmp_path / "bin"))

    assert find_path_program("tool") == str(expected)


def test_nothing_found_is_None(tmp_path):
    (tmp_path / "empty").mkdir()
    assert find_path_program("tool", path=_search_path(tmp_path / "empty")) is None


def test_a_directory_named_like_the_program_is_not_a_program(tmp_path):
    bin_dir = tmp_path / "bin"
    (bin_dir / ("tool.exe" if WINDOWS else "tool")).mkdir(parents=True)

    assert find_path_program("tool", path=str(bin_dir)) is None


@pytest.mark.skipif(WINDOWS, reason="Windows has no execute permission bit")
def test_a_file_this_process_may_not_execute_is_skipped(tmp_path):
    blocked = _program(tmp_path / "blocked")
    blocked.chmod(0o644)
    expected = _program(tmp_path / "bin")

    found = find_path_program(
        "tool", path=_search_path(blocked.parent, tmp_path / "bin")
    )

    assert found == str(expected)


def test_an_entry_with_a_nul_is_skipped_not_raised(tmp_path):
    expected = _program(tmp_path / "bin")
    bad_entry = f"{tmp_path}{os.sep}bad\0dir"
    assert find_path_program(
        "tool", path=_search_path(bad_entry, tmp_path / "bin")
    ) == (str(expected))


def test_empty_env_path_returns_none_without_defpath_fallback(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert find_path_program("git") is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_symlink_is_not_resolved_and_dangling_symlink_is_skipped(tmp_path):
    real_bin = _program(tmp_path / "real")
    dangling_dir = tmp_path / "dangling"
    dangling_dir.mkdir()
    os.symlink(tmp_path / "missing-target", dangling_dir / "tool")
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    link_path = link_dir / "tool"
    os.symlink(real_bin, link_path)

    found = find_path_program(
        "tool", path=_search_path(dangling_dir, link_dir, tmp_path / "real")
    )
    assert found == str(link_path)


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        ".tool",
        "tool.",
        "tool ",
        " tool",
        "to ol",
        "sub/tool",
        "sub\\tool",
        "/usr/bin/tool",
        "C:\\tools\\tool.exe",
        "C:tool",
        "tool:stream",
        "tool\0",
        "tool*",
    ],
)
def test_only_a_plain_program_name_is_accepted(name):
    with pytest.raises(ValueError):
        find_path_program(name, path="")


def test_a_non_string_name_is_refused():
    with pytest.raises(ValueError):
        find_path_program(b"git", path="")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("entry", "qualified"),
    [
        ("C:\\Program Files\\Git\\cmd", True),
        ("C:/tools", True),
        ("C:\\", True),
        ("\\\\server\\share\\bin", True),
        ("\\\\?\\C:\\tools", True),
        ("C:tools", False),  # relative to drive C's current directory
        ("C:", False),
        ("\\tools", False),  # relative to the current drive
        ("/tools", False),
        ("tools", False),
        (".", False),
        ("..\\tools", False),
        ("", False),
        ('"C:\\tools"', False),
    ],
)
def test_windows_entries_need_a_drive_and_a_root(entry, qualified):
    assert is_fully_qualified_directory(entry, windows=True) is qualified


@pytest.mark.parametrize(
    ("entry", "qualified"),
    [
        ("/usr/bin", True),
        ("/", True),
        ("//net/bin", True),
        ("usr/bin", False),
        (".", False),
        ("./bin", False),
        ("../bin", False),
        ("", False),
        ("~/bin", False),
        ("C:\\tools", False),
    ],
)
def test_posix_entries_must_be_absolute(entry, qualified):
    assert is_fully_qualified_directory(entry, windows=False) is qualified


@windows_only
def test_windows_adds_exe_and_accepts_a_name_that_has_it(tmp_path):
    expected = _program(tmp_path / "bin")

    assert find_path_program("tool", path=str(tmp_path / "bin")) == str(expected)
    assert find_path_program("tool.exe", path=str(tmp_path / "bin")) == str(expected)
    assert find_path_program("TOOL.EXE", path=str(tmp_path / "bin")) is not None


@windows_only
@pytest.mark.parametrize("extension", [".cmd", ".bat", ".com", ".ps1", ""])
def test_windows_looks_only_for_an_exe(tmp_path, monkeypatch, extension):
    """Batch files run through ``cmd.exe``, which re-parses their arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / ("tool" + extension)).write_text("@echo not run\r\n")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD;.PS1")
    if extension:  # control: shutil.which would hand this file out
        assert shutil.which("tool", path=str(bin_dir)) is not None

    assert find_path_program("tool", path=str(bin_dir)) is None


@windows_only
@pytest.mark.parametrize("kind", ["exe", "cmd"])
def test_windows_a_program_planted_in_the_current_directory_is_never_returned(
    tmp_path, kind
):
    launched_here = tmp_path / "launched-here"
    with planted_program("git", launched_here, kind=kind) as plant:
        # planted_program has shown that shutil.which("git") picks the stand-in;
        # it does so with an explicit path= too.
        assert plant.is_the_plant(shutil.which("git", path=os.environ["PATH"]))
        searches = (
            None,
            os.environ["PATH"],
            "",
            os.defpath,  # ".;C:\\bin" on Windows
            os.pathsep.join((".", str(launched_here), os.environ["PATH"])),
        )
        for search in searches:
            found = find_path_program("git", path=search)
            assert found is None or not plant.is_the_plant(found), (search, found)
            assert found is None or os.path.isabs(found), (search, found)
        assert plant.started == []
