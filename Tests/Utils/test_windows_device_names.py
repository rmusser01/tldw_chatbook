"""The one Windows device-name rule, and every place that applies it.

TASK-46332: the private-file layer accepted ``CON .txt``, because it split at
the dot without dropping the space before it. TASK-46333: the same list
existed in a dozen private copies that disagreed. No test here opens a
device: each check refuses by name, before any filesystem call.
"""

from __future__ import annotations

import sys
from pathlib import Path, PureWindowsPath

import pytest

from tldw_chatbook.Utils import windows_files
from tldw_chatbook.Utils.path_validation import (
    is_windows_device_name,
    validate_filename,
)

SPACE_BEFORE_EXTENSION = [
    "CON .txt",
    "CON  .txt",
    "aux .md",
    "NUL .json",
    "COM1 .x",
    "CONIN$ .txt",
    "CONOUT$ .json",
    "LPT\u00b3 .x",
]
DEVICES = [
    *SPACE_BEFORE_EXTENSION,
    "NUL",
    "nul",
    "NUL.json",
    "con.tar.gz",
    "PRN.txt",
    "AUX",
    "CONIN$",
    "conin$.json",
    "CONOUT$",
    "COM0",
    "LPT0",
    "com9.txt",
    "lpt1",
    "COM\u00b9",
    "com\u00b2.log",
    "LPT\u00b3.json",
]
#: Devices too, but their trailing dot, space or colon is refused first by
#: some callers, under another error.
DEVICES_WITH_REFUSED_SPELLING = ["NUL.", "NUL..  ", "prn. ", "aux:stream", "CON :x"]
ORDINARY = [
    "NULL",
    "COM10",
    "COM10.txt",
    "COM",
    "COM\u2074",
    "CONX",
    "CONIN",
    "console.md",
    "con fig.txt",
    "a.NUL",
    " NUL",
    "my CON .txt",
    "character_NUL.json",
    "media_7.txt",
    "config.toml",
    "",
]


@pytest.mark.parametrize("name", DEVICES + DEVICES_WITH_REFUSED_SPELLING)
def test_a_device_name_is_recognised(name):
    assert is_windows_device_name(name) is True


@pytest.mark.parametrize("name", ORDINARY)
def test_an_ordinary_name_is_not_a_device(name):
    assert is_windows_device_name(name) is False


@pytest.mark.parametrize("name", DEVICES)
def test_the_private_file_layer_refuses_a_device_component(name):
    with pytest.raises(ValueError, match="reserved_windows_component"):
        windows_files._component(name)


@pytest.mark.parametrize("name", [name for name in ORDINARY if name])
def test_the_private_file_layer_still_accepts_an_ordinary_component(name):
    assert windows_files._component(name) == name


@pytest.fixture
def no_native_handles(monkeypatch):
    """A native layer whose every open fails the test."""

    class Native:
        def handle(self, fd):
            return fd

        def open_handle(self, name, **_kwargs):
            pytest.fail(f"opened {name!r}")

    monkeypatch.setattr(windows_files, "_native", Native)


@pytest.mark.parametrize("name", SPACE_BEFORE_EXTENSION)
def test_a_device_leaf_beside_a_held_folder_is_never_opened(no_native_handles, name):
    with pytest.raises(ValueError, match="reserved_windows_component"):
        with windows_files._parent(name, dir_fd=7):
            pytest.fail("yielded a device-named leaf")


@pytest.mark.parametrize("name", SPACE_BEFORE_EXTENSION)
@pytest.mark.parametrize("folder", [True, False], ids=["folder", "leaf"])
def test_a_full_path_through_a_device_name_is_never_opened(
    no_native_handles, name, folder
):
    path = rf"C:\profile\{name}" + (r"\note.md" if folder else "")
    # As a leaf, Windows' own ``abspath`` turns the name into ``\\.\CON``
    # first, so the drive check refuses it instead.
    refused = (
        "reserved_windows_component"
        if folder
        else "reserved_windows_component|local_absolute_drive_path_required"
    )
    with pytest.raises(ValueError, match=refused):
        with windows_files._parent(path):
            pytest.fail("yielded a device-named path")
    with pytest.raises(ValueError, match=refused):
        windows_files._split_local(path)


@pytest.mark.parametrize("path", [r"C:\p\CON .txt", r"C:\p\CON .d\note.md"])
def test_the_admission_pin_never_opens_a_device_name(no_native_handles, path):
    pin_type = next(
        value
        for value in vars(windows_files).values()
        if isinstance(value, type) and "_uncertain_closes" in vars(value)
        and "open" in vars(value)
    )
    with pytest.raises(ValueError, match="reserved_windows_component"):
        pin_type().open(PureWindowsPath(path))


@pytest.mark.skipif(sys.platform != "win32", reason="takes native drive paths")
@pytest.mark.parametrize("path", [r"C:\p\CON .txt", r"C:\p\CON .d\note.md"])
def test_bulk_admission_never_opens_a_device_name(no_native_handles, path):
    with pytest.raises(ValueError, match="reserved_windows_component"):
        windows_files.WindowsOS().stat_many_for_admission([Path(path)])


def _actor_pack(name):
    from tldw_chatbook.Actor_Packs.contracts import _path

    _path(f"assets/{name}")


def _attachment(name):
    from tldw_chatbook.Chat.attachment_metadata import portable_name

    if not portable_name(name):
        raise ValueError(name)


def _chatbook_member(name):
    from tldw_chatbook.Chatbooks.archive_paths import is_unwritable_member_component

    if is_unwritable_member_component(name):
        raise ValueError(name)


def _model_artifact(name):
    from tldw_chatbook.Model_Artifacts.descriptors import _validate_canonical_component

    _validate_canonical_component("variant", name)


def _persona_asset(name):
    from tldw_chatbook.Persona_Visual.assets import _storage_parts

    _storage_parts(f"{name}/a.png", "image/png")


def _persona_import_prefix(name):
    from tldw_chatbook.Persona_Visual.importer import _member_prefix

    _member_prefix(f"{name}/")


def _persona_import_member(name):
    from tldw_chatbook.Persona_Visual.importer import _member_name

    _member_name(f"assets/{name}", directory=False)


def _plugin_member(name):
    from tldw_chatbook.Plugins.package_files import validate_relative_member

    validate_relative_member(f"hooks/{name}")


def _studio_file(name):
    from tldw_chatbook.Sync_Interop.research_studio_files import _format

    _format("infographic", name)


def _audio_cpp(name):
    from tldw_chatbook.TTS.audio_cpp_guided_config import (
        _safe_managed_artifact_component,
    )

    _safe_managed_artifact_component(name, label="variant")


def _canvas_download(name):
    from tldw_chatbook.Canvas.limits import CanvasLimits
    from tldw_chatbook.Canvas.models import _decode_download_payload

    _decode_download_payload(
        {"filename": name, "mime_type": "text/plain", "data": "x"},
        limits=CanvasLimits(),
    )


#: One accepted name and the device names each caller has to refuse. Callers
#: that allow only lowercase ASCII letters, digits, ``.``, ``_`` and ``-``
#: could newly refuse only ``com0`` and ``lpt0``.
CALLERS = [
    (_actor_pack, "com10.png", ["con.png", "com0.png", "lpt0"]),
    (_attachment, "com10.png", ["con.png", "CON .png", "COM0.png", "CONIN$.png"]),
    (_canvas_download, "com10.txt", ["con.txt", "CON .txt", "COM0.txt", "CONIN$.txt"]),
    (_chatbook_member, "com10.md", ["con.md", "CON .md", "COM0.md", "CONIN$.md"]),
    (_model_artifact, "com10", ["con", "com0", "lpt0.bin"]),
    (_persona_asset, "com10", ["con", "CON .d", "COM0", "CONIN$", "COM\u00b9"]),
    (_persona_import_prefix, "com10", ["con", "CON .d", "COM0", "CONIN$"]),
    (_persona_import_member, "com10.png", ["con.png", "CON .png", "COM0.png"]),
    (_plugin_member, "com10.py", ["con.py", "CON .py", "COM0.py", "CONIN$.py"]),
    (_studio_file, "com10.png", ["con.png", "CON .png", "COM0.png", "CONIN$.png"]),
    (_audio_cpp, "com10", ["con", "com0", "lpt0.bin"]),
    (validate_filename, "com10.txt", ["con.txt", "CON .txt", "COM0", "CONIN$"]),
]


@pytest.mark.parametrize(
    ("check", "ordinary", "devices"), CALLERS, ids=[row[0].__name__ for row in CALLERS]
)
def test_every_caller_applies_the_shared_rule(check, ordinary, devices):
    check(ordinary)
    for name in devices:
        with pytest.raises(ValueError):
            check(name)
            pytest.fail(f"accepted {name!r}")
