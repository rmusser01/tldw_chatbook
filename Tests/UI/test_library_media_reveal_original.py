"""TASK-34000.32 (L-22): the Reader reveals a local original, offers nothing
it cannot do, and no longer offers "Open manager".

A local PDF import stores ``file://…/paper.pdf``. More offered "Open
original" (which opened only http(s) URLs and otherwise did nothing) and
"Open manager" (which navigated from Library to Library). Real app
stylesheet, the production-shaped static Media service, the file manager
and the browser patched at their modules (the code under test is the
Reader, not the host's Finder).

The reveal launches an external process, so the module tests also pin what
reaches its argv: every path passes ``path_validation.validate_browsing_path``
(pre-flight P5), a hostile file name (a leading ``-``, ``$(…)``, ``;``, a
newline, a quote) reaches the command as ONE absolute operand, no shell runs,
and nothing here ever launches a real file manager (``Popen``/``run`` and
``reveal_in_file_manager`` are patched in every test that could reach them).
The Reader's action press is the user's click, posted terminal-shaped
(``_terminal_click``); a programmatic ``press()`` is not the user's move.

Fix round 1 (review of f3206e0340): on Windows a UNC or device source is
refused before any filesystem call (I-1: a ``stat`` of ``\\\\host\\share``
sends the user's NTLM hash); the load-time probe is bounded (I-2); the loader
reads the stored source, not a sanitized copy (I-3); every launch is
detached from the terminal and macOS's exit status is read (m-2); a Windows
path with a comma opens its folder and says so (m-3); a web address with
control characters is refused with copy (m-4); a browser that does not open
says so (m-5); a reveal label is only ever a host label (m-9). The module
tests patch the reveal module's own ``sys``/``subprocess``/``shutil`` names,
never the process-global ones (m-10).

Fix round 2: the probe runs on its own daemon thread, never the shared
default executor, and a reopen of an item whose probe still hangs joins it
(N-1); Local Files says when it opened the folder instead (N-2).
"""

from __future__ import annotations

import os
import subprocess
import threading
import webbrowser
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _seed_conversations,
    _two_media_items,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)

pytestmark = pytest.mark.bootstrap_profile

SIZE = (160, 45)

#: File names a hostile or careless source could carry. Each must reach the
#: reveal command as one absolute operand: never an option, never a token.
_HOSTILE_NAMES = {
    "leading-dash": "-R",
    "double-dash": "--help.pdf",
    "command-substitution": "$(touch pwned).pdf",
    "semicolon": "a; rm -rf ~.pdf",
    "newline": "line\nbreak.pdf",
    "quote-bracket": "quote'] , ['x.pdf",
    "backtick": "`tick`.pdf",
}


# --- pure: what a stored source names --------------------------------------


def test_a_file_source_names_its_path_as_written_and_decoded():
    from tldw_chatbook.Library.library_media_viewer_state import (
        media_original_file_candidates as candidates,
    )

    assert candidates("file:///Users/r/My Paper.pdf") == ("/Users/r/My Paper.pdf",)
    assert candidates("file:///Users/r/My%20Paper.pdf") == (
        "/Users/r/My%20Paper.pdf",
        "/Users/r/My Paper.pdf",
    )
    assert candidates("FILE://localhost/tmp/a.md") == ("/tmp/a.md",)
    for url in (
        "",
        "https://example.test/a",
        "local://media/1",
        "file://relative/a.md",
        "file:///tmp/a\x00b.md",
    ):
        assert candidates(url) == (), url


def test_a_source_cannot_smuggle_an_option_or_a_nul_into_a_candidate():
    """Security: what follows ``file://`` is a path or nothing.

    A host part that starts with ``-`` is relative, so it names no file; a
    percent-encoded NUL is kept only as the literal spelling the source
    wrote, and its decoded form (carrying the NUL) is dropped.
    """
    from tldw_chatbook.Library.library_media_viewer_state import (
        media_original_file_candidates as candidates,
    )

    assert candidates("file://-R") == ()
    assert candidates("file://--help/x.pdf") == ()
    assert candidates("file:///tmp/a%00b.md") == ("/tmp/a%00b.md",)
    for candidate in candidates("file:///tmp/%2D%2Dhelp%0A$(x).pdf"):
        assert candidate.startswith("/"), candidate
        assert "\x00" not in candidate


#: Fix round 1, I-1: sources a shared chatbook can plant (its manifest ``url``
#: is written verbatim). On Windows each names a UNC share or a device, and a
#: ``stat`` of one opens an SMB session to the named host.
_WINDOWS_UNC_OR_DEVICE_SOURCES = {
    "unc-slashes": "file:////attacker.example/share/x.pdf",
    "unc-five-slashes": "file://///attacker.example/share/x.pdf",
    "unc-backslashes": "file:///\\\\attacker.example\\share\\x.pdf",
    "unc-encoded-backslashes": "file:///%5C%5Cattacker.example%5Cshare%5Cx.pdf",
    "unc-encoded-slashes": "file:///%2F%2Fattacker.example/share/x.pdf",
    "unc-mixed": "file:///\\/attacker.example/share/x.pdf",
    "unc-via-localhost": "file://localhost//attacker.example/share/x.pdf",
    "device-question": "file:///\\\\?\\C:\\x.pdf",
    "device-question-encoded": "file:///%5C%5C%3F%5CC:%5Cx.pdf",
    "device-dot-pipe": "file:///\\\\.\\pipe\\x",
    "device-dot-encoded": "file:///%5C%5C.%5Cpipe%5Cx",
    "drive-relative": "file:///C:x.pdf",
    "root-relative": "file:///x.pdf",
}


@pytest.mark.parametrize(
    "url",
    list(_WINDOWS_UNC_OR_DEVICE_SOURCES.values()),
    ids=list(_WINDOWS_UNC_OR_DEVICE_SOURCES),
)
@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_a_windows_unc_or_device_source_names_no_file(monkeypatch, platform, url):
    """I-1: on Windows only a drive-absolute path (``C:\\...``) is a candidate.

    The module's own ``sys`` is the seam, so this runs on every CI host. On
    macOS/Linux these spellings are plain local paths (``//host`` is
    ``/host``; no SMB), so only the Windows half refuses them -- and the
    Windows half accepts a drive path, as written and decoded.
    """
    from tldw_chatbook.Library import library_media_viewer_state as state

    monkeypatch.setattr(state, "sys", SimpleNamespace(platform=platform), raising=False)
    if platform == "win32":
        assert state.media_original_file_candidates(url) == (), url
        assert state.media_original_file_candidates(
            "file:///C:/Users/r/My%20Paper.pdf"
        ) == ("C:/Users/r/My%20Paper.pdf", "C:/Users/r/My Paper.pdf")
        assert state.media_original_file_candidates(
            "file:///c:\\Users\\r\\a.pdf"
        ) == ("c:\\Users\\r\\a.pdf",)
    else:
        for candidate in state.media_original_file_candidates(url):
            assert candidate.startswith("/"), (url, candidate)


def test_original_action_reveals_only_what_the_loader_found():
    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
        MEDIA_ORIGINAL_REVEAL_PATH_KEY,
        build_library_media_viewer_state,
        media_original_action,
    )

    assert media_original_action({"url": "https://x.test/a"}) == (
        "open",
        "https://x.test/a",
        "Open original",
    )
    assert media_original_action({"url": "file:///tmp/a.pdf"}) == ("", "", "")
    assert media_original_action({"url": "local://media/1"}) == ("", "", "")
    found = {
        "url": "file:///tmp/a.pdf",
        MEDIA_ORIGINAL_REVEAL_PATH_KEY: "/tmp/a.pdf",
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY: "Show in folder",
    }
    assert media_original_action(found) == ("reveal", "/tmp/a.pdf", "Show in folder")
    state = build_library_media_viewer_state(
        {"id": 1, "title": "t", "type": "pdf", **found}
    )
    assert (state.original_action, state.original_target, state.original_label) == (
        "reveal",
        "/tmp/a.pdf",
        "Show in folder",
    )


def test_a_reveal_label_is_only_ever_a_host_label(monkeypatch):
    """m-9: the label becomes a Button label (Rich markup). Only the loader
    writes it today; anything but a host's own wording composes nothing."""
    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
        MEDIA_ORIGINAL_REVEAL_PATH_KEY,
        media_original_action,
    )

    for forged in ("[b]Show in Finder[/b]", "Show in Finder[/]", "Open", "Delete"):
        detail = {
            "url": "file:///tmp/a.pdf",
            MEDIA_ORIGINAL_REVEAL_PATH_KEY: "/tmp/a.pdf",
            MEDIA_ORIGINAL_REVEAL_LABEL_KEY: forged,
        }
        assert media_original_action(detail) == ("", "", ""), forged

    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_LABELS,
    )
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    for platform in ("darwin", "win32", "linux"):
        _host_seam(monkeypatch, reveal, platform)
        assert reveal.file_manager_reveal_label() in MEDIA_ORIGINAL_REVEAL_LABELS


def test_a_web_address_with_control_characters_is_refused_in_state():
    """m-4: a control character never reaches the browser (osascript writes
    to the TUI's terminal on macOS; xdg-open's argv on Linux)."""
    from tldw_chatbook.Library.library_media_viewer_state import (
        media_original_url_refusal,
    )

    assert media_original_url_refusal("https://example.test/a?b=c#d") == ""
    for url in (
        "https://example.test/a\x1b[2Jb",
        "https://example.test/a\rb",
        "https://example.test/a\nb",
        "https://example.test/a\x7fb",
        "https://example.test/a\x9bb",
    ):
        assert media_original_url_refusal(url) == (
            "This item's web address has control characters, so it wasn't opened."
        ), repr(url)


# --- the reveal module ------------------------------------------------------


class _Launcher:
    """The reveal module's ``subprocess``, recorded and never launched.

    m-10: patched as the module's own name, so the process-global
    ``subprocess`` (which the running app also uses) is never touched.
    """

    DEVNULL = subprocess.DEVNULL
    SubprocessError = subprocess.SubprocessError
    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, returncode: int = 0) -> None:
        self.calls: list[tuple[str, object, dict[str, object]]] = []
        self.returncode = returncode

    def Popen(self, command, **kwargs):  # noqa: N802 - the stdlib's name
        self.calls.append(("Popen", command, kwargs))
        return SimpleNamespace(pid=0)

    def run(self, command, **kwargs):
        self.calls.append(("run", command, kwargs))
        return SimpleNamespace(returncode=self.returncode)


_EXPLORER = str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "explorer.exe")


def _host_seam(
    monkeypatch,
    reveal,
    platform,
    *,
    gdbus="/usr/bin/gdbus",
    explorer=_EXPLORER,
    returncode=0,
):
    """Point the reveal module's own ``sys``/``subprocess``/lookup names at fakes."""
    launcher = _Launcher(returncode)
    monkeypatch.setattr(reveal, "subprocess", launcher)
    monkeypatch.setattr(reveal, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(reveal, "find_path_program", lambda _name: gdbus)
    monkeypatch.setattr(reveal, "windows_program", lambda _name: explorer)
    return launcher
_DETACHED = {
    "stdin": subprocess.DEVNULL,
    "stdout": subprocess.DEVNULL,
    "stderr": subprocess.DEVNULL,
}


def test_reveal_label_and_command_follow_the_host(monkeypatch, tmp_path):
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    target = tmp_path / "a b.pdf"

    launcher = _host_seam(monkeypatch, reveal, "darwin")
    assert reveal.file_manager_reveal_label() == "Show in Finder"
    assert reveal.reveal_in_file_manager(target) is True
    assert [(kind, command) for kind, command, _ in launcher.calls] == [
        ("run", ["/usr/bin/open", "-R", str(target)])
    ]

    launcher = _host_seam(monkeypatch, reveal, "linux", gdbus=None)
    assert reveal.file_manager_reveal_label() == ""
    assert reveal.reveal_in_file_manager(target) is False
    assert launcher.calls == []


@pytest.mark.parametrize("platform", ["darwin", "win32", "linux"])
def test_every_launch_is_detached_from_the_terminal(monkeypatch, tmp_path, platform):
    """m-2: stdin, stdout and stderr are DEVNULL on every branch -- the TUI's
    terminal is never handed to the launched command -- and no shell runs."""
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    launcher = _host_seam(monkeypatch, reveal, platform)
    assert reveal.reveal_in_file_manager(tmp_path / "a.pdf") is True
    ((_kind, _command, kwargs),) = launcher.calls
    assert {key: kwargs.get(key) for key in _DETACHED} == _DETACHED, kwargs
    assert not kwargs.get("shell"), kwargs


def test_a_failed_open_on_macos_reports_failure(monkeypatch, tmp_path):
    """m-2: ``open -R`` is reaped with a bounded wait (both callers are off
    the event loop), so its exit status reaches the caller: 1 is False and
    the Reader says it couldn't open the file manager."""
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    launcher = _host_seam(monkeypatch, reveal, "darwin", returncode=1)
    assert reveal.reveal_in_file_manager(tmp_path / "a.pdf") is False
    ((kind, _command, kwargs),) = launcher.calls
    assert (kind, kwargs.get("timeout"), kwargs.get("check")) == ("run", 5, False)


def test_a_windows_path_with_a_comma_opens_its_folder_instead(monkeypatch, tmp_path):
    """m-3: explorer reads an unquoted comma in ``/select,<path>`` as its own
    separator and selects the wrong thing. Such a path opens its folder; a
    folder holding a comma is quoted (a quote cannot occur in a Windows
    name), so it stays one argument."""
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    launcher = _host_seam(monkeypatch, reveal, "win32")
    in_plain_folder = tmp_path / "plain" / "a,b.pdf"
    in_comma_folder = tmp_path / "x,y" / "c.pdf"
    plain = tmp_path / "plain" / "c.pdf"
    for target in (in_plain_folder, in_comma_folder, plain):
        assert reveal.reveal_in_file_manager(target) is True
    assert [command for _kind, command, _kwargs in launcher.calls] == [
        [_EXPLORER, str(in_plain_folder.parent)],
        f'"{_EXPLORER}" "{in_comma_folder.parent}"',
        [_EXPLORER, "/select,", str(plain)],
    ]
    assert reveal.reveal_opens_folder_instead(in_plain_folder) is True
    assert reveal.reveal_opens_folder_instead(in_comma_folder) is True
    assert reveal.reveal_opens_folder_instead(plain) is False
    _host_seam(monkeypatch, reveal, "darwin")
    assert reveal.reveal_opens_folder_instead(in_plain_folder) is False


def test_only_an_existing_regular_file_qualifies(monkeypatch, tmp_path):
    from tldw_chatbook.Utils.file_manager_reveal import existing_regular_file

    present = tmp_path / "present.pdf"
    present.write_bytes(b"%PDF-1.4\n")
    # The relative spelling below names a real file from here, so only the
    # validator -- not a failed ``stat`` -- can refuse it.
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "folder"
    folder.mkdir()
    assert existing_regular_file((str(folder), str(tmp_path / "gone"), str(present))) == str(present)
    assert existing_regular_file((str(folder),)) == ""
    assert existing_regular_file(()) == ""
    # Pre-flight P5: path_validation refuses these before any stat.
    assert existing_regular_file(("present.pdf",)) == ""
    assert existing_regular_file((str(present) + "\x00",)) == ""


def test_reveal_refuses_a_path_path_validation_refuses(monkeypatch, tmp_path):
    """Pre-flight P5: a relative or NUL-bearing path never reaches argv."""
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    launcher = _host_seam(monkeypatch, reveal, "darwin")
    for bad in (Path("relative.pdf"), Path(str(tmp_path / "a.pdf") + "\x00")):
        with pytest.raises(ValueError):
            reveal.reveal_in_file_manager(bad)
    assert launcher.calls == []


# Plain ids: a node id is never a shell-safe place for these names.
@pytest.mark.parametrize(
    "name", list(_HOSTILE_NAMES.values()), ids=list(_HOSTILE_NAMES)
)
@pytest.mark.parametrize("platform", ["darwin", "win32", "linux"])
def test_a_hostile_file_name_reaches_argv_as_one_absolute_operand(
    monkeypatch, tmp_path, platform, name
):
    """Security: from the stored ``file://`` source to the command's argv.

    The name is created on disk, found through the loader's own chain
    (candidates, then the regular-file check), and revealed. Every command
    is an argv list with no shell; the path is ONE element that starts with
    the absolute root, so ``open``/``explorer`` can never read it as an
    option; ``gdbus`` gets it percent-encoded inside its one quoted GVariant
    string, so a quote or a newline cannot end that string early.
    """
    from tldw_chatbook.Library.library_media_viewer_state import (
        media_original_file_candidates,
    )
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    original = tmp_path / name
    original.write_bytes(b"%PDF-1.4\n")
    found = reveal.existing_regular_file(
        media_original_file_candidates(f"file://{original}")
    )
    assert found == str(original)

    launcher = _host_seam(monkeypatch, reveal, platform)

    assert reveal.reveal_in_file_manager(Path(found)) is True
    assert len(launcher.calls) == 1, launcher.calls
    kind, argv, kwargs = launcher.calls[0]
    assert type(argv) is list and all(type(part) is str for part in argv), argv
    assert not kwargs.get("shell"), kwargs
    assert {key: kwargs.get(key) for key in _DETACHED} == _DETACHED, kwargs
    if platform == "linux":
        assert kind == "run"
        assert argv[:2] == ["/usr/bin/gdbus", "call"], argv
        uri = original.as_uri()
        assert argv[-2] == f"['{uri}']", argv
        assert argv[-2].count("'") == 2 and "\n" not in argv[-2], argv
        assert str(original) not in argv, argv
    elif platform == "darwin":
        assert kind == "run"
        assert argv == ["/usr/bin/open", "-R", str(original)], argv
    elif "," in name:
        # m-3: the folder, not ``/select,`` (this tmp folder holds no comma).
        assert (kind, argv) == ("Popen", [_EXPLORER, str(original.parent)]), argv
    else:
        assert kind == "Popen"
        assert argv == [_EXPLORER, "/select,", str(original)], argv
    if platform != "linux":
        assert argv[-1].startswith("/") and argv.count(argv[-1]) == 1, argv


@pytest.mark.parametrize(
    "where",
    ["relative", "nul", "folder", "missing"],
)
def test_the_press_rechecks_and_refuses_what_is_not_a_present_file(
    monkeypatch, tmp_path, where
):
    """Pre-flight P5 and Review Focus 2: the press re-validates.

    The loader attaches only a validated, present file, so these targets can
    reach the press only by the file changing under the Reader (or a forged
    detail). Each one is refused with the honest copy and nothing launches.
    """
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.Utils import file_manager_reveal

    folder = tmp_path / "folder"
    folder.mkdir()
    # The relative target names a real file from the working directory, so
    # only the validator -- not a failed ``stat`` -- can refuse it.
    (tmp_path / "-R.pdf").write_bytes(b"%PDF-1.4\n")
    monkeypatch.chdir(tmp_path)
    target = {
        "relative": "-R.pdf",
        "nul": str(tmp_path / "a.pdf") + "\x00",
        "folder": str(folder),
        "missing": str(tmp_path / "gone.pdf"),
    }[where]
    revealed: list[Path] = []
    monkeypatch.setattr(
        file_manager_reveal,
        "reveal_in_file_manager",
        lambda path: revealed.append(Path(path)) or True,
    )
    toasts: list[tuple[str, dict[str, object]]] = []
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: toasts.append((message, kwargs))
        ),
        app=SimpleNamespace(call_from_thread=lambda fn, *a, **k: fn(*a, **k)),
    )

    LibraryMediaController._reveal_library_media_original(fake, target)

    assert revealed == []
    assert toasts == [
        ("The original file is no longer there.", {"severity": "warning"})
    ]


def test_a_reveal_that_raises_says_so_and_logs_no_path(monkeypatch, tmp_path):
    """A launcher failure gets the honest toast, and the persistent log names
    only the exception's type: a timed-out ``gdbus`` call's message carries
    its argv, which names the user's file."""
    import subprocess

    from loguru import logger

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.Utils import file_manager_reveal

    original = tmp_path / "private name.pdf"
    original.write_bytes(b"%PDF-1.4\n")

    def timed_out(path):
        raise subprocess.TimeoutExpired(["gdbus", f"['{Path(path).as_uri()}']"], 5)

    monkeypatch.setattr(file_manager_reveal, "reveal_in_file_manager", timed_out)
    toasts: list[tuple[str, dict[str, object]]] = []
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: toasts.append((message, kwargs))
        ),
        app=SimpleNamespace(call_from_thread=lambda fn, *a, **k: fn(*a, **k)),
    )
    logged: list[str] = []
    sink = logger.add(lambda line: logged.append(str(line)), level="WARNING")
    try:
        LibraryMediaController._reveal_library_media_original(fake, str(original))
    finally:
        logger.remove(sink)

    assert toasts == [("Couldn't open your file manager.", {"severity": "warning"})]
    assert any("TimeoutExpired" in line for line in logged), logged
    assert not any("private" in line for line in logged), logged


def _stand_in(detail=None):
    """A stand-in controller host: records toasts and the workers it starts.

    Carries the screen's real ``_safe_text`` because the round-0 loader read
    it -- so the REDs below fail on behaviour, not on a missing attribute --
    and binds the real worker body the open press starts, when it exists.
    """
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    toasts: list[tuple[str, dict[str, object]]] = []
    workers: list[tuple[object, dict[str, object]]] = []
    fake = SimpleNamespace(
        _library_media_detail=detail,
        _safe_text=LibraryScreen._safe_text,
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: toasts.append((message, kwargs))
        ),
        app=SimpleNamespace(call_from_thread=lambda fn, *a, **k: fn(*a, **k)),
        run_worker=lambda work, **kwargs: workers.append((work, kwargs)),
    )
    for name in ("_open_library_media_original_url", "_reveal_library_media_original"):
        body = getattr(LibraryMediaController, name, None)
        if body is not None:
            setattr(fake, name, partial(body, fake))
    return fake, toasts, workers


def _run_started_workers(workers) -> None:
    """Run each started worker's body here, as its thread would."""
    for work, _kwargs in workers:
        try:
            work()
        except Exception:
            # Round 0: a worker with ``exit_on_error=False`` died silently on
            # this -- the silence m-5 removes.
            pass


def test_a_folder_only_reveal_says_it_opened_the_folder(monkeypatch, tmp_path):
    """m-3: when Windows can only open the folder, the toast says so."""
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.Utils import file_manager_reveal

    original = tmp_path / "a,b.pdf"
    original.write_bytes(b"%PDF-1.4\n")
    revealed: list[Path] = []
    monkeypatch.setattr(
        file_manager_reveal,
        "reveal_in_file_manager",
        lambda path: revealed.append(Path(path)) or True,
    )
    monkeypatch.setattr(
        file_manager_reveal, "reveal_opens_folder_instead", lambda _p: True, raising=False
    )
    fake, toasts, _workers = _stand_in()

    LibraryMediaController._reveal_library_media_original(fake, str(original))

    assert revealed == [original]
    assert toasts == [
        (
            "Opened the original's folder: Windows can't select a file whose "
            "path has a comma.",
            {"severity": "information"},
        )
    ]


async def test_the_loader_never_stats_a_windows_unc_source(monkeypatch):
    """I-1 at the loader: under Windows a UNC source never reaches
    ``existing_regular_file`` (whose ``stat`` opens the SMB session), and the
    detail comes back with no reveal."""
    from tldw_chatbook.Library import library_media_viewer_state as state
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.Utils import file_manager_reveal

    monkeypatch.setattr(state, "sys", SimpleNamespace(platform="win32"), raising=False)
    probed: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        file_manager_reveal,
        "existing_regular_file",
        lambda candidates: probed.append(tuple(candidates)) or "",
    )
    detail = {"id": 1, "url": "file:////attacker.example/share/x.pdf"}
    fake, _toasts, _workers = _stand_in()

    result = await LibraryMediaController._annotate_library_media_original_file(
        fake, detail
    )

    assert probed == []
    assert result is detail


async def test_a_probe_that_raises_never_fails_the_detail_load(monkeypatch, tmp_path):
    """I-2: any error in the probe (a shut-down executor raises
    ``RuntimeError``) leaves the detail as loaded, with no reveal -- round 0
    let it escape ``_refresh_library_media_detail`` with the request still
    pending."""
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )
    from tldw_chatbook.Utils import file_manager_reveal

    def broken(_candidates):
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(file_manager_reveal, "existing_regular_file", broken)
    detail = {"id": 1, "url": f"file://{tmp_path / 'paper.pdf'}"}
    fake, _toasts, _workers = _stand_in()

    result = await LibraryMediaController._annotate_library_media_original_file(
        fake, detail
    )

    assert result is detail


async def test_a_reopen_joins_the_probe_that_still_hangs(monkeypatch, tmp_path):
    """N-1 (fix round 2): opening the same item again while its first probe
    still hangs waits on that probe -- one thread, not one per open -- and
    neither wait touches the shared default executor.

    R2-2 (fix round 3): the open that joins with a long wait receives that
    probe's result once it is released, and the finished probe leaves the
    registry -- it is a set of probes in flight, not a cache of answers.
    """
    import asyncio

    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_PATH_KEY,
        media_original_file_candidates,
    )
    from tldw_chatbook.UI.Library_Modules import library_media_controller as module
    from tldw_chatbook.Utils import file_manager_reveal

    original = tmp_path / "paper.pdf"
    release = threading.Event()
    probe_threads: list[threading.Thread] = []

    def hung(_candidates):
        probe_threads.append(threading.current_thread())
        release.wait(60)
        return str(original)

    monkeypatch.setattr(file_manager_reveal, "existing_regular_file", hung)
    monkeypatch.setattr(
        file_manager_reveal, "file_manager_reveal_label", lambda: "Show in folder"
    )
    detail = {"id": 1, "url": f"file://{original}"}
    key = media_original_file_candidates(detail["url"])
    annotate = module.LibraryMediaController._annotate_library_media_original_file
    fake, _toasts, _workers = _stand_in()
    try:
        monkeypatch.setattr(module, "_MEDIA_ORIGINAL_PROBE_TIMEOUT_S", 0.05)
        assert await annotate(fake, detail) is detail
        monkeypatch.setattr(module, "_MEDIA_ORIGINAL_PROBE_TIMEOUT_S", 10.0)
        joined = asyncio.ensure_future(annotate(fake, detail))
        for _ in range(3):
            await asyncio.sleep(0)
        assert not joined.done()
        release.set()
        result = await asyncio.wait_for(joined, 15)
    finally:
        release.set()
        for thread in probe_threads:
            thread.join(5)

    assert result.get(MEDIA_ORIGINAL_REVEAL_PATH_KEY) == str(original), result
    assert [(t.name, t.daemon) for t in probe_threads] == [
        ("library-original-probe", True)
    ], probe_threads
    assert key not in module._PENDING_ORIGINAL_PROBES


async def test_a_probe_thread_that_cannot_start_leaves_no_entry(monkeypatch, tmp_path):
    """R2-1 (fix round 3): when the process cannot start a thread, the entry
    is dropped, a waiter that already joined it is failed (not left on a
    future no thread will ever resolve), and the error reaches the caller --
    whose open falls back to no button. A left entry would make every later
    open of that source join it and wait out the full bound."""
    from tldw_chatbook.UI.Library_Modules import library_media_controller as module

    candidates = (str(tmp_path / "paper.pdf"),)
    joined: list = []

    class NoThread(threading.Thread):
        def start(self):
            joined.append(module._PENDING_ORIGINAL_PROBES.get(candidates))
            raise RuntimeError("can't start new thread")

    # m-10: the module's own ``threading`` name, never the global class.
    monkeypatch.setattr(module, "threading", SimpleNamespace(Thread=NoThread))

    with pytest.raises(RuntimeError, match="can't start new thread"):
        module._probe_original_file(candidates, lambda: ("", ""))

    assert candidates not in module._PENDING_ORIGINAL_PROBES
    assert joined and joined[0] is not None
    assert isinstance(joined[0].exception(timeout=0), RuntimeError)
    detail = {"id": 1, "url": f"file://{candidates[0]}"}
    fake, _toasts, _workers = _stand_in()
    assert (
        await module.LibraryMediaController._annotate_library_media_original_file(
            fake, detail
        )
        is detail
    )
    assert candidates not in module._PENDING_ORIGINAL_PROBES


def _local_files_stand_in(target: Path):
    """A stand-in Local Files screen for ``_inspect_hit``'s reveal branch."""
    statuses: list[str] = []
    widget = SimpleNamespace(
        update=lambda *_a: None, display=False, disabled=True, scroll_visible=lambda: None
    )
    request = object()
    fake = SimpleNamespace(
        query_one=lambda *_a: widget,
        _is_current=lambda current: current is request,
        _action_serial=7,
        _clear_request=lambda: None,
        _status=statuses.append,
    )
    service = SimpleNamespace(validate_binding_hits=lambda _search, _hits: (target,))
    return fake, (request, service, object()), statuses


@pytest.mark.parametrize("platform", ["win32", "darwin"])
async def test_local_files_says_when_it_opened_the_folder_instead(
    monkeypatch, tmp_path, platform
):
    """N-2 (fix round 2): Local Files shares the reveal module, so on
    Windows a path with a comma opens its folder there too; its status line
    now says so, in the Reader's words. Elsewhere a successful reveal still
    prints nothing."""
    from tldw_chatbook.UI.Screens import local_files_screen
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    _host_seam(monkeypatch, reveal, platform)
    target = tmp_path / "a,b.txt"
    revealed: list[Path] = []
    monkeypatch.setattr(
        local_files_screen, "_reveal_file", lambda path: revealed.append(path) or True
    )
    fake, published, statuses = _local_files_stand_in(target)

    await local_files_screen.LocalFilesScreen._inspect_hit(
        fake, published, object(), 7, True
    )

    assert revealed == [target]
    assert statuses == (
        [
            "Opened the original's folder: Windows can't select a file whose "
            "path has a comma."
        ]
        if platform == "win32"
        else []
    )


def _press_open_original(fake) -> None:
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    LibraryMediaController.handle_library_media_open_original(
        fake, SimpleNamespace(stop=lambda: None)
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/a\x1b[2Jb",
        "https://example.test/a\rb",
        "https://example.test/a\x7fb",
        "https://example.test/a\x9bb",
    ],
    ids=["escape", "carriage-return", "delete", "c1-csi"],
)
def test_a_web_address_with_control_characters_is_refused_with_copy(
    monkeypatch, url
):
    """m-4: the press refuses the address and says why; no browser starts."""
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda u, *_a, **_k: opened.append(u) or True)
    fake, toasts, workers = _stand_in({"url": url})

    _press_open_original(fake)
    _run_started_workers(workers)

    assert opened == []
    assert toasts == [
        (
            "This item's web address has control characters, so it wasn't opened.",
            {"severity": "warning"},
        )
    ]


@pytest.mark.parametrize("outcome", ["returns-false", "raises"])
def test_a_browser_that_does_not_open_says_so(monkeypatch, outcome):
    """m-5: ``webbrowser.open`` returning False (no browser on a headless
    host) or raising was silent; the worker now says so. Its name stays
    ``open-link`` (``test_external_action_workers`` pins the worker)."""
    opened: list[str] = []

    def browser(url, *_a, **_k):
        opened.append(url)
        if outcome == "raises":
            raise webbrowser.Error("could not locate runnable browser")
        return False

    monkeypatch.setattr(webbrowser, "open", browser)
    fake, toasts, workers = _stand_in({"url": "https://example.test/paper"})

    _press_open_original(fake)
    assert [kwargs["name"] for _work, kwargs in workers] == ["open-link"]
    _run_started_workers(workers)

    assert opened == ["https://example.test/paper"]
    assert toasts == [("Couldn't open a web browser.", {"severity": "warning"})]


# --- the Reader ---------------------------------------------------------------


def _items_with_url(url: str) -> list[dict[str, object]]:
    """Row 1 ("Interview Recording", backing id 1) carries ``url``."""
    items = _two_media_items()
    items[0]["url"] = url
    return items


def _patch_host(monkeypatch, *, label="Show in folder", reveals=True):
    """Patch the browser, and the reveal module when it exists.

    The reveal module is new in this task. On the base it does not import,
    so the Reader tests run unpatched there and fail on the labels More
    composes -- the behaviour RED AC#9 asks for -- not on this import.
    """
    revealed: list[Path] = []
    opened: list[str] = []
    monkeypatch.setattr(
        webbrowser, "open", lambda url, *_a, **_k: opened.append(url) or True
    )
    try:
        from tldw_chatbook.Utils import file_manager_reveal
    except ImportError:
        return revealed, opened
    monkeypatch.setattr(file_manager_reveal, "file_manager_reveal_label", lambda: label)
    monkeypatch.setattr(
        file_manager_reveal,
        "reveal_in_file_manager",
        lambda path: revealed.append(Path(path)) or reveals,
    )
    return revealed, opened


def _host(url: str):
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_items_with_url(url))
    toasts: list[str] = []
    app.notify = lambda message, **_kwargs: toasts.append(str(message))
    return LibraryProductionCSSHarness(app), toasts


async def _open_more(screen, pilot) -> list[str]:
    screen.query_one("#library-row-browse-media", Button).press()
    row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
    row.press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == "local:media:1"
        and screen._media_state.reader_session.pending_request is None
        and screen._media_state.detail is not None,
        message="row 1 never loaded",
    )
    # The detail lands in state before the Reader composes it: wait for the
    # control itself (under load the state wait alone raced it, NoMatches).
    more = await _wait_for_selector(screen, pilot, "#library-media-reader-more")
    more.press()
    grid = await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
    # "Move to trash" is the strip's last action for a local item: once it
    # is mounted, the strip's buttons are all there to read.
    await _wait_for_condition(
        pilot,
        lambda: bool(grid.query("#library-media-delete")),
        message="the More strip never finished composing",
    )
    return [str(button.label) for button in grid.query(Button)]


async def test_a_present_local_original_offers_reveal_and_reveals_it(
    monkeypatch, tmp_path
):
    """RED on d8e6e3b175: More read Edit metadata / Open original / Open
    manager / Move to trash, and Open original did nothing."""
    original = tmp_path / "paper retrieval practice.pdf"
    original.write_bytes(b"%PDF-1.4\n")
    revealed, opened = _patch_host(monkeypatch)
    host, _toasts = _host(f"file://{original}")
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        labels = await _open_more(screen, pilot)
        assert labels == ["Edit metadata", "Show in folder", "Move to trash"], labels
        assert not screen.query("#library-media-open")

        await _terminal_click(
            host, pilot, screen.query_one("#library-media-open-original", Button)
        )
        await _wait_for_condition(
            pilot, lambda: bool(revealed), message="the reveal never ran"
        )
        assert revealed == [original]
        assert opened == []


@pytest.mark.parametrize(
    "url",
    ["file:///nowhere/at/all/gone.pdf", "local://media/1"],
    ids=["missing-file", "local-scheme"],
)
async def test_a_source_with_no_reachable_original_offers_nothing(monkeypatch, url):
    """AC#6: no reveal, no "Open original", no "Open manager"."""
    _patch_host(monkeypatch)
    host, _toasts = _host(url)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        labels = await _open_more(screen, pilot)
        assert labels == ["Edit metadata", "Move to trash"], labels


async def test_a_reveal_that_cannot_act_says_so(monkeypatch, tmp_path):
    """Review Focus 2 and AC#6's "nothing does nothing silently": the file
    deleted after the Reader opened, then a file manager that refuses."""
    original = tmp_path / "paper.pdf"
    original.write_bytes(b"%PDF-1.4\n")
    revealed, _opened = _patch_host(monkeypatch, reveals=False)
    host, toasts = _host(f"file://{original}")
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_more(screen, pilot)
        reveal = screen.query_one("#library-media-open-original", Button)

        await _terminal_click(host, pilot, reveal)
        await _wait_for_condition(
            pilot,
            lambda: "Couldn't open your file manager." in toasts,
            message=lambda: f"no refusal toast: {toasts!r}",
        )
        assert revealed == [original]

        original.unlink()
        # A Button ignores a click while its 0.2 s press effect (``-active``)
        # still shows; the user's second click comes after it.
        await _wait_for_condition(
            pilot,
            lambda: not reveal.has_class("-active"),
            message="the first press's effect never cleared",
        )
        await _terminal_click(host, pilot, reveal)
        await _wait_for_condition(
            pilot,
            lambda: "The original file is no longer there." in toasts,
            message=lambda: f"no missing-file toast: {toasts!r}",
        )
        assert revealed == [original]


async def test_an_http_original_still_opens_in_the_browser(monkeypatch):
    """Guard: http(s) keeps "Open original" and the browser hand-off."""
    revealed, opened = _patch_host(monkeypatch)
    host, _toasts = _host("https://example.test/paper")
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        labels = await _open_more(screen, pilot)
        assert labels == ["Edit metadata", "Open original", "Move to trash"], labels
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-open-original", Button)
        )
        await _wait_for_condition(pilot, lambda: bool(opened), message="never opened")
        assert opened == ["https://example.test/paper"]
        assert revealed == []
        assert _toasts == []


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


async def test_a_hung_original_probe_never_holds_the_items_content(
    monkeypatch, tmp_path
):
    """I-2: the load-time probe is bounded.

    An original on a dead network mount can hang its ``stat`` for minutes.
    Round 0 awaited it unbounded before storing the detail, so the item's
    stored content (in the DB; it needs no original) never showed. The
    probe here never returns until released: the Reader still shows the
    content, More offers no reveal, and the item stays usable.
    """
    from tldw_chatbook.Utils import file_manager_reveal

    original = tmp_path / "paper.pdf"
    original.write_bytes(b"%PDF-1.4\n")
    _patch_host(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    probe_threads: list[threading.Thread] = []

    def hung(_candidates):
        probe_threads.append(threading.current_thread())
        entered.set()
        release.wait(60)
        return ""

    monkeypatch.setattr(file_manager_reveal, "existing_regular_file", hung)
    host, _toasts = _host(f"file://{original}")
    async with host.run_test(size=SIZE) as pilot:
        try:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            labels = await _open_more(screen, pilot)
            assert entered.is_set() and not release.is_set()
            # Fix round 2 (N-1): the hung probe holds its own daemon thread,
            # never one of the shared default executor's workers (named
            # ``asyncio_N``, joined at exit -- so a hung one held quit).
            assert [(t.name, t.daemon) for t in probe_threads] == [
                ("library-original-probe", True)
            ], probe_threads
            assert labels == ["Edit metadata", "Move to trash"], labels
            content = screen.query_one("#library-media-viewer-content")
            await _wait_for_condition(
                pilot,
                lambda: "Full transcript: the interview recording"
                in _painted(host, content.region),
                message=lambda: f"content never painted: {_painted(host, content.region)!r}",
            )
        finally:
            release.set()


@pytest.mark.parametrize("case", ["nul", "angle-brackets"])
async def test_the_loader_reads_the_stored_source_not_a_sanitized_copy(
    monkeypatch, tmp_path, case
):
    """I-3: round 0 validated ``_safe_text(url)``, which deletes NUL, ``<``
    and ``>`` -- so ``…/a<NUL>b.pdf`` (no file can carry a NUL) was rewritten
    to ``…/ab.pdf`` and revealed THAT file. Through the real detail load,
    the stored source is what is validated: a NUL source offers nothing, and
    ``a<b>.pdf`` reveals exactly itself, not its sanitized namesake."""
    decoy = tmp_path / "ab.pdf"
    decoy.write_bytes(b"%PDF-1.4\n")
    named = tmp_path / "a<b>.pdf"
    if case == "nul":
        url = f"file://{tmp_path}/a\x00b.pdf"
    else:
        named.write_bytes(b"%PDF-1.4\n")
        url = f"file://{named}"
    revealed, _opened = _patch_host(monkeypatch)
    host, _toasts = _host(url)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        labels = await _open_more(screen, pilot)
        if case == "nul":
            assert labels == ["Edit metadata", "Move to trash"], labels
            return
        assert labels == ["Edit metadata", "Show in folder", "Move to trash"], labels
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-open-original", Button)
        )
        await _wait_for_condition(
            pilot, lambda: bool(revealed), message="the reveal never ran"
        )
        assert revealed == [named]


@pytest.mark.parametrize("starts", [True, False], ids=["thread", "no-thread"])
def test_the_reveal_press_runs_on_its_own_daemon_thread(monkeypatch, tmp_path, starts):
    """Final review M-1, the load probe's rule (fix round 2, N-1) at the press:
    the re-check is an unbounded ``stat`` and the launch waits up to 5 s, so
    a mount that died since the Reader loaded must not hold one of the shared
    default executor's workers (Textual's thread workers run there) or quit.
    The whole reveal runs on its own daemon thread, and a process that cannot
    start one says so instead of raising out of the press.

    RED on 923dff90f0: the press started a thread worker and no thread ran.
    """
    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
        MEDIA_ORIGINAL_REVEAL_PATH_KEY,
    )
    from tldw_chatbook.UI.Library_Modules import library_media_controller as module
    from tldw_chatbook.Utils import file_manager_reveal

    original = tmp_path / "paper.pdf"
    original.write_bytes(b"%PDF-1.4\n")
    done = threading.Event()
    ran_on: list[threading.Thread] = []

    def checked(_candidates):
        ran_on.append(threading.current_thread())
        return str(original)

    def revealed(_path):
        ran_on.append(threading.current_thread())
        done.set()
        return True

    monkeypatch.setattr(file_manager_reveal, "existing_regular_file", checked)
    monkeypatch.setattr(file_manager_reveal, "reveal_in_file_manager", revealed)
    monkeypatch.setattr(file_manager_reveal, "reveal_opens_folder_instead", lambda _p: False)
    if not starts:

        class NoThread(threading.Thread):
            def start(self):
                raise RuntimeError("can't start new thread")

        # m-10: the module's own ``threading`` name, never the global class.
        monkeypatch.setattr(module, "threading", SimpleNamespace(Thread=NoThread))
    detail = {
        "url": f"file://{original}",
        MEDIA_ORIGINAL_REVEAL_PATH_KEY: str(original),
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY: "Show in folder",
    }
    fake, toasts, workers = _stand_in(detail)

    module.LibraryMediaController.handle_library_media_open_original(
        fake, SimpleNamespace(stop=lambda: None)
    )

    assert workers == []
    if starts:
        assert done.wait(10), "the reveal never ran"
        assert [(t.name, t.daemon) for t in ran_on] == [
            ("library-original-reveal", True)
        ] * 2
        assert toasts == []
    else:
        assert ran_on == []
        assert toasts == [("Couldn't open your file manager.", {"severity": "warning"})]


async def test_a_reveal_that_finishes_after_the_app_stopped_raises_nothing(
    monkeypatch, tmp_path
):
    """Final re-review NI-2: the reveal runs on its own daemon thread, and an
    app that stops before it finishes (``App.run``'s teardown drops its loop)
    makes the marshal back raise. That must not reach ``threading.excepthook``
    -- a traceback over the terminal; the meetings dismiss thread's rule.

    RED on 0a7ebb1bcb: the hook received ``RuntimeError: App is not running``.
    """
    import asyncio

    from textual.app import App

    from tldw_chatbook.Library.library_media_viewer_state import (
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
        MEDIA_ORIGINAL_REVEAL_PATH_KEY,
    )
    from tldw_chatbook.UI.Library_Modules import library_media_controller as module
    from tldw_chatbook.Utils import file_manager_reveal

    app = App()
    async with app.run_test():
        pass
    # ``App.run``'s own teardown, which ``run_test`` leaves undone.
    app._loop = None
    app._thread_id = 0
    release = threading.Event()
    hooked: list[str] = []
    monkeypatch.setattr(
        threading,
        "excepthook",
        lambda args: hooked.append(f"{args.exc_type.__name__}: {args.exc_value}"),
    )

    def checked(_candidates):
        release.wait(10)  # the press's re-check, still running when the app stops
        return ""  # -> "The original file is no longer there."

    monkeypatch.setattr(file_manager_reveal, "existing_regular_file", checked)
    original = tmp_path / "paper.pdf"
    detail = {
        "url": f"file://{original}",
        MEDIA_ORIGINAL_REVEAL_PATH_KEY: str(original),
        MEDIA_ORIGINAL_REVEAL_LABEL_KEY: "Show in folder",
    }
    fake, _toasts, _workers = _stand_in(detail)
    fake.app = app
    module.LibraryMediaController.handle_library_media_open_original(
        fake, SimpleNamespace(stop=lambda: None)
    )
    [reveal] = [t for t in threading.enumerate() if t.name == "library-original-reveal"]
    release.set()
    await asyncio.to_thread(reveal.join, 10)
    assert not reveal.is_alive()
    assert hooked == []
