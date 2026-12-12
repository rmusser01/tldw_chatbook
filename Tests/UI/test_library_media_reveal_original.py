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
"""

from __future__ import annotations

import webbrowser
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


# --- the reveal module ------------------------------------------------------


def test_reveal_label_and_command_follow_the_host(monkeypatch, tmp_path):
    from tldw_chatbook.Utils import file_manager_reveal as reveal

    calls: list[list[str]] = []
    monkeypatch.setattr(reveal.subprocess, "Popen", lambda argv, **_k: calls.append(argv))
    target = tmp_path / "a b.pdf"

    monkeypatch.setattr(reveal.sys, "platform", "darwin")
    assert reveal.file_manager_reveal_label() == "Show in Finder"
    assert reveal.reveal_in_file_manager(target) is True
    assert calls == [["/usr/bin/open", "-R", str(target)]]

    monkeypatch.setattr(reveal.sys, "platform", "linux")
    monkeypatch.setattr(reveal.shutil, "which", lambda _name: None)
    assert reveal.file_manager_reveal_label() == ""
    assert reveal.reveal_in_file_manager(target) is False
    assert len(calls) == 1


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

    calls: list[list[str]] = []
    monkeypatch.setattr(reveal.subprocess, "Popen", lambda argv, **_k: calls.append(argv))
    monkeypatch.setattr(reveal.sys, "platform", "darwin")
    for bad in (Path("relative.pdf"), Path(str(tmp_path / "a.pdf") + "\x00")):
        with pytest.raises(ValueError):
            reveal.reveal_in_file_manager(bad)
    assert calls == []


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

    launched: list[tuple[object, dict[str, object]]] = []

    def record(argv, **kwargs):
        launched.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(reveal.subprocess, "Popen", record)
    monkeypatch.setattr(reveal.subprocess, "run", record)
    monkeypatch.setattr(reveal.sys, "platform", platform)
    monkeypatch.setattr(reveal.shutil, "which", lambda _name: "/usr/bin/gdbus")

    assert reveal.reveal_in_file_manager(Path(found)) is True
    assert len(launched) == 1, launched
    argv, kwargs = launched[0]
    assert type(argv) is list and all(type(part) is str for part in argv), argv
    assert not kwargs.get("shell"), kwargs
    if platform == "linux":
        assert argv[:2] == ["/usr/bin/gdbus", "call"], argv
        uri = original.as_uri()
        assert argv[-2] == f"['{uri}']", argv
        assert argv[-2].count("'") == 2 and "\n" not in argv[-2], argv
        assert str(original) not in argv, argv
    elif platform == "darwin":
        assert argv == ["/usr/bin/open", "-R", str(original)], argv
    else:
        assert argv[0].endswith("explorer.exe"), argv
        assert argv[1:] == ["/select,", str(original)], argv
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
    monkeypatch.setattr(webbrowser, "open", lambda url, *_a, **_k: opened.append(url))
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
