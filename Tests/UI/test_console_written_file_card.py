"""A written file's tool row names its path and opens or reveals it (TASK-47866).

The 2026-12-19 walkthrough's fs_write row read "wrote 1760 characters", a
sha256 and a size, with no folder and no way to open the result. The row now
leads with the full path, keeps the hash and size in its expandable details,
and offers Open (browser for HTML) and the host's reveal action.

Every launch here is stubbed: no test opens an app or a file manager.
"""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_console_assistant_turn import ActivityHarness
from tldw_chatbook.Chat.console_chat_models import ConsoleActivityPresentation
from tldw_chatbook.Utils import file_manager_reveal as launcher
from tldw_chatbook.Widgets.Console.console_assistant_turn import (
    ConsoleActivityDisclosure,
)

_RESULT = f"wrote 9 characters to index.html\nsha256: {'a' * 64}\nsize: 9"


@pytest.fixture(autouse=True)
def _graphical_display(monkeypatch):
    # Off macOS/Windows, Open is offered only with a display (round 3); a
    # headless Linux runner must still see the button these tests click.
    monkeypatch.setenv("DISPLAY", ":0")


def _write_row(path: str, *, status: str = "success") -> ConsoleActivityDisclosure:
    presentation = ConsoleActivityPresentation(
        "tool",
        "fs_write",
        status,
        call_id="call-1",
        result_preview=_RESULT,
        written_path=path if status == "success" else "",
    )
    return ConsoleActivityDisclosure(
        "write-1",
        "fs_write",
        status,
        detail_widgets=(Static(f"Result\n{_RESULT}", classes="console-tool-detail"),),
        tool_presentation=presentation,
    )


async def _until(pilot, ready) -> None:
    # Thread workers on a shared, loaded machine: wait up to 10 s.
    for _ in range(200):
        if ready():
            return
        await pilot.pause(0.05)


async def _click(pilot, selector: str) -> None:
    # A Button ignores clicks during its 0.2 s "-active" press flash.
    button = pilot.app.query_one(selector, Button)
    await _until(pilot, lambda: not button.has_class("-active"))
    await pilot.click(selector)


def _text(widget: Static) -> str:
    return str(getattr(widget.content, "plain", widget.content))


def _preview_text(app) -> str:
    return _text(app.query_one(".console-tool-preview", Static))


@pytest.mark.asyncio
async def test_a_written_file_row_names_the_path_and_keeps_hashes_in_details(
    tmp_path, monkeypatch
):
    page = tmp_path / "game" / "index.html"
    page.parent.mkdir()
    page.write_text("<p>hi</p>", encoding="utf-8")
    monkeypatch.setattr(launcher, "file_manager_reveal_label", lambda: "Show in Finder")
    app = ActivityHarness(_write_row(str(page)))
    async with app.run_test(size=(160, 20)) as pilot:
        await pilot.pause()
        preview = _preview_text(app)
        assert str(page) in preview
        assert "sha256" not in preview and "size:" not in preview
        labels = [
            str(button.label)
            for button in app.query(".console-written-file-action").results(Button)
            if button.display
        ]
        assert labels == ["Open in browser", "Show in Finder"]

        # The details toggle still holds the full result, hashes included.
        await pilot.click("#console-activity-header-write-1")
        await pilot.pause()
        detail = app.query_one(".console-tool-detail", Static)
        assert detail.visible and "sha256" in _text(detail)


@pytest.mark.asyncio
async def test_a_failed_write_offers_no_file_actions(tmp_path):
    app = ActivityHarness(_write_row(str(tmp_path / "x.txt"), status="failed"))
    async with app.run_test(size=(160, 20)) as pilot:
        await pilot.pause()
        assert not [
            button
            for button in app.query(".console-written-file-action").results(Button)
            if button.display
        ]
        assert "sha256" in _preview_text(app)


@pytest.mark.asyncio
async def test_the_buttons_run_the_stubbed_launchers_with_the_exact_path(
    tmp_path, monkeypatch
):
    notes = tmp_path / "notes.txt"
    notes.write_text("hi", encoding="utf-8")
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(launcher, "file_manager_reveal_label", lambda: "Show in folder")
    monkeypatch.setattr(
        launcher, "open_file", lambda path: calls.append(("open", path)) or True
    )
    monkeypatch.setattr(
        launcher,
        "reveal_in_file_manager",
        lambda path: calls.append(("reveal", path)) or True,
    )
    app = ActivityHarness(_write_row(str(notes)))
    async with app.run_test(size=(160, 20)) as pilot:
        await pilot.pause()
        open_button = app.query_one("#console-written-file-open-write-1", Button)
        assert str(open_button.label) == "Open"
        for button, count in (("open", 1), ("reveal", 2)):
            await _click(pilot, f"#console-written-file-{button}-write-1")
            await _until(pilot, lambda count=count: len(calls) == count)
        assert calls == [("open", notes), ("reveal", notes)]

        notes.unlink()
        notices: list[str] = []
        monkeypatch.setattr(
            app, "notify", lambda message, **_kw: notices.append(message)
        )
        await _click(pilot, "#console-written-file-open-write-1")
        await _until(pilot, lambda: notices)
        assert calls == [("open", notes), ("reveal", notes)]
        assert notices and "no longer there" in notices[0]


@pytest.mark.asyncio
async def test_a_click_leaves_focus_alone_and_a_link_swapped_in_opens_nothing(
    tmp_path, monkeypatch
):
    """TASK-47863/47866 review: a clicked file button keeps no focus (the
    transcript's letter keys stay off), and a symlink put where the written
    file was is refused at click time instead of opened."""
    notes = tmp_path / "notes.txt"
    notes.write_text("hi", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("not the written file", encoding="utf-8")
    calls: list[object] = []
    notices: list[str] = []
    monkeypatch.setattr(launcher, "file_manager_reveal_label", lambda: "Show in folder")
    monkeypatch.setattr(launcher, "open_file", lambda path: calls.append(path) or True)
    app = ActivityHarness(_write_row(os.path.realpath(notes)))
    async with app.run_test(size=(160, 20)) as pilot:
        await pilot.pause()
        monkeypatch.setattr(
            app, "notify", lambda message, **_kw: notices.append(message)
        )
        before = app.focused
        await _click(pilot, "#console-written-file-open-write-1")
        await _until(pilot, lambda: calls)
        assert calls and app.focused is before, f"the click focused {app.focused!r}"

        notes.unlink()
        notes.symlink_to(elsewhere)
        await _click(pilot, "#console-written-file-open-write-1")
        await _until(pilot, lambda: notices)
        assert len(calls) == 1
        assert notices and "changed since it was written" in notices[0]


class _Launcher:
    DEVNULL = subprocess.DEVNULL

    def __init__(self) -> None:
        self.calls: list = []

    def run(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)


_DETACHED = {
    "stdin": subprocess.DEVNULL,
    "stdout": subprocess.DEVNULL,
    "stderr": subprocess.DEVNULL,
}


@pytest.mark.parametrize(
    ("platform", "expected"),
    (("darwin", ["/usr/bin/open"]), ("linux", ["/usr/bin/xdg-open"])),
)
def test_open_hands_a_document_to_the_default_app_as_one_argv_operand(
    tmp_path, monkeypatch, platform, expected
):
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        launcher, "shutil", SimpleNamespace(which=lambda _name: "/usr/bin/xdg-open")
    )
    target = tmp_path / "a b; $(x).txt"
    target.write_text("hi", encoding="utf-8")

    assert launcher.open_file(target) is True
    ((command, kwargs),) = fake.calls
    assert command == [*expected, str(target)]
    assert {key: kwargs.get(key) for key in _DETACHED} == _DETACHED
    assert (kwargs.get("timeout"), kwargs.get("check"), kwargs.get("shell")) == (
        5,
        False,
        None,
    )
    # Round 3 review: its own session, so a terminal fallback (w3m) that
    # outlives the timeout cannot open /dev/tty and take over the TUI.
    assert kwargs.get("start_new_session") is True


def test_open_is_hidden_on_linux_without_a_display(tmp_path, monkeypatch):
    """Round 3 review: over SSH with no display, xdg-open falls back to a
    terminal browser that opens /dev/tty itself; Open is not offered."""
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        launcher, "shutil", SimpleNamespace(which=lambda _name: "/usr/bin/xdg-open")
    )
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")

    assert launcher.open_label(report) == ""
    with pytest.raises(ValueError):
        launcher.open_file(report)
    assert fake.calls == []
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert launcher.open_label(report) == "Open"


def test_open_refuses_anything_but_a_regular_file(tmp_path, monkeypatch):
    """Round 3 review: ``open_file`` checks the type itself, not only callers."""
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="darwin"))
    folder = tmp_path / "folder.txt"
    folder.mkdir()
    for refused in (folder, tmp_path / "missing.txt"):
        with pytest.raises(ValueError):
            launcher.open_file(refused)
    assert fake.calls == []


@pytest.mark.parametrize(
    ("platform", "expected"),
    (("darwin", ["/usr/bin/open"]), ("linux", ["/usr/bin/xdg-open"])),
)
def test_open_sends_html_to_the_detached_opener_never_webbrowser(
    tmp_path, monkeypatch, platform, expected
):
    """TASK-47866 review: ``webbrowser`` inherits the TUI's stdio on Linux
    and runs a text browser in the terminal over SSH; HTML takes the same
    argv-only, DEVNULL launch as every other document."""
    assert not hasattr(launcher, "webbrowser")
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        launcher, "shutil", SimpleNamespace(which=lambda _name: "/usr/bin/xdg-open")
    )
    page = tmp_path / "index.HTML"
    page.write_text("<p>hi</p>", encoding="utf-8")

    assert launcher.open_label(page) == "Open in browser"
    assert launcher.open_file(page) is True
    ((command, kwargs),) = fake.calls
    assert command == [*expected, str(page)]
    assert {key: kwargs.get(key) for key in _DETACHED} == _DETACHED


def test_windows_documents_go_to_startfile(tmp_path, monkeypatch):
    started: list[str] = []
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        launcher,
        "os",
        SimpleNamespace(fspath=os.fspath, environ=os.environ, startfile=started.append),
    )
    monkeypatch.setattr(launcher, "_validate_reveal_path", lambda value: value)
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    assert launcher.open_file(tmp_path / "notes.txt") is True
    assert started == [str(tmp_path / "notes.txt")]


@pytest.mark.parametrize(
    "name",
    [
        "run.command", "setup.exe", "go.sh", "x.BAT", "a.py",
        # Macro-capable office formats are revealed, not opened (reviews).
        "a.doc", "b.XLS", "c.ppt", "d.docm", "e.xlsm", "f.pptm",
        "g.odt", "h.ods", "i.odp",
    ],
)  # fmt: skip
def test_open_refuses_files_the_system_would_run(tmp_path, monkeypatch, name):
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="darwin"))
    (tmp_path / name).write_text("x", encoding="utf-8")

    assert launcher.open_label(tmp_path / name) == ""
    with pytest.raises(ValueError):
        launcher.open_file(tmp_path / name)
    assert fake.calls == []


def test_open_judges_and_opens_the_file_a_link_resolves_to(tmp_path, monkeypatch):
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="darwin"))
    script = tmp_path / "run.sh"
    script.write_text("echo hi", encoding="utf-8")
    disguised = tmp_path / "notes.txt"
    disguised.symlink_to(script)
    with pytest.raises(ValueError):
        launcher.open_file(disguised)
    assert fake.calls == []

    real = tmp_path / "real.pdf"
    real.write_bytes(b"%PDF")
    link = tmp_path / "link.pdf"
    link.symlink_to(real)
    assert launcher.open_file(link) is True
    assert fake.calls[0][0] == ["/usr/bin/open", str(real.resolve())]


def test_open_refuses_a_relative_or_nul_path(monkeypatch):
    fake = _Launcher()
    monkeypatch.setattr(launcher, "subprocess", fake)
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(platform="darwin"))
    for bad in ("notes.txt", "/tmp/a\x00b.txt"):
        with pytest.raises(ValueError):
            launcher.open_file(bad)
    assert fake.calls == []


def test_a_tracked_write_reaches_the_card_and_the_transcript_details(tmp_path):
    """Producer to card: the tracked row's preview names the path; the
    transcript's expanded details still carry the hash and the size."""
    from tldw_chatbook.Agents.agent_models import AgentStep, ToolPathTarget
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_tool_activity import ConsoleToolActivity
    from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

    page = tmp_path / "index.html"
    page.write_text("<p>hi</p>", encoding="utf-8")
    store = ConsoleChatStore()
    session = store.ensure_session()
    def tracked(remote: bool):
        activity = ConsoleToolActivity(
            store,
            session.id,
            path_targets=lambda _tool, _args: (ToolPathTarget(path=page, kind="exact"),),
            root_is_remote=lambda _tool, _args: remote,
        )
        activity.observe(
            AgentStep(
                index=1,
                kind="tool_proposed",
                tool_name="fs_write",
                call_id="w",
                args={"path": "index.html", "content": "<p>hi</p>"},
            ),
            1,
        )
        step = AgentStep(
            index=2, kind="tool_result", tool_name="fs_write", call_id="w", result=_RESULT
        )
        assert activity.complete(
            step,
            ConsoleActivityPresentation("tool", "fs_write", "success"),
            f"⚙ fs_write → {_RESULT}",
            None,
            record_trajectory=False,
        )
        return store.messages_for_session(session.id)[-1]

    # A remote root's lexical path can match a local file: still no actions.
    assert tracked(remote=True).activity_presentation.written_path == ""
    message = tracked(remote=False)
    presentation = message.activity_presentation
    assert presentation.written_path == os.path.realpath(page)
    card = ConsoleActivityDisclosure(
        message.id, "fs_write", "success", tool_presentation=presentation
    )
    assert card.preview._output == f"Wrote {page}"
    detail = ConsoleTranscript()._activity_components(message, ()).detail_widgets[0]
    assert "sha256" in str(detail.render()) and "size: 9" in str(detail.render())
