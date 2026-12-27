"""The Console's Outputs section, mounted in the real Inspector rail (TASK-38935)."""

from __future__ import annotations

import asyncio
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from loguru import logger
from textual.widgets import Button, Static

from Tests.Chat.test_console_outputs_reader import WORKSPACE, Chat
from Tests.UI.console_rail_section_helpers import _wait_for_console_quiet
from Tests.UI.test_console_tools_inspector_wiring import (
    _console_pilot_with_temp_db,
    _reset_console_rail_state,  # noqa: F401 -- autouse fixture
    _scroll_and_click_rail_control,
)
from Tests.UI.test_console_tools_inspector_wiring import _until as _until_within
from tldw_chatbook.Chat import console_outputs_reader
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    GenerationVariantMeta,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_outputs import (
    TITLE_COLUMN,
    MediaFact,
    OutputEntry,
    OutputsSnapshot,
    ReplyRef,
)
from tldw_chatbook.Chat.console_rail_state import coerce_console_rail_preferences
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.UI.Console_Modules import outputs_section, review_selection, wiring
from tldw_chatbook.UI.Console_Modules.view_workers import (
    capture_console_view_workers,
    drain_console_view_workers,
)
from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    VIEW_ALL_BUSY_LABEL,
    ConsoleInspectorSection,
)
from tldw_chatbook.Workspaces.change_revert import RevertOutcome
from tldw_chatbook.Workspaces.change_review_finalization import (
    ChangeReviewFinalizationCoordinator,
    ChangeReviewPublicationSignal,
)
from tldw_chatbook.Workspaces.change_turn_tracker import ChangeTurnTracker

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

SECTION = "#console-outputs-section"
TOGGLE = "#console-inspector-section-outputs-toggle"
REFRESH = "#console-inspector-section-outputs-view-all"
READING = "Reading outputs…"
EMPTY = "No outputs in this conversation yet."


async def _until(pilot, predicate, desc):
    await _until_within(pilot, predicate, max_wait_seconds=30.0, desc=desc)


def _entry(title, *, key=None, at=None):
    created = at or datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    return OutputEntry(
        key=key or f"note:{title}",
        kind="Note",
        title=title,
        status="saved",
        tone="",
        reply=ReplyRef(True, created, 1),
        created_at=created,
    )


class Reader:
    """Stands in for ``read_outputs``: records each request and can be held."""

    def __init__(self):
        self.requests = []
        self.threads = []
        self.answers = {}
        self.gates = {}
        self.ended = []

    def __call__(self, request, _sources):
        number = len(self.requests)
        self.requests.append(request)
        self.threads.append(threading.current_thread())
        gate = self.gates.get(number)
        if gate is not None:
            assert gate.wait(30)
        self.ended.append(number)
        answer = self.answers.get(number)
        return answer or OutputsSnapshot((_entry(f"read {number}"),))

    def hold(self, number):
        self.gates[number] = threading.Event()
        return self.gates[number]


@pytest.fixture
def reader(monkeypatch):
    fake = Reader()
    monkeypatch.setattr(console_outputs_reader, "read_outputs", fake)
    yield fake
    for gate in fake.gates.values():
        gate.set()


@asynccontextmanager
async def _console(tmp_path, size=(160, 45)):
    async with _console_pilot_with_temp_db(
        tmp_path, size=size, name="outputs.sqlite"
    ) as parts:
        pilot, screen, store, session, db, _persistence, _conversation = parts
        await _wait_for_console_quiet(pilot, screen)
        yield SimpleNamespace(
            pilot=pilot, screen=screen, store=store, session=session, db=db
        )


async def _open_panel(console):
    console.screen._set_console_rail_preference(right_open=True)
    await _until(
        console.pilot,
        lambda: (
            (toggles := console.screen.query(TOGGLE))
            and toggles[0].region.area > 0
            and not console.screen.query_one(
                "#console-right-rail"
            )._outer_reconcile_scheduled
        ),
        "the panel laid out with the Outputs section",
    )
    return console.screen.query_one(SECTION, ConsoleInspectorSection)


async def _open_section(console):
    section = await _open_panel(console)
    await _scroll_and_click_rail_control(console.pilot, console.screen, TOGGLE)
    await _until(console.pilot, lambda: section.open, "the Outputs section open")
    return section


async def _landed(console, section):
    """Wait until a finished read is what the section shows and paints."""
    await _until(
        console.pilot,
        lambda: (
            section.notice != READING
            and not section._view_all_busy
            and len(section.query(".console-inspector-section-row"))
            == len(section.rows)
        ),
        "the read shown",
    )


async def _press_refresh(console):
    """Press Refresh once it is mounted: a landed read may still be rebuilding it."""
    await _until(console.pilot, lambda: console.screen.query(REFRESH), "Refresh")
    console.screen.query_one(REFRESH, Button).press()


def _reading(console):
    """Return whether any read, replaced ones included, has yet to end."""
    return any(
        worker.group == "console-outputs" and not worker._task.done()
        for worker in console.screen.workers
    )


def _titles(section):
    return [row.primary_text[TITLE_COLUMN:] for row in section.rows]


def _add(console, role, text, *, session=None):
    return console.store.append_message(
        (session or console.session).id, role=role, content=text, persist=True
    )


def _run(console, status):
    console.screen._ensure_console_chat_controller()._set_run_state(
        ConsoleRunState(status), session_id=console.session.id
    )


async def _sync(console, times=3):
    """Run the Console's own sync, as each poll tick does."""
    for _ in range(times):
        console.screen._sync_console_rail_and_controls()
        await console.pilot.pause()


async def _reads(console, reader, section, count):
    """Wait for exactly ``count`` reads, then prove more syncs add none."""
    await _until(
        console.pilot, lambda: len(reader.requests) >= count, f"read number {count}"
    )
    await _landed(console, section)
    await _sync(console)
    assert len(reader.requests) == count


async def test_section_sits_below_tools_and_starts_collapsed_with_no_count(tmp_path):
    async with _console(tmp_path) as console:
        assert not console.screen.query(SECTION)
        section = await _open_panel(console)

        ids = [c.id for c in section.parent.children]
        assert ids.index("console-outputs-section") == (
            ids.index("console-tools-section") + 1
        )
        assert section.open is False
        assert section.summary == ""
        assert not section.query("#console-inspector-section-outputs-summary")


async def test_nothing_is_read_while_the_panel_or_section_is_closed(tmp_path, reader):
    async with _console(tmp_path) as console:
        section = await _open_panel(console)
        _add(console, ConsoleMessageRole.USER, "question")
        await _sync(console)
        assert reader.requests == []

        await _scroll_and_click_rail_control(console.pilot, console.screen, TOGGLE)
        await _reads(console, reader, section, 1)

        # Panel closed, section still open.
        console.screen._set_console_rail_preference(right_open=False)
        _add(console, ConsoleMessageRole.ASSISTANT, "answer")
        await _sync(console)
        assert len(reader.requests) == 1
        assert section.rows == ()

        console.screen._set_console_rail_preference(right_open=True)
        await _reads(console, reader, section, 2)

        # Section closed, panel still open.
        await _scroll_and_click_rail_control(console.pilot, console.screen, TOGGLE)
        await _until(console.pilot, lambda: not section.open, "the section closed")
        _add(console, ConsoleMessageRole.USER, "again")
        await _sync(console)
        assert len(reader.requests) == 2
        assert section.summary == ""


async def test_opening_reads_off_the_ui_thread_and_open_state_is_remembered(
    tmp_path, reader
):
    async with _console(tmp_path) as console:
        gate = reader.hold(0)
        section = await _open_section(console)
        await _until(console.pilot, lambda: reader.requests, "the read started")

        assert reader.threads[0] is not threading.main_thread()
        assert section.notice == READING
        refresh = section.query_one(REFRESH, Button)
        assert str(refresh.label) == VIEW_ALL_BUSY_LABEL
        gate.set()
        await _landed(console, section)
        assert str(refresh.label) == "Refresh"
        assert section.summary == "1"

        key = console.screen._current_console_rail_state().persistence_key
        stored = console.screen._console_rail_state_config()[key]
        assert coerce_console_rail_preferences(stored).outputs_open is True
        # What a restart composes from the stored state.
        await console.screen.query_one("#console-right-rail").recompose()
        rebuilt = console.screen.query_one(SECTION, ConsoleInspectorSection)
        assert rebuilt is not section and rebuilt.open is True
        await _sync(console)
        await _landed(console, rebuilt)
        assert _titles(rebuilt) == ["read 1"]


def _wire_real_owners(console, chat, monkeypatch):
    """Show the reader suite's saved chat, with its own owners, in the Console."""
    app = console.screen.app_instance
    notes = NotesInteropService(chat.path, "outputs-test", global_db_to_use=chat.db)
    app.notes_scope_service = NotesScopeService(notes, None)
    app.notes_user_id = "outputs-test"
    app.local_chatbook_service = chat.chatbooks
    app.workspace_registry_service = chat.registry
    app.generated_video_store = chat.videos
    console.screen._console_runtime()._canvas_controller = chat.canvas
    # Its own seam: the rest of the Console needs a whole agent bridge.
    monkeypatch.setattr(
        wiring, "_review_selection_agent_runs_db", lambda _screen: chat.runs
    )
    console.store.persistence = ChatPersistenceService(chat.db)
    console.session.persisted_conversation_id = chat.conversation
    console.session.workspace_id = WORKSPACE
    return notes


def _add_images(console, prompt, count):
    """Append a saved image reply, as a finished image generation does."""
    meta = GenerationVariantMeta(prompt, "", "stub", None, None, None, {})
    return console.store.append_generation_message(
        console.session.id,
        content="",
        variants=[(b"png", "image/png", meta)] * count,
        persist=True,
    )


async def test_mixed_kinds_empty_tracking_off_and_over_fifty_rows_paint(
    tmp_path, monkeypatch
):
    (tmp_path / "owners").mkdir()
    chat = Chat(tmp_path / "owners")
    try:
        async with _console(tmp_path) as console:
            notes = _wire_real_owners(console, chat, monkeypatch)
            section = await _open_section(console)
            await _landed(console, section)
            assert (section.rows, section.summary, section.notice) == ((), "0", EMPTY)

            drawn = _add_images(console, "Red dragon", 2)
            image = drawn.persisted_message_id
            live = console.store._message_or_raise(drawn.id)
            lost = replace(live.attachments[1], data=None)
            live.attachments = (live.attachments[0], lost)
            video = console.store.append_video_message(
                console.session.id,
                video_metadata=VideoGenerationMetadata("clip", "Flight", "stub"),
                persist=True,
            ).persisted_message_id
            chat.videos.save(video, "clip", b"video", extension="mp4")
            chat.add_change(chat.add_folder(), reply=image)
            chat.add_note("Checklist", image)
            await asyncio.to_thread(  # It runs its own event loop.
                chat.add_chatbook,
                "Answer",
                conversation_id=chat.conversation,
                message_id="gone",
            )
            branch = console.store.canvas_active_path_message_ids(console.session.id)
            scope, _ = chat.add_canvas("Elsewhere", ("u1", "a1"))
            chat.canvas.interactive_create_canvas(
                replace(scope, active_message_ids=branch, run_id="run-console"),
                origin_message_id=image,
                title="Planner",
                html="<p>one</p>",
                temporary=False,
            )
            await _scroll_and_click_rail_control(console.pilot, console.screen, REFRESH)
            await _until(console.pilot, lambda: section.summary == "6", "every kind")
            await _landed(console, section)

            shown = {row.primary_text: row.secondary_text for row in section.rows}
            statuses = {t: s.split(" · ")[0] for t, s in shown.items()}
            assert statuses["Image    Red dragon, 2 versions"] == (
                "1 of 2 versions missing"
            )
            assert statuses["Video    Flight"] == "temporary"
            assert statuses["Canvas   Planner, rev 1"] == "saved"
            assert statuses["Files    5 changed, project"] == "on disk"
            assert statuses["Note     Checklist"] == "saved"
            assert shown["Chatbook Answer"] == "saved · source reply unknown"
            assert section.notice == ""
            painted = [
                str(
                    row.query_one(
                        ".console-inspector-section-row-primary", Static
                    ).content
                )
                for row in section.query(".console-inspector-section-row")
            ]
            assert painted == [row.primary_text for row in section.rows]

            consent = chat.registry.read_change_review_consent(WORKSPACE)
            chat.registry.compare_and_set_change_review_consent(
                WORKSPACE, expected=consent, enabled=False
            )
            for number in range(50):
                chat.add_note(f"Note {number}", image)
            await _scroll_and_click_rail_control(console.pilot, console.screen, REFRESH)
            await _until(console.pilot, lambda: section.summary == "56", "all counted")
            await _landed(console, section)
            assert len(section.rows) == 50
            assert (
                section.notice == "6 older not shown\nFile changes aren't tracked here"
            )
            notes.close_all_user_connections()
    finally:
        chat.close()


def _painted_lines(console, widget):
    """Return the text on screen inside a widget's own content region."""
    area = widget.content_region
    strips = console.screen._compositor.render_strips()
    return [strips[y].crop(area.x, area.right).text for y in range(area.y, area.bottom)]


@pytest.mark.parametrize("size", [(80, 45), (235, 60)], ids=["narrowest", "normal"])
async def test_statuses_paint_whole_under_the_titles(tmp_path, reader, size):
    then = datetime(2025, 12, 22, 14, 2).astimezone()
    kinds = {
        "Chatbook": "saved",
        "Files": "2 of 5 undone, with sub-agent overlap",
        "Image": "1 of 3 versions missing",
    }
    reader.answers[0] = OutputsSnapshot(
        tuple(
            OutputEntry(kind, kind, "Plan", status, "", ReplyRef(True, then, 1), None)
            for kind, status in kinds.items()
        )
    )
    async with _console(tmp_path, size) as console:
        section = await _open_section(console)
        await _landed(console, section)
        body = console.screen.query_one("#console-inspector-rail-body")

        def painted(index):
            row = section.query(".console-inspector-section-row")[index]
            if row.region.area and body.region.contains_region(row.region):
                return _painted_lines(console, row)
            row.scroll_visible(animate=False, immediate=True, force=True)
            return [""]

        for index, (kind, status) in enumerate(kinds.items()):
            await _until(
                console.pilot, lambda i=index: painted(i)[0].strip(), f"{kind} painted"
            )
            title, *lines = painted(index)
            assert title.rstrip() == f"{kind:<{TITLE_COLUMN}}Plan"
            indent = " " * TITLE_COLUMN
            assert all(re.match(rf"{indent}\S", line) for line in lines), lines
            assert " ".join(line.strip() for line in lines) == (
                f"{status} · reply Dec 22, 14:02"
            )


async def test_a_video_of_an_unknown_format_is_missing_and_does_not_stop_the_read(
    tmp_path,
):
    chat = Chat(tmp_path)
    try:
        chat.add_recovered_video("a1", "kept")  # Its catalog refuses odd references.
        extension = outputs_section._video_extension("avi")
        video = MediaFact("a2", "Odd clip", 1, 1, "odd", extension)
        snapshot = chat.read(chat.request(videos=(video,)))
    finally:
        chat.close()

    assert snapshot.failed == ()
    assert [(e.title, e.status) for e in snapshot.entries] == [("Odd clip", "missing")]


async def test_switching_chats_during_a_slow_read_never_shows_the_old_chats_rows(
    tmp_path, reader
):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        assert _titles(section) == ["read 0"]

        slow = reader.hold(1)
        await _press_refresh(console)
        await _until(console.pilot, lambda: len(reader.requests) == 2, "a slow read")
        shown = []
        original = section.sync_state
        section.sync_state = lambda state: (
            shown.append([row.primary_text for row in state.rows]),
            original(state),
        )
        mine = reader.hold(2)
        other = console.store.create_session(
            title="Other", workspace_id=console.session.workspace_id
        )
        console.store.switch_session(other.id)
        await _sync(console, 1)
        await _until(console.pilot, lambda: shown, "the switch noticed")
        assert (section.rows, section.notice) == ((), READING)

        slow.set()
        await _until(console.pilot, lambda: len(reader.requests) == 3, "the new read")
        await _sync(console)
        assert section.rows == ()
        mine.set()
        await _landed(console, section)

        assert reader.requests[2].session_id == other.id
        assert shown == [[], ["Note     read 2"]]


async def test_closing_the_section_during_a_read_leaves_it_empty(tmp_path, reader):
    async with _console(tmp_path) as console:
        gate = reader.hold(0)
        section = await _open_section(console)
        await _until(console.pilot, lambda: reader.requests, "the read started")
        await _scroll_and_click_rail_control(console.pilot, console.screen, TOGGLE)
        await _until(console.pilot, lambda: not section._view_all_busy, "it dropped")

        gate.set()
        await _until(
            console.pilot,
            lambda: not _reading(console),
            "the read finished",
        )
        assert (section.rows, section.summary, section.notice) == ((), "", "")


async def test_only_the_last_of_several_overlapping_reads_is_shown(tmp_path, reader):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        gates = [reader.hold(number) for number in (1, 2, 3)]
        await _hold_two_reads(console, reader)
        # Only two may hold a thread, so these wait, and only the last one runs.
        for number in range(4, 7):
            await _ask_for_read(console, section, number)
        assert len(reader.requests) == 3 and reader.ended == [0]

        gates[0].set()
        await _until(console.pilot, lambda: len(reader.requests) == 4, "a free place")
        await _sync(console)
        assert _titles(section) == ["read 0"]
        assert section._view_all_busy
        gates[2].set()
        await _landed(console, section)
        assert _titles(section) == ["read 3"]
        # A replaced read that ends last changes nothing.
        gates[1].set()
        await _until(console.pilot, lambda: not _reading(console), "every read ended")
        assert _titles(section) == ["read 3"]
        assert len(reader.requests) == 4


async def _ask_for_read(console, section, count):
    """Press Refresh and wait until the section has asked for that many reads."""
    await _press_refresh(console)
    await _until(
        console.pilot,
        lambda: outputs_section._reads(section).count == count,
        f"request {count}",
    )
    await _sync(console)


async def _hold_two_reads(console, reader):
    """Start reads 1 and 2; the caller holds them, so both places are taken."""
    for number in (1, 2):
        await _press_refresh(console)
        await _until(
            console.pilot,
            lambda n=number: len(reader.requests) == n + 1,
            f"read {number}",
        )


async def test_a_waiting_read_whose_section_was_closed_never_starts(tmp_path, reader):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        gates = [reader.hold(number) for number in (1, 2)]
        await _hold_two_reads(console, reader)
        await _ask_for_read(console, section, 4)
        section.query_one(TOGGLE, Button).press()
        await _until(console.pilot, lambda: not section._view_all_busy, "it dropped")

        for gate in gates:
            gate.set()
        await _until(console.pilot, lambda: not _reading(console), "every read ended")
        assert len(reader.requests) == 3


@pytest.mark.parametrize("drained", [True, False])
async def test_a_waiting_read_never_starts_once_quitting_has_begun(
    tmp_path, reader, drained
):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        gates = [reader.hold(number) for number in (1, 2)]
        await _hold_two_reads(console, reader)
        await _ask_for_read(console, section, 4)
        assert section._view_all_busy

        console.screen._console_chat_tearing_down = True  # as the quit does first
        drain = asyncio.create_task(
            drain_console_view_workers(capture_console_view_workers(console.pilot.app))
            if drained
            else asyncio.sleep(0)
        )
        try:
            for number, gate in enumerate(gates, 1):
                if drained:
                    await asyncio.wait({drain}, timeout=0.2)
                    assert not drain.done(), f"quit went on during read {number}"
                gate.set()
        finally:
            for gate in gates:
                gate.set()
            await drain
        await _until(console.pilot, lambda: not _reading(console), "every read ended")
        assert len(reader.requests) == 3
        assert not section._view_all_busy


async def test_quitting_waits_for_a_read_and_a_replaced_read_to_end(tmp_path, reader):
    """Quit's own drain, so no owner is retired under a thread still reading it."""
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        gates = [reader.hold(number) for number in (1, 2)]
        await _hold_two_reads(console, reader)

        console.screen._console_chat_tearing_down = True  # as the quit does first
        drain = asyncio.create_task(
            drain_console_view_workers(capture_console_view_workers(console.pilot.app))
        )
        try:
            # Newest first: waiting only for it would let quit go on under read 1.
            for number, gate in reversed(list(enumerate(gates, 1))):
                await asyncio.wait({drain}, timeout=0.2)
                assert not drain.done(), f"quit went on during read {number}"
                gate.set()
                await _until(
                    console.pilot, lambda n=number: n in reader.ended, "the read ended"
                )
        finally:
            for gate in gates:
                gate.set()
            await drain
        assert not _reading(console)
        assert _titles(section) == ["read 0"]


async def test_no_read_starts_once_quitting_has_begun(tmp_path, reader):
    """The drain joins only the reads it found, so a later one would escape it."""
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        console.screen._console_chat_tearing_down = True  # as the quit does first

        outputs_section.request_refresh(console.screen)
        _add(console, ConsoleMessageRole.ASSISTANT, "a new branch end")
        await _sync(console)

        assert len(reader.requests) == 1
        assert not _reading(console) and not section._view_all_busy


async def test_branch_switch_finished_reply_console_save_and_refresh_each_read_once(
    tmp_path, reader
):
    async with _console(tmp_path) as console:
        app = console.screen.app_instance
        notes = NotesInteropService(tmp_path, "sec-test", global_db_to_use=console.db)
        app.notes_scope_service = NotesScopeService(notes, None)
        first = _add(console, ConsoleMessageRole.USER, "question")
        reply = _add(console, ConsoleMessageRole.ASSISTANT, "answer")
        section = await _open_section(console)
        await _reads(console, reader, section, 1)
        assert reader.requests[0].reply_ids == (reply.persisted_message_id,)

        console.store.set_active_leaf(console.session.id, first.id)
        await _sync(console, 1)
        await _reads(console, reader, section, 2)
        assert reader.requests[1].reply_ids == ()

        # A run that starts and ends between two syncs, on the same reply.
        for status in (ConsoleRunStatus.STREAMING, ConsoleRunStatus.COMPLETED):
            _run(console, status)
        await _sync(console, 1)
        await _reads(console, reader, section, 3)

        await console.screen._message._save_console_message_as_note(reply.id)
        await _reads(console, reader, section, 4)

        await _scroll_and_click_rail_control(console.pilot, console.screen, REFRESH)
        await _reads(console, reader, section, 5)
        notes.close_all_user_connections()


async def test_streaming_a_reply_triggers_no_read_until_it_finishes(
    tmp_path, reader, monkeypatch
):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _reads(console, reader, section, 1)

        _run(console, ConsoleRunStatus.STREAMING)
        _add(console, ConsoleMessageRole.USER, "question")
        await _sync(console)
        reply = console.store.append_message(
            console.session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        captures = []
        capture = outputs_section._request
        monkeypatch.setattr(
            outputs_section,
            "_request",
            lambda *args: captures.append(args) or capture(*args),
        )
        for _ in range(5):
            console.store.append_stream_chunk(reply.id, "word ")
            await _sync(console, 1)
        assert len(reader.requests) == 1

        _run(console, ConsoleRunStatus.COMPLETED)
        await _sync(console, 1)
        await _reads(console, reader, section, 2)
        assert len(captures) == 1
        assert reader.requests[1].unsaved_ids == {reply.id}


async def test_files_recorded_after_the_reply_ended_appear_by_themselves(
    tmp_path, monkeypatch
):
    """The real coordinator, tracker and run poll; nothing here asks for a sync."""
    tracker = ChangeTurnTracker()
    if not tracker.available:
        pytest.skip("git is not installed")
    (tmp_path / "owners").mkdir()
    chat = Chat(tmp_path / "owners")
    release = threading.Event()

    def publish(item):
        assert release.wait(30)
        chat.runs.record_change_snapshots_batch(
            run_id=item.run_id,
            records=[record.__dict__ for record in item.records],
            kind=item.kind,
        )

    coordinator = ChangeReviewFinalizationCoordinator(tracker=tracker, publish=publish)
    reads = []
    read = console_outputs_reader.read_outputs
    monkeypatch.setattr(
        console_outputs_reader,
        "read_outputs",
        lambda *args: reads.append(args) or read(*args),
    )
    try:
        async with _console(tmp_path) as console:
            notes = _wire_real_owners(console, chat, monkeypatch)
            console.screen._console_runtime()._change_review_coordinator = coordinator
            folder = chat.add_folder()
            section = await _open_section(console)
            await _landed(console, section)

            _run(console, ConsoleRunStatus.STREAMING)
            console.screen._start_console_transcript_sync_timer()
            reservation = coordinator.register([folder])
            await asyncio.to_thread(coordinator.await_baseline, reservation)
            (folder / "made.txt").write_text("made")
            _add(console, ConsoleMessageRole.USER, "make a file")
            reply = _add(console, ConsoleMessageRole.ASSISTANT, "made it")
            before = len(reads)
            _run(console, ConsoleRunStatus.COMPLETED)
            coordinator.finalize(
                reservation,
                run_id=chat.runs.create_run(
                    conversation_id=chat.conversation,
                    agent_kind="primary",
                    assistant_message_id=reply.persisted_message_id,
                ),
                kind="turn",
            )
            await _until(console.pilot, lambda: len(reads) > before, "the end read")
            await _landed(console, section)
            assert (section.rows, len(reads)) == ((), before + 1)

            release.set()
            await _until(console.pilot, lambda: section.rows, "the changed files")
            await _until(
                console.pilot,
                lambda: console.screen._console_transcript_sync_timer is None,
                "the run poll stopped",
            )
            await _landed(console, section)
            assert _titles(section) == ["1 changed, project"]
            assert len(reads) == before + 2
            notes.close_all_user_connections()
    finally:
        release.set()
        coordinator.shutdown()
        chat.close()


async def test_a_publication_reads_once_and_waits_for_a_reply_or_a_read(
    tmp_path, reader
):
    async with _console(tmp_path) as console:
        signal = ChangeReviewPublicationSignal()
        console.screen._console_runtime()._change_review_coordinator = SimpleNamespace(
            publication_signal=signal
        )
        section = await _open_section(console)
        await _reads(console, reader, section, 1)

        _run(console, ConsoleRunStatus.STREAMING)
        signal.window_published()
        await _sync(console)
        assert len(reader.requests) == 1
        _run(console, ConsoleRunStatus.COMPLETED)
        await _sync(console, 1)
        await _reads(console, reader, section, 2)

        gate = reader.hold(2)
        last = reader.hold(3)
        signal.window_published()
        await _sync(console, 1)
        await _until(console.pilot, lambda: len(reader.requests) == 3, "its read")
        signal.window_published()
        await _sync(console)
        assert len(reader.requests) == 3
        # The read in progress is shown, then followed with no further sync.
        gate.set()
        await _until(console.pilot, lambda: len(reader.requests) == 4, "one more")
        assert _titles(section) == ["read 2"]
        last.set()
        await _reads(console, reader, section, 4)
        assert _titles(section) == ["read 3"]


@pytest.mark.parametrize("broken", ["history", "worker"])
async def test_a_refresh_that_fails_leaves_the_save_a_success(
    tmp_path, reader, monkeypatch, broken
):
    async with _console(tmp_path) as console:
        app = console.screen.app_instance
        notes = NotesInteropService(tmp_path, "sec-test", global_db_to_use=console.db)
        app.notes_scope_service = NotesScopeService(notes, None)
        reply = _add(console, ConsoleMessageRole.ASSISTANT, "answer")
        section = await _open_section(console)
        await _reads(console, reader, section, 1)
        said = []
        monkeypatch.setattr(app, "notify", lambda text, **kwargs: said.append(text))

        real = outputs_section._read, console.screen.run_worker

        def fail(*_args):
            raise RuntimeError("/private/secret title")

        def fail_worker(work, **kwargs):
            # The Console's own timers start other workers meanwhile.
            if kwargs.get("group") != "console-outputs":
                return real[1](work, **kwargs)
            work.close()
            return fail()

        def read_with_broken_history(*args):
            with monkeypatch.context() as inner:
                inner.setattr(outputs_section, "_run_history", fail)
                real[0](*args)

        logged = []
        sink = logger.add(logged.append, level="DEBUG")
        try:
            with monkeypatch.context() as patch:
                if broken == "history":
                    patch.setattr(outputs_section, "_read", read_with_broken_history)
                else:
                    patch.setattr(console.screen, "run_worker", fail_worker)
                message = console.screen._message
                await message._save_console_message_as_note(reply.id)
                note_id = await message.save_console_selection_note("Part", "answer")
        finally:
            logger.remove(sink)

        assert said == ["Saved message as Note."]
        assert note_id and len(notes.list_notes("sec-test")) == 2
        assert not section._view_all_busy
        assert not any("secret" in line for line in logged)
        notes.close_all_user_connections()


@pytest.mark.parametrize("owned", [True, False], ids=["owned undo", "plain thread"])
async def test_an_undo_reads_again_only_if_it_changed_a_file(
    tmp_path, reader, monkeypatch, owned
):
    class Undo:
        async def apply(self, callback, *, publish, **_kwargs):
            publish(callback(), None)

    results = []
    monkeypatch.setattr(
        review_selection, "apply_console_turn_undo", lambda *_args: results[-1]
    )
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _reads(console, reader, section, 1)

        async def undo(*outcomes):
            results.append([RevertOutcome("a.txt", ok) for ok in outcomes])
            published = []
            await console.screen.run_worker(
                review_selection.run_console_turn_undo(
                    None,
                    None,
                    Undo() if owned else None,
                    marshal=None,
                    current=lambda: True,
                    publish=lambda *result: published.append(result),
                )
            ).wait()
            assert published == [(results[-1], None)]

        await undo(False)
        await _reads(console, reader, section, 1)
        await undo(True, False)
        await _reads(console, reader, section, 2)

        def fail(*_args):
            raise RuntimeError("broken")

        with monkeypatch.context() as patch:
            patch.setattr(outputs_section, "_open_section", fail)
            await undo(True)  # It publishes one success and nothing else.


@pytest.mark.parametrize("broken", ["_current", "_run_history", "_publications"])
async def test_a_sync_that_fails_is_shown_and_does_not_stop_the_console_sync(
    tmp_path, reader, monkeypatch, broken
):
    async with _console(tmp_path) as console:
        _add(console, ConsoleMessageRole.USER, "question")
        section = await _open_section(console)
        await _reads(console, reader, section, 1)
        logged = []
        sink = logger.add(logged.append, level="WARNING")

        def fail(*_args):
            raise RuntimeError("/private/secret title")

        try:
            with monkeypatch.context() as patch:
                patch.setattr(outputs_section, broken, fail)
                _add(console, ConsoleMessageRole.ASSISTANT, "answer")
                await _sync(console, 5)
                assert section.notice == "Outputs couldn't be read"
                assert section.rows == () and not section._view_all_busy
        finally:
            logger.remove(sink)
        mine = [line for line in logged if "Console outputs could not" in line]
        assert len(mine) == 1 and "RuntimeError" in mine[0]
        assert not any("secret" in line for line in logged)

        # It recovers by itself.
        await _sync(console, 1)
        await _reads(console, reader, section, 2)
        assert _titles(section) == ["read 1"]


@pytest.mark.parametrize("temporary", [False, True])
async def test_only_a_temporary_chat_walks_its_other_branches(temporary):
    store = ConsoleChatStore()
    session = store.create_session(title="Chat", ephemeral=temporary)
    first = store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    other = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="other branch"
    )
    store.set_active_leaf(session.id, first.id)
    reply = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="this branch"
    )
    if not temporary:
        store.all_messages_for_session = None

    request = outputs_section._request(store, session)
    assert request.branch_ids == (first.id, reply.id)
    assert request.reply_ids == (reply.id,)
    assert request.known_ids == ({first.id, other.id, reply.id} if temporary else set())


async def test_opening_or_switching_during_a_reply_reads_at_once_and_at_the_end(
    tmp_path, reader
):
    async with _console(tmp_path) as console:
        _run(console, ConsoleRunStatus.STREAMING)
        gate = reader.hold(0)
        section = await _open_section(console)
        await _until(console.pilot, lambda: reader.requests, "the first read")
        # The reply row arrives during that read, which can no longer be shown.
        _add(console, ConsoleMessageRole.ASSISTANT, "answer")
        gate.set()
        await _until(console.pilot, lambda: not section._view_all_busy, "it dropped")
        assert section.rows == ()
        await _sync(console, 1)
        await _reads(console, reader, section, 2)

        _run(console, ConsoleRunStatus.COMPLETED)
        await _sync(console, 1)
        await _reads(console, reader, section, 3)


async def test_a_read_that_cannot_be_set_up_says_so(tmp_path, reader, monkeypatch):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _reads(console, reader, section, 1)
        with monkeypatch.context() as patch:
            patch.delattr(console_outputs_reader, "read_outputs")
            await _press_refresh(console)
            await _until(
                console.pilot,
                lambda: section.notice == "Outputs couldn't be read",
                "the failed set-up to show",
            )
        assert not section._view_all_busy


async def test_an_undo_outside_a_worker_still_reports_its_result(monkeypatch):
    done = [RevertOutcome("a.txt", True)]
    monkeypatch.setattr(review_selection, "apply_console_turn_undo", lambda *_: done)
    published = []
    await review_selection.run_console_turn_undo(
        None,
        None,
        None,
        marshal=None,
        current=lambda: True,
        publish=lambda *result: published.append(result),
    )
    assert published == [(done, None)]


async def test_a_read_that_cannot_run_says_so(tmp_path, reader, monkeypatch):
    async with _console(tmp_path) as console:

        def broken(_request, _sources):
            raise RuntimeError("/private/secret title")

        monkeypatch.setattr(console_outputs_reader, "read_outputs", broken)
        section = await _open_section(console)
        await _until(
            console.pilot,
            lambda: section.notice == "Outputs couldn't be read",
            "the failure",
        )
        assert section.summary == "" and not section._view_all_busy


async def test_refresh_is_keyboard_reachable_and_rows_ignore_enter(tmp_path, reader):
    async with _console(tmp_path) as console:
        section = await _open_section(console)
        await _landed(console, section)
        assert not any(
            row.can_focus for row in section.query(".console-inspector-section-row")
        )

        section.query_one(TOGGLE, Button).focus()
        await _until(
            console.pilot,
            lambda: getattr(console.screen.focused, "id", None) == TOGGLE[1:],
            "the toggle focused",
        )
        await console.pilot.press("tab")
        assert console.screen.focused is section.query_one(REFRESH, Button)
        await console.pilot.press("enter")
        await _reads(console, reader, section, 2)
        assert section.open


async def test_refresh_on_the_closed_section_opens_it(tmp_path, reader):
    async with _console(tmp_path) as console:
        section = await _open_panel(console)
        await _scroll_and_click_rail_control(console.pilot, console.screen, REFRESH)
        await _reads(console, reader, section, 1)
        assert section.open


async def test_markup_in_a_title_paints_literally(tmp_path, reader):
    async with _console(tmp_path) as console:
        title = "[/] [b]bold[/b] [@click=app.quit]x"
        reader.answers[0] = OutputsSnapshot((_entry(title),))
        section = await _open_section(console)
        await _landed(console, section)

        primary = section.query_one(".console-inspector-section-row-primary", Static)
        assert primary.render().plain == f"Note     {title}"


async def test_outputs_section_skips_mount_show_and_refresh_during_teardown(
    tmp_path, reader, monkeypatch
):
    from tldw_chatbook.UI.Console_Modules.right_rail import (
        CONSOLE_OUTPUTS_DISCLOSURE_ID,
        ConsoleInspectorRail,
        ConsoleInspectorSection,
    )

    async with _console(tmp_path) as console:
        rail = console.screen.query_one("#console-right-rail", ConsoleInspectorRail)
        assert rail.ensure_tools_section() is not None
        assert not rail.query("#console-outputs-section")

        # Pruning rail must not mount Outputs or raise MountError.
        with monkeypatch.context() as mp:
            mp.setattr(rail, "_pruning", True)
            assert rail.ensure_outputs_section(outputs_open=True) is None
            assert not rail.query("#console-outputs-section")

        # Detached rail must not mount Outputs either (TASK-49230 parity).
        with monkeypatch.context() as mp:
            mp.setattr(
                ConsoleInspectorRail, "is_attached", property(lambda _self: False)
            )
            assert rail.ensure_outputs_section(outputs_open=True) is None
            assert not rail.query("#console-outputs-section")

        # Refresh message arriving after section removal is ignored cleanly.
        event = ConsoleInspectorSection.ViewAllRequested(CONSOLE_OUTPUTS_DISCLOSURE_ID)
        rail._outputs_refresh_requested(event)

        # Late _show call while section is pruning must not mutate state.
        section = await _open_section(console)
        await _landed(console, section)
        reads = outputs_section._reads(section)
        reads.running = True
        with monkeypatch.context() as mp:
            mp.setattr(section, "_pruning", True)
            outputs_section._show(
                console.screen,
                section,
                reads.count,
                ("stale",),
                OutputsSnapshot((_entry("Late"),)),
            )
            assert reads.running is True
