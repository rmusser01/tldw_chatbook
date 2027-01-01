"""Pure tests for the Console Outputs section's entries and row wording."""

import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from tldw_chatbook.Canvas.models import CanvasListItem, CanvasOrigin
from tldw_chatbook.Chat.console_outputs import (
    MAX_OUTPUT_ROWS,
    TITLE_COLUMN,
    MediaFact,
    OutputEntry,
    OutputsSnapshot,
    ReplyRef,
    canvas_entries,
    chatbook_entries,
    file_entries,
    image_entries,
    note_entries,
    outputs_section_state,
    video_entries,
)

NOW = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)
HERE = ReplyRef(on_branch=True, created_at=NOW, ordinal=1)
REPLIES = {"here": HERE, "elsewhere": ReplyRef(False, NOW, None)}
EMPTY = "No outputs in this conversation yet."


def test_window_kinds_match_the_agent_bridge():
    from tldw_chatbook.Chat import console_agent_bridge, console_outputs

    assert (
        console_outputs._SUBAGENT_POST_TURN,
        console_outputs._CONCURRENT_SUBAGENT,
    ) == (
        console_agent_bridge.CHANGE_KIND_SUBAGENT_POST_TURN,
        console_agent_bridge.CHANGE_KIND_TURN_CONCURRENT_SUBAGENT,
    )


@pytest.fixture
def utc_local(monkeypatch):
    """Make local time UTC-5 so a label that forgets to convert is caught."""
    monkeypatch.setenv("TZ", "EST5")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def canvas(canvas_id="c1", title="Budget planner", message_id="here", sequence=3):
    return CanvasListItem(
        canvas_id=canvas_id,
        revision_id=f"{canvas_id}-r{sequence}",
        parent_revision_id=None,
        title=title,
        runtime_profile="v1",
        content_sha256="0" * 64,
        source_bytes=1,
        sequence=sequence,
        origin=CanvasOrigin(message_id=message_id, run_id="run"),
        is_selected=False,
        is_historical_selection=False,
    )


def change(**overrides):
    return {
        "run_id": "run",
        "root": "/work/tldw_chatbook",
        "files_changed": 0,
        "reverted": "",
        "tracking_error": "",
        "kind": "turn",
        "created_at": "2026-12-25T17:00:00.000Z",
        "run_status": "done",
        "run_created_at": "2026-12-25T16:59:00.000Z",
        "assistant_message_id": "here",
        **overrides,
    }


def files(*rows, folder="linked"):
    return file_entries(rows, REPLIES, lambda root: folder)


def note(**overrides):
    return {
        "id": "n1",
        "title": "Tax checklist",
        "created_at": "2026-12-25 17:00:00",
        "message_id": "here",
        **overrides,
    }


def chatbook(**overrides):
    return {
        "chatbook_id": 7,
        "name": "Release answer",
        "created_at": "2026-12-25T17:00:00+00:00",
        "metadata": {"conversation_id": "chat", "message_id": "here"},
        **overrides,
    }


def entry(key="note:1", title="Title", reply=HERE, created_at=None):
    return OutputEntry(key, "Note", title, "saved", "", reply, created_at)


def section(*entries, now=NOW, **kwargs):
    return outputs_section_state(OutputsSnapshot(tuple(entries), **kwargs), now=now)


MAKERS = {
    "Image": lambda mid: image_entries([MediaFact(mid, "p")], REPLIES, temporary=False),
    "Video": lambda mid: video_entries([MediaFact(mid, "p")], REPLIES, {mid: "saved"}),
    "Canvas": lambda mid: canvas_entries(
        [canvas(message_id=mid)], REPLIES, temporary=False
    ),
    "Files": lambda mid: files(change(files_changed=1, assistant_message_id=mid)),
    "Note": lambda mid: note_entries([note(message_id=mid)], REPLIES),
    "Chatbook": lambda mid: chatbook_entries(
        [chatbook(metadata={"message_id": mid})], REPLIES
    ),
}


@pytest.mark.parametrize("kind", MAKERS)
def test_reply_on_another_branch_is_dropped_and_unknown_reply_is_kept(kind):
    make = MAKERS[kind]
    assert make("elsewhere") == []
    [known] = make("here")
    assert (known.kind, known.reply) == (kind, HERE)
    [unknown] = make("gone")
    assert unknown.reply is None


@pytest.mark.parametrize(
    "overrides", [{"assistant_message_id": None}, {"assistant_message_id": ""}]
)
def test_a_record_with_no_reply_id_is_kept_as_unknown(overrides):
    [found] = files(change(files_changed=1, **overrides))
    assert found.reply is None


def test_a_queued_agents_files_belong_to_the_message_that_asked_for_them():
    def queued(message_id):
        return files(
            change(
                files_changed=1,
                assistant_message_id=None,
                queued_owner_message_id=message_id,
            )
        )

    assert queued("elsewhere") == []
    [found] = queued("here")
    assert found.reply == HERE


@pytest.mark.parametrize(
    ("fact", "temporary", "title", "status", "tone"),
    [
        (MediaFact("here", "Red dragon"), False, "Red dragon", "saved", ""),
        (MediaFact("here", "Red dragon"), True, "Red dragon", "temporary", ""),
        (
            MediaFact("here", "Red dragon", versions=3, versions_with_data=3),
            False,
            "Red dragon, 3 versions",
            "saved",
            "",
        ),
        (
            MediaFact("here", "Red dragon", versions_with_data=0),
            True,
            "Red dragon",
            "missing",
            "blocked",
        ),
        (
            MediaFact("here", "Red dragon", versions=3, versions_with_data=2),
            False,
            "Red dragon, 3 versions",
            "1 of 3 versions missing",
            "blocked",
        ),
        (MediaFact("here", "  "), False, "Untitled", "saved", ""),
    ],
)
def test_image_wording(fact, temporary, title, status, tone):
    [found] = image_entries([fact], REPLIES, temporary=temporary)
    assert (found.title, found.status, found.tone) == (title, status, tone)


@pytest.mark.parametrize(
    ("statuses", "status", "tone"),
    [
        ({"here": "temporary"}, "temporary", ""),
        ({"here": "saved"}, "saved", ""),
        ({"here": "missing"}, "missing", "blocked"),
        ({}, "missing", "blocked"),
    ],
)
def test_video_wording(statuses, status, tone):
    fact = MediaFact("here", "Dragon in flight", video_name="v1")
    [found] = video_entries([fact], REPLIES, statuses)
    assert (found.title, found.status, found.tone) == ("Dragon in flight", status, tone)


@pytest.mark.parametrize(
    ("temporary", "status"), [(False, "saved"), (True, "temporary")]
)
def test_canvas_wording(temporary, status):
    [found] = canvas_entries([canvas()], REPLIES, temporary=temporary)
    assert (found.key, found.title, found.status) == (
        "canvas:c1",
        "Budget planner, rev 3",
        status,
    )


@pytest.mark.parametrize(
    ("row", "folder", "status", "tone"),
    [
        ({"tracking_error": "x"}, "linked", "tracking failed", "error"),
        ({"tracking_error": "x"}, "missing", "tracking failed", "error"),
        ({"files_changed": 5}, "unlinked", "folder no longer linked", "blocked"),
        ({"files_changed": 5}, "held", "folder held for review", "blocked"),
        ({"files_changed": 5}, "missing", "folder missing", "blocked"),
        (
            {"files_changed": 2, "reverted": '["a","b"]'},
            "missing",
            "folder missing",
            "blocked",
        ),
        ({"files_changed": 2, "reverted": '["a","b"]'}, "linked", "undone", ""),
        ({"files_changed": 5, "reverted": '["a","b"]'}, "linked", "2 of 5 undone", ""),
        ({"files_changed": 5}, "linked", "on disk", ""),
        ({"files_changed": 5, "reverted": "{not json"}, "linked", "on disk", ""),
        ({"files_changed": 5, "reverted": '{"a": 1}'}, "linked", "on disk", ""),
        ({"files_changed": 5, "reverted": "7"}, "linked", "on disk", ""),
        ({"files_changed": 5, "reverted": None}, "linked", "on disk", ""),
    ],
)
def test_file_status_first_match_wins(row, folder, status, tone):
    [found] = files(change(**row), folder=folder)
    assert (found.status, found.tone) == (status, tone)


def test_turn_and_later_subagent_window_share_one_row():
    turn = change(files_changed=5, reverted='["a","b"]')
    later = change(
        files_changed=2, reverted='["a"]', kind="subagent_post_turn", created_at="bad"
    )
    [found] = files(turn, later)
    assert found.key == "files:run:/work/tldw_chatbook"
    assert found.title == "5 changed, then 2 by sub-agents, tldw_chatbook"
    assert found.status == "2 of 5, then 1 of 2 undone"

    [failed] = files(turn, change(kind="subagent_post_turn", tracking_error="x"))
    assert (failed.title, failed.status) == (
        "5 changed, tldw_chatbook",
        "tracking failed",
    )


@pytest.mark.parametrize(
    ("overrides", "folder", "status"),
    [
        ({}, "linked", "on disk, with sub-agent overlap"),
        ({"reverted": '["a","b"]'}, "linked", "2 of 5 undone, with sub-agent overlap"),
        ({}, "missing", "folder missing, with sub-agent overlap"),
        # No changes are listed, so there is nothing to disclose.
        ({"files_changed": 0, "tracking_error": "x"}, "linked", "tracking failed"),
    ],
)
def test_an_overlap_is_said_in_the_status_which_is_never_cut(overrides, folder, status):
    """A title is cut to one line, which hid it even in the normal panel."""
    turn = {"files_changed": 5, "kind": "turn_concurrent_subagent", **overrides}
    [found] = files(change(**turn), folder=folder)
    assert found.status == status and "overlap" not in found.title


def test_an_overlap_is_said_beside_later_work():
    turn = change(files_changed=5, kind="turn_concurrent_subagent")
    later = change(files_changed=2, reverted='["a"]', kind="subagent_post_turn")
    for order in ((turn, later), (later, turn)):
        [found] = files(*order)
        assert found.title == "5 changed, then 2 by sub-agents, tldw_chatbook"
        assert found.status == "0 of 5, then 1 of 2 undone, with sub-agent overlap"


@pytest.mark.parametrize(
    ("turn", "later", "status"),
    [
        ('["a","b"]', '["a"]', "undone"),
        ('["a","b"]', "", "2 of 2, then 0 of 1 undone"),
        ("", '["a"]', "0 of 2, then 1 of 1 undone"),
        ("", "", "on disk"),
    ],
)
def test_each_window_is_undone_on_its_own(turn, later, status):
    """The same file may be in both windows, so their counts never add up."""
    rows = [
        change(files_changed=2, reverted=turn),
        change(files_changed=1, reverted=later, kind="subagent_post_turn"),
    ]
    for order in (rows, rows[::-1]):
        [found] = files(*order)
        assert (found.status, found.tone) == (status, "")


@pytest.mark.parametrize(
    ("row", "title"),
    [
        ({"files_changed": 5}, "5 changed, tldw_chatbook"),
        (
            {"files_changed": 5, "kind": "turn_concurrent_subagent"},
            "5 changed, tldw_chatbook",
        ),
        (
            {"files_changed": 2, "kind": "subagent_post_turn"},
            "2 changed by sub-agents, tldw_chatbook",
        ),
        ({"tracking_error": "x"}, "tldw_chatbook"),
        ({"files_changed": 1, "root": "/"}, "1 changed, /"),
    ],
)
def test_file_titles(row, title):
    [found] = files(change(**row))
    assert found.title == title


def test_files_skip_superseded_runs_and_rows_with_no_change_and_no_error():
    assert files(change(files_changed=5, run_status="superseded"), change()) == []


def test_each_run_and_folder_has_its_own_row():
    rows = [
        change(files_changed=1),
        change(files_changed=1, root="/work/other"),
        change(files_changed=1, run_id="run2"),
    ]
    assert len({found.key for found in files(*rows)}) == 3


def test_note_and_chatbook_records():
    [found] = note_entries([note()], REPLIES)
    assert (found.key, found.title, found.status) == (
        "note:n1",
        "Tax checklist",
        "saved",
    )
    assert found.created_at == datetime(2026, 12, 25, 17, tzinfo=timezone.utc)
    [found] = chatbook_entries([chatbook()], REPLIES)
    assert (found.key, found.title, found.status) == (
        "chatbook:7",
        "Release answer",
        "saved",
    )
    record = chatbook(metadata=None)
    record["id"] = record.pop("chatbook_id")
    [found] = chatbook_entries([record], REPLIES)
    assert (found.key, found.reply) == ("chatbook:7", None)


@pytest.mark.parametrize(
    "stamp", [None, "", "yesterday", 5, "0001-01-01T00:00:00+14:00"]
)
def test_unreadable_times_do_not_crash(stamp):
    entries = [
        *note_entries([note(created_at=stamp, message_id="gone")], REPLIES),
        *chatbook_entries([chatbook(created_at=stamp)], REPLIES),
        *files(change(files_changed=1, created_at=stamp)),
    ]
    assert entries[0].created_at is None
    assert len(section(*entries).rows) == 3


def test_newest_first_by_reply_then_own_time_then_reply_number():
    def at(minutes):
        return NOW - timedelta(minutes=minutes)

    entries = [
        entry("unknown", reply=None),
        entry("not saved yet", reply=ReplyRef(True, None, 4)),
        entry("not saved yet, later reply", reply=ReplyRef(True, None, 5)),
        entry("old reply, new item", reply=ReplyRef(True, at(30), 1), created_at=NOW),
        entry("own time", reply=None, created_at=at(20)),
        entry("new reply", reply=ReplyRef(True, at(10), 2)),
        entry("same time, later reply", reply=ReplyRef(True, at(10), 3)),
    ]
    assert [row.row_id for row in section(*entries).rows] == [
        "not saved yet, later reply",
        "not saved yet",
        "same time, later reply",
        "new reply",
        "own time",
        "old reply, new item",
        "unknown",
    ]


def test_temporary_chat_sorts_by_reply_number():
    replies = [ReplyRef(True, None, 1), None, ReplyRef(True, None, 3)]
    rows = section(*(entry(str(r and r.ordinal), reply=r) for r in replies)).rows
    assert [row.row_id for row in rows] == ["3", "1", "None"]


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        (
            ReplyRef(True, datetime(2026, 12, 25, 19, 2, tzinfo=timezone.utc), 4),
            "reply at 14:02",
        ),
        (
            ReplyRef(True, datetime(2026, 12, 22, 19, 2, tzinfo=timezone.utc), 4),
            "reply Dec 22, 14:02",
        ),
        # 01:30 UTC on the 25th is still the 24th here.
        (
            ReplyRef(True, datetime(2026, 12, 25, 1, 30, tzinfo=timezone.utc), 4),
            "reply Dec 24, 20:30",
        ),
        (
            ReplyRef(
                True, datetime(2026, 12, 25, 19, 2, tzinfo=timezone.utc), 4, False
            ),
            "message at 14:02",
        ),
        (
            ReplyRef(
                True, datetime(2026, 12, 22, 19, 2, tzinfo=timezone.utc), 4, False
            ),
            "message Dec 22, 14:02",
        ),
        (ReplyRef(True, None, 3, False), "message 3"),
        (ReplyRef(True, None, None, False), "source reply unknown"),
        (ReplyRef(True, None, 3), "reply 3"),
        (ReplyRef(True, datetime.min.replace(tzinfo=timezone.utc), 3), "reply 3"),
        (ReplyRef(True, None, None), "source reply unknown"),
        (None, "source reply unknown"),
    ],
)
def test_reply_label(utc_local, reply, label):
    now = datetime(2026, 12, 25, 20, 0, tzinfo=timezone.utc)
    [row] = section(entry(reply=reply, created_at=NOW), now=now).rows
    assert row.secondary_text == f"saved · {label}"


def test_more_than_fifty_rows():
    entries = [
        entry(f"note:{i}", reply=ReplyRef(True, NOW - timedelta(minutes=i), None))
        for i in range(63)
    ]
    state = section(*reversed(entries))
    assert len(state.rows) == MAX_OUTPUT_ROWS == 50 and state.summary == "63"
    assert state.rows[0].row_id == "note:0" and state.rows[-1].row_id == "note:49"
    assert "13 older not shown" in state.notice
    assert section(*entries[:50]).notice == ""


def test_more_than_fifty_rows_of_one_reply_drop_the_oldest():
    entries = [
        entry(f"note:{i}", created_at=NOW + timedelta(minutes=i)) for i in range(53)
    ]
    untimed = [entry("canvas:1"), entry("canvas:2")]  # Made with the reply itself.
    for given in (entries, entries[::-1]):
        shown = [row.row_id for row in section(*untimed, *given).rows]
        assert shown == [f"note:{i}" for i in range(52, 2, -1)]
    few = [row.row_id for row in section(*untimed, entries[0], entries[1]).rows]
    assert few == ["note:1", "note:0", "canvas:1", "canvas:2"]


@pytest.mark.parametrize(
    "kind", ["Image", "Video", "Canvas", "Files", "Note", "Chatbook"]
)
def test_every_title_starts_in_the_same_column(kind):
    [row] = section(OutputEntry(kind, kind, "Title", "saved", "", HERE, NOW)).rows
    assert row.primary_text == f"{kind:<{TITLE_COLUMN}}Title"
    assert row.primary_text[TITLE_COLUMN - 1] == " "


def test_empty_failed_and_tracking_off_notices_are_separate_lines():
    assert section().notice == EMPTY
    assert section(tracking_off=True).notice.splitlines() == [
        EMPTY,
        "File changes aren't tracked here",
    ]
    failed = section(failed=("Notes", "Images"), tracking_off=True)
    assert failed.notice.splitlines() == [
        "Notes couldn't be read",
        "Images couldn't be read",
        "File changes aren't tracked here",
    ]
    assert failed.summary == ""  # "0" would claim there is nothing.
    assert section().summary == "0"
    partial = section(entry(), failed=("Notes",))
    assert (partial.notice, partial.summary) == ("Notes couldn't be read", "1")


def test_reading_state_has_no_rows_and_no_count():
    state = outputs_section_state(None, now=NOW)
    assert (state.rows, state.summary, state.notice) == ((), "", "Reading outputs…")


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("[/] [b]x", "[/] [b]x"),
        ("a\nb\t c\u2028d", "a b c d"),
        ("a\x1b[31mb\x9bc\x00", "a [31mb c"),
        ("a\ud800b", "a b"),
        ("a\u202eb\u202c \u2066c\u2069", "a b c"),
        ("x" * 500, "x" * 79 + "…"),
        ("👩\u200d💻 日本", "👩\u200d💻 日本"),
        (None, "Untitled"),
    ],
)
def test_hostile_titles_are_one_plain_line(raw, shown):
    entries = [
        *note_entries([note(title=raw)], REPLIES),
        *chatbook_entries([chatbook(name=raw)], REPLIES),
        *image_entries([MediaFact("here", raw)], REPLIES, temporary=False),
        *video_entries([MediaFact("here", raw)], REPLIES, {}),
    ]
    assert {found.title for found in entries} == {shown}
    [found] = canvas_entries([canvas(title=raw)], REPLIES, temporary=False)
    assert found.title == f"{shown}, rev 3"
    if raw:
        [found] = files(change(files_changed=1, root=f"/work/{raw.replace('/', '')}"))
        assert found.title == f"1 changed, {shown.replace('/', '')}"
    for row in section(*entries).rows:
        assert row.primary_text.endswith(shown)


def test_rows_are_never_clickable_or_cancellable():
    entries = {e.key: e for make in MAKERS.values() for e in make("here")}
    rows = section(*entries.values()).rows
    assert {row.row_id for row in rows} == set(entries) and len(rows) == len(MAKERS)
    for row in rows:
        found = entries[row.row_id]
        assert not row.clickable and not row.cancellable
        assert row.wrap_secondary  # The reply label is cut off otherwise.
        assert row.status == found.tone
        assert row.primary_text.split(maxsplit=1) == [found.kind, found.title]


def test_module_does_not_import_textual():
    code = (
        "import sys, tldw_chatbook.Chat.console_outputs; "
        "assert 'textual' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
