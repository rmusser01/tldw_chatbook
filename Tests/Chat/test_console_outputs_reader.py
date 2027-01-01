"""One Console Outputs read over the real owners (TASK-38935).

Every owner is real: ChaChaNotes, Agent runs and Workspace databases, the Canvas
controller and service, the video store and the Chatbook registry. A stand-in is
used only where a test breaks a source on purpose.
"""

import asyncio
import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from loguru import logger

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.UI.test_console_output_links import (
    _save_note,
    _saved_chat,
    console,  # noqa: F401 -- fixture
)
from tldw_chatbook.Backup_Recovery.recovered_media import RecoveredMedia
from tldw_chatbook.Canvas.models import CanvasScope
from tldw_chatbook.Canvas.service import CanvasService
from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController
from tldw_chatbook.Chat.console_outputs import MediaFact, ReplyRef
from tldw_chatbook.Chat.console_outputs_reader import (
    OutputsRequest,
    OutputsSources,
    read_outputs,
)
from tldw_chatbook.Chatbooks.local_chatbook_service import LocalChatbookService
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Video_Generation.video_store import VideoStore
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService

pytestmark = pytest.mark.bootstrap_profile

WORKSPACE = "ws"
SESSION = "session-1"
ALL_SOURCES = (
    "Images",
    "Videos",
    "Canvases",
    "File changes",
    "Notes",
    "Chatbook artifacts",
)
AT = {
    "a1": datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc),
    "a2": datetime(2026, 12, 25, 11, 0, tzinfo=timezone.utc),
}


class Broken:
    """An owner whose every use fails with a message that must not be logged."""

    def __getattr__(self, name):
        raise OSError("/private/secret title")


class Chat:
    """A saved chat, ``u1 a1 u2 a2`` with ``u2b a2b`` on another branch."""

    def __init__(self, tmp_path):
        self.path = tmp_path
        self.db = CharactersRAGDB(tmp_path / "chacha.db", "outputs-test")
        self.conversation = self.db.add_conversation({"title": "Outputs"})
        for message_id, parent, at in (
            ("u1", None, "2026-12-25T09:59:00.000Z"),
            ("a1", "u1", "2026-12-25T10:00:00.000Z"),
            ("u2", "a1", "2026-12-25T10:59:00.000Z"),
            ("a2", "u2", "2026-12-25T11:00:00.000Z"),
            ("u2b", "a1", "2026-12-25T11:59:00.000Z"),
            ("a2b", "u2b", "2026-12-25T12:00:00.000Z"),
        ):
            self.db.add_message(
                {
                    "id": message_id,
                    "conversation_id": self.conversation,
                    "parent_message_id": parent,
                    "sender": "assistant" if message_id[0] == "a" else "user",
                    "content": message_id,
                    "timestamp": at,
                }
            )
        self.runs = owned_agent_runs_db(tmp_path / "agent_runs.db")
        self.registry = LocalWorkspaceRegistryService(
            WorkspaceDB(tmp_path / "workspaces.db", client_id="outputs-test")
        )
        self.registry.create_workspace(workspace_id=WORKSPACE, name="Work")
        self.registry.compare_and_set_change_review_consent(
            WORKSPACE,
            expected=self.registry.read_change_review_consent(WORKSPACE),
            enabled=True,
        )
        self.canvas = ConsoleCanvasController(durable_service=CanvasService(self.db))
        self.videos = VideoStore(
            tmp_path / "generated_videos",
            config=SimpleNamespace(
                retention="session", retention_ttl_hours=1, max_store_mb=64
            ),
            recovered_profile="profile",
        )
        self.chatbooks = LocalChatbookService(registry_path=tmp_path / "chatbooks.json")

    def close(self):
        self.runs.close()
        self.registry.db.close()
        self.db.close_connection()

    def sources(self, **changes):
        sources = OutputsSources(
            chat_db=self.db,
            notes_db=self.db,
            runs_db=self.runs,
            canvas=self.canvas,
            video_store=self.videos,
            chatbooks=self.chatbooks,
            registry=self.registry,
        )
        return replace(sources, **changes)

    def request(self, **changes):
        request = OutputsRequest(
            session_id=SESSION,
            conversation_id=self.conversation,
            run_conversation_id=self.conversation,
            workspace_id=WORKSPACE,
            temporary=False,
            branch_ids=("u1", "a1", "u2", "a2"),
            reply_ids=("a1", "a2"),
            known_ids=frozenset(),
            unsaved_ids=frozenset(),
            images=(),
            videos=(),
        )
        return replace(request, **changes)

    def temporary_request(self, **changes):
        return self.request(
            conversation_id=None,
            run_conversation_id=SESSION,
            temporary=True,
            known_ids=frozenset({"u1", "a1", "u2", "a2", "u2b", "a2b"}),
            **changes,
        )

    def read(self, request=None, **sources):
        return read_outputs(request or self.request(), self.sources(**sources))

    def add_canvas(self, title, branch, *, temporary=False):
        scope = CanvasScope(
            SESSION,
            SESSION if temporary else self.conversation,
            branch,
            None,
            None,
            f"run-{title}",
            ephemeral=temporary,
        )
        created = self.canvas.interactive_create_canvas(
            scope,
            origin_message_id=branch[-1],
            title=title,
            html="<p>one</p>",
            temporary=temporary,
        )
        return scope, created.revision

    def add_folder(self, name="project"):
        folder = self.path / name
        folder.mkdir()
        self.registry.add_folder_binding(WORKSPACE, folder)
        return folder.resolve()

    def add_change(self, root, *, reply="a2", conversation=None, files=5):
        run_id = self.runs.create_run(
            conversation_id=conversation or self.conversation,
            agent_kind="primary",
            assistant_message_id=reply,
        )
        self.runs.record_change_snapshot(
            run_id=run_id,
            root=str(root),
            baseline_sha="b",
            end_sha="e",
            files_changed=files,
        )

    def add_note(self, title, message_id):
        note_id = self.db.add_note(title=title, content="body")
        for keyword in (f"conversation:{self.conversation}", f"message:{message_id}"):
            row = self.db.get_keyword_by_text(keyword)
            keyword_id = row["id"] if row else self.db.add_keyword(keyword)
            self.db.link_note_to_keyword(note_id, keyword_id)
        return note_id

    def add_chatbook(self, name, **metadata):
        asyncio.run(self.chatbooks.create_chatbook(name=name, metadata=metadata))

    def add_recovered_video(self, reply_id, name):
        source = self.path / "recovered-source"
        source.write_bytes(b"recovered video")
        RecoveredMedia(self.path / "recovered_media").retain(
            source,
            profile="profile",
            message=reply_id,
            slug=name,
            media_type="video/mp4",
        )

    def add_one_of_each(self):
        """Give reply a2 one output of every kind; return the matching request."""
        self.add_canvas("Planner", ("u1", "a1", "u2", "a2"))
        self.add_change(self.add_folder())
        self.add_note("Checklist", "a2")
        self.add_chatbook("Answer", conversation_id=self.conversation, message_id="a2")
        self.videos.save("a2", "clip", b"video", extension="mp4")
        return self.request(
            images=(MediaFact("a2", "Red dragon"),),
            videos=(MediaFact("a2", "Flight", 1, 1, "clip", "mp4"),),
        )


@pytest.fixture
def chat(tmp_path):
    chat = Chat(tmp_path)
    yield chat
    chat.close()


def listed(snapshot):
    assert snapshot.failed == ()
    return {entry.title: entry.status for entry in snapshot.entries}


# -- images and videos ---------------------------------------------------------


def test_images_are_saved_unless_their_data_is_gone(chat):
    version = chat.db.get_message_by_id("u2")["version"]
    chat.db.update_message(
        "u2",
        {"image_data": b"attached", "image_mime_type": "image/png"},
        version,
        preserve_descendants=True,
    )
    snapshot = chat.read(
        chat.request(
            images=(MediaFact("a1", "Kept"), MediaFact("a2", "Lost", 1, 0)),
        )
    )

    # The user's attachment on u2 is not an output.
    assert listed(snapshot) == {"Kept": "saved", "Lost": "missing"}


def test_a_temporary_chat_lists_its_branch_by_reply_number(chat):
    snapshot = chat.read(
        chat.temporary_request(
            images=(MediaFact("a2", "Here"), MediaFact("a2b", "Elsewhere"))
        )
    )

    assert listed(snapshot) == {"Here": "temporary"}
    assert snapshot.entries[0].reply == ReplyRef(True, None, 2)


def test_videos_say_whether_the_file_is_temporary_recovered_or_gone(chat):
    chat.videos.save("a1", "clip", b"video", extension="mp4")
    chat.videos.save("a2", "gone", b"video", extension="mp4").unlink()
    chat.add_recovered_video("a2", "kept")

    def read(reply_id, name):
        fact = MediaFact(reply_id, name, 1, 1, name, "mp4")
        return listed(chat.read(chat.request(videos=(fact,))))

    assert read("a1", "clip") == {"clip": "temporary"}
    assert read("a2", "gone") == {"gone": "missing"}
    assert read("a2", "kept") == {"kept": "saved"}


# -- canvases ------------------------------------------------------------------


@pytest.mark.parametrize("temporary", [False, True])
def test_a_canvas_is_one_row_at_this_branchs_revision(chat, temporary):
    if temporary:
        chat.canvas.activate_session(SESSION)
    scope, first = chat.add_canvas("Planner", ("u1", "a1"), temporary=temporary)
    chat.canvas.interactive_update_canvas(
        replace(scope, active_message_ids=("u1", "a1", "u2", "a2"), run_id="run-2"),
        origin_message_id="a2",
        canvas_id=first.canvas_id,
        expected_parent_revision_id=first.revision_id,
        html="<p>two</p>",
        temporary=temporary,
    )
    chat.add_canvas("Other branch", ("u1", "a1", "u2b", "a2b"), temporary=temporary)

    snapshot = chat.read(chat.temporary_request() if temporary else None)

    status = "temporary" if temporary else "saved"
    assert listed(snapshot) == {"Planner, rev 2": status}
    assert snapshot.entries[0].reply.ordinal == 2


def test_canvas_is_read_while_a_reply_is_streaming(chat):
    chat.add_canvas("Planner", ("u1", "a1", "u2", "a2"))

    snapshot = chat.read(
        chat.request(
            branch_ids=("u1", "a1", "u2", "a2", "u3", "live"),
            reply_ids=("a1", "a2", "live"),
            unsaved_ids=frozenset({"u3", "live"}),
            images=(MediaFact("live", "Just drawn"),),
        )
    )

    assert listed(snapshot) == {"Planner, rev 1": "saved", "Just drawn": "saved"}
    replies = {entry.kind: entry.reply for entry in snapshot.entries}
    assert replies["Image"] == ReplyRef(True, None, 3)


def test_no_canvas_owner_or_no_branch_is_not_a_failure(chat):
    chat.add_canvas("Planner", ("u1", "a1", "u2", "a2"))

    assert listed(chat.read(canvas=None)) == {}
    # The Canvas owner refuses a branch it cannot check, so it is not asked.
    assert listed(chat.read(chat.request(branch_ids=(), reply_ids=()))) == {}
    unsent = chat.request(conversation_id=None, run_conversation_id=SESSION)
    assert listed(chat.read(unsent)) == {}


# -- changed files -------------------------------------------------------------


def test_changed_files_say_whether_their_folder_is_still_linked(chat):
    project, gone = chat.add_folder(), chat.add_folder("gone")
    (project / "nested").mkdir()
    (project / "deleted").mkdir()
    outside = chat.path / "project-copy"
    outside.mkdir()
    for root in (
        project,
        project / "nested",
        project / "deleted",
        gone,
        outside,
    ):
        chat.add_change(root)
    chat.add_change(project, reply="a2b", files=9)
    chat.add_change(project, conversation="another", files=9)
    gone.rmdir()
    (project / "deleted").rmdir()

    snapshot = chat.read()

    assert listed(snapshot) == {
        "5 changed, project": "on disk",
        "5 changed, nested": "on disk",
        "5 changed, deleted": "folder missing",
        "5 changed, gone": "folder missing",
        "5 changed, project-copy": "folder no longer linked",
    }
    assert snapshot.tracking_off is False
    assert {entry.reply for entry in snapshot.entries} == {ReplyRef(True, AT["a2"], 2)}


def test_a_queued_agents_files_follow_its_branch(chat):
    for folder, message_id in (("ours", "a2"), ("theirs", "a2b")):
        chat.add_change(chat.add_folder(folder), reply=None)
        with chat.runs.transaction() as conn:
            conn.execute(
                "UPDATE agent_runs SET queued_owner_message_id = ? WHERE id = "
                "(SELECT run_id FROM change_snapshots ORDER BY id DESC LIMIT 1)",
                (message_id,),
            )

    assert listed(chat.read()) == {"5 changed, ours": "on disk"}


def test_a_folder_relinked_in_another_case_is_the_same_folder(chat):
    folder = chat.path.resolve() / "Proj"
    (folder / "nested").mkdir(parents=True)
    relinked = folder.with_name("proj")
    if not relinked.exists():
        pytest.skip("this file system is case-sensitive")
    chat.registry.add_folder_binding(WORKSPACE, relinked)
    chat.add_change(folder)
    chat.add_change(folder / "nested")

    assert listed(chat.read()) == {
        "5 changed, Proj": "on disk",
        "5 changed, nested": "on disk",
    }


def test_an_unreadable_nested_folder_does_not_hide_the_other_rows(chat):
    project = chat.add_folder()
    closed = project / "closed"
    (closed / "nested").mkdir(parents=True)
    chat.add_change(project)
    chat.add_change(closed / "nested")
    closed.chmod(0)
    try:
        if os.access(closed, os.X_OK):
            pytest.skip("permissions do not apply to this user or platform")
        snapshot = chat.read()
    finally:
        closed.chmod(0o700)

    assert listed(snapshot) == {
        "5 changed, project": "on disk",
        "5 changed, nested": "folder missing",
    }


def test_rows_that_share_a_folder_check_it_once(chat, monkeypatch):
    project = str(chat.add_folder())
    looked_at = []
    isdir = os.path.isdir

    def counted(path):
        looked_at.append(path)
        return isdir(path)

    monkeypatch.setattr(os.path, "isdir", counted)

    def looks(runs):
        for _ in range(runs):
            chat.add_change(project)
        looked_at.clear()
        assert set(listed(chat.read()).values()) == {"on disk"}
        return looked_at.count(project)

    assert looks(1) == looks(4) > 0


def test_an_imported_folder_still_waiting_for_review_is_held(chat):
    chat.add_change(chat.add_folder())
    (binding,) = chat.registry.list_folder_bindings(WORKSPACE)
    with chat.registry.db.transaction() as conn:
        conn.execute(
            "INSERT INTO mobile_import_authority_holds "
            "(operation_id, authority_kind, authority_id) VALUES ('op', 'binding', ?)",
            (binding.binding_id,),
        )

    assert listed(chat.read()) == {"5 changed, project": "folder held for review"}


@pytest.mark.parametrize("off", ["globally", "for the workspace"])
def test_tracking_off_still_lists_earlier_changes(chat, monkeypatch, off):
    chat.add_change(chat.add_folder())
    if off == "globally":
        monkeypatch.setenv("TLDW_CHANGE_REVIEW_ENABLED", "false")
    else:
        chat.registry.compare_and_set_change_review_consent(
            WORKSPACE,
            expected=chat.registry.read_change_review_consent(WORKSPACE),
            enabled=False,
        )

    snapshot = chat.read()

    assert snapshot.tracking_off is True
    assert listed(snapshot) == {"5 changed, project": "on disk"}


def test_unreadable_consent_is_a_failure_and_not_tracking_off(chat):
    chat.add_change(chat.add_folder())
    with chat.registry.db.transaction() as conn:
        conn.execute("ALTER TABLE workspace_change_review RENAME TO lost")

    snapshot = chat.read()

    assert snapshot.failed == ("File changes",)
    assert snapshot.tracking_off is False


# -- notes and Chatbook artifacts ----------------------------------------------


@pytest.mark.asyncio
async def test_real_console_saves_are_found_after_reopening(console):  # noqa: F811
    session, reply = _saved_chat(console, "Source")
    await _save_note(console, "capture-note", reply.id)
    await console.screen._message._save_console_message_as_chatbook(reply.id)
    branch = console.store.canvas_active_path_message_ids(session.id)
    path = console.db.db_path
    console.db.close_connection()

    db = CharactersRAGDB(path, "reopened")
    try:
        snapshot = read_outputs(
            OutputsRequest(
                session_id=session.id,
                conversation_id=session.persisted_conversation_id,
                run_conversation_id=session.persisted_conversation_id,
                workspace_id=WORKSPACE,
                temporary=False,
                branch_ids=branch,
                reply_ids=(reply.persisted_message_id,),
                known_ids=frozenset(),
                unsaved_ids=frozenset(),
                images=(),
                videos=(),
            ),
            OutputsSources(
                chat_db=db,
                notes_db=db,
                runs_db=None,
                canvas=None,
                video_store=None,
                chatbooks=LocalChatbookService(
                    registry_path=console.app.local_chatbook_service.registry_path
                ),
                registry=None,
            ),
        )
    finally:
        db.close_connection()

    assert {entry.kind for entry in snapshot.entries} == {"Note", "Chatbook"}
    for entry in snapshot.entries:
        assert entry.reply.on_branch and entry.reply.ordinal == 1
        assert entry.reply.created_at.utcoffset().total_seconds() == 0


def test_deleted_and_other_branch_notes_are_not_listed(chat):
    chat.add_note("Kept", "a1")
    chat.add_note("Other branch", "a2b")
    chat.add_note("Stale id", "in-memory-id")
    chat.db.soft_delete_note(chat.add_note("Deleted", "a1"), 1)

    snapshot = chat.read()

    assert listed(snapshot) == {"Kept": "saved", "Stale id": "saved"}
    replies = {entry.title: entry.reply for entry in snapshot.entries}
    assert replies == {"Kept": ReplyRef(True, AT["a1"], 1), "Stale id": None}


def test_a_source_that_is_your_own_message_is_not_called_a_reply(chat):
    chat.add_note("Mine", "u2")
    chat.add_note("Its", "a2")
    chat.canvas.activate_session(SESSION)
    chat.add_canvas("Drawn", ("u1", "a1", "u2"), temporary=True)

    sources = {e.title: e.reply for e in chat.read().entries}
    assert (sources["Mine"].is_reply, sources["Its"].is_reply) == (False, True)
    assert sources["Mine"].created_at.isoformat() == "2026-12-25T10:59:00+00:00"
    [drawn] = chat.read(chat.temporary_request()).entries
    assert drawn.reply == ReplyRef(True, None, 2, is_reply=False)


def test_only_this_conversations_chatbook_artifacts_are_listed(chat):
    here = chat.conversation
    chat.add_chatbook("Answer", conversation_id=here, message_id="a1")
    chat.add_chatbook("Old save", conversation_id=here, message_id="in-memory-id")
    chat.add_chatbook("Longer id", conversation_id=f"{here}x", message_id="a1")
    chat.add_chatbook("Unlinked")

    snapshot = chat.read()

    assert listed(snapshot) == {"Answer": "saved", "Old save": "saved"}
    replies = {entry.title: entry.reply for entry in snapshot.entries}
    assert replies == {"Answer": ReplyRef(True, AT["a1"], 1), "Old save": None}


# -- the whole read ------------------------------------------------------------


@pytest.mark.parametrize("broken", ALL_SOURCES)
def test_one_broken_source_is_named_and_the_others_still_appear(chat, broken):
    request = chat.add_one_of_each()
    assert len(chat.read(request).entries) == 6
    if broken == "Images":
        request, broken_sources = replace(request, images=(object(),)), {}
    else:
        name = {
            "Videos": "video_store",
            "Canvases": "canvas",
            "File changes": "runs_db",
            "Notes": "notes_db",
            "Chatbook artifacts": "chatbooks",
        }[broken]
        broken_sources = {name: Broken()}
    messages = []
    sink = logger.add(messages.append, level="TRACE", format="{message}{exception}")
    try:
        snapshot = chat.read(request, **broken_sources)
    finally:
        logger.remove(sink)

    assert snapshot.failed == (broken,) and len(snapshot.entries) == 5
    assert any(broken in message for message in messages)
    assert not any("secret" in message for message in messages)


def test_absent_owners_hold_nothing_unless_the_read_depends_on_them(chat):
    absent = {"canvas": None, "runs_db": None, "notes_db": None, "chatbooks": None}
    assert listed(chat.read(**absent, video_store=None)) == {}

    video = chat.request(videos=(MediaFact("a2", "Flight", 1, 1, "clip", "mp4"),))
    snapshot = chat.read(video, video_store=None, registry=None)
    assert snapshot.failed == ("Videos", "File changes")


def test_unknown_branch_membership_fails_every_source(chat):
    request = chat.add_one_of_each()

    for unreadable in (Broken(), None):
        snapshot = chat.read(request, chat_db=unreadable)
        assert snapshot.failed == ALL_SOURCES
        assert snapshot.entries == () and snapshot.tracking_off is False


def test_the_worker_thread_keeps_no_connection_open(chat):
    request, sources = chat.add_one_of_each(), chat.sources()

    def read():
        snapshot = read_outputs(request, sources)
        return snapshot, [
            getattr(local, "conn", None)
            for local in (
                chat.db._local,
                chat.runs._thread_local,
                chat.registry.db._thread_local,
            )
        ]

    with ThreadPoolExecutor(1) as pool:
        snapshot, connections = pool.submit(read).result()

    assert len(listed(snapshot)) == 6
    assert connections == [None, None, None]


def test_reading_changes_no_database_or_file(chat):
    request = chat.add_one_of_each()
    chat.add_recovered_video("a1", "kept")
    recovered = MediaFact("a1", "Recovered", 1, 1, "kept", "mp4")
    request = replace(request, videos=(*request.videos, recovered))

    def state():
        found = {}
        for path in sorted(chat.path.rglob("*")):
            if path.is_dir() or path.name.endswith(("-wal", "-shm")):
                continue
            if path.suffix in {".db", ".sqlite3"}:
                # Closing a reader may checkpoint the log, which moves bytes only.
                conn = sqlite3.connect(path)
                found[path] = list(conn.iterdump())
                conn.close()
            else:
                found[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        return found

    before = state()
    databases = {path.name for path, found in before.items() if type(found) is list}
    assert databases == {
        "chacha.db",
        "agent_runs.db",
        "workspaces.db",
        "catalog.sqlite3",
    }
    assert listed(chat.read(request))["Recovered"] == "saved"
    assert state() == before
