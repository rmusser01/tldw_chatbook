"""Saving a temporary chat after a Library or Canvas turn was deleted (TASK-56337).

A Library event names its question and a Canvas revision names a message. A
deleted message is not saved, so neither can be its events and revisions;
before, one of them made every save fail.
"""

import json
from dataclasses import replace

import pytest

from Tests.Chat.test_console_library_activity_buffer import (
    _event,
    _FailingContribution,
)
from tldw_chatbook.Canvas.models import CanvasScope
from tldw_chatbook.Canvas.service import CanvasService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_canvas_controller import ConsoleCanvasController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_message_delete import (
    delete_subtree_for_undo,
    restore_deleted_subtree,
)
from tldw_chatbook.Chat.library_activity import LibraryActivityContribution
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.bootstrap_profile

USER = ConsoleMessageRole.USER
ASSISTANT = ConsoleMessageRole.ASSISTANT


class _Chat:
    """A temporary chat whose replies can make and change Canvases."""

    def __init__(self, db):
        self.db = db
        self.canvas = ConsoleCanvasController(durable_service=CanvasService(db))
        self.store = ConsoleChatStore(
            persistence=ChatPersistenceService(db),
            canvas_promotion_participant=self.canvas,
            canvas_turn_controller=self.canvas,
        )
        self.session_id = self.store.create_session(ephemeral=True).id
        self.runs = 0

    def say(self, role, content):
        return self.store.append_message(self.session_id, role=role, content=content)

    def scope(self):
        self.runs += 1
        return CanvasScope(
            session_id=self.session_id,
            conversation_id=self.session_id,
            active_message_ids=tuple(
                self.store.active_path_message_ids(self.session_id)
            ),
            selected_canvas_id=None,
            selected_revision_id=None,
            run_id=f"run-{self.runs}",
            ephemeral=True,
        )

    def canvas_reply(self, content, parent=None):
        """Append a reply that creates a Canvas, or changes ``parent``."""
        reply = self.say(ASSISTANT, content)
        scope = self.scope()
        self.canvas.register_run(scope, assistant_message_id=reply.id, temporary=True)
        html = f"<p>{content}</p>"
        if parent is None:
            made = self.canvas.create_canvas(
                scope, tool_call_id="call", title="Page", html=html
            )
        else:
            made = self.canvas.update_canvas(
                scope,
                tool_call_id="call",
                canvas_id=parent.canvas_id,
                expected_parent_revision_id=parent.revision_id,
                html=html,
            )
        settlement = self.canvas.finish_run(scope.run_id, "done")
        live = self.store._message_or_raise(reply.id)
        live.metadata = MessageMetadata.from_json(settlement.metadata_json)
        live.status = live.assistant_generation_state = "complete"
        assert self.canvas.confirm_exact_settlement(settlement)
        return reply, made.revision

    def edit(self, html, origin, parent):
        """Put a block of ``origin`` into the Canvas, as the user can."""
        return self.canvas.interactive_update_canvas(
            self.scope(),
            origin_message_id=origin.id,
            canvas_id=parent.canvas_id,
            expected_parent_revision_id=parent.revision_id,
            html=f"<p>{html}</p>",
            temporary=True,
        ).revision

    def save(self):
        conversation_id = self.store.promote_ephemeral_session(self.session_id)
        assert conversation_id
        return conversation_id

    def saved_id(self, message):
        return self.store._message_or_raise(message.id).persisted_message_id

    def saved_revisions(self):
        """(id, parent, number, message) of each saved revision, by Canvas."""
        return [
            tuple(row)
            for row in self.db.get_connection().execute(
                "SELECT r.id, r.parent_revision_id, r.sequence, r.origin_message_id "
                "FROM canvas_revisions r JOIN canvas_documents d ON d.id = r.canvas_id "
                "ORDER BY d.created_at, r.canvas_id, r.sequence"
            )
        ]

    def activity(self, conversation_id):
        return [
            (row.message_id, json.loads(row.payload_json)["event_id"])
            for row in self.db.get_trajectory_rows(conversation_id)
            if row.event_kind == "library_activity"
        ]


@pytest.fixture
def chat(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.sqlite", "temporary-save")
    yield _Chat(db)
    db.close_connection()


@pytest.mark.parametrize("deleted", ["second", "both"])
def test_library_activity_of_a_deleted_question_is_left_out(chat, deleted):
    chat.say(USER, "hello")
    chat.say(ASSISTANT, "hi")
    first = chat.say(USER, "first")
    chat.store.admit_library_activity(chat.session_id, first.id, _event(1))
    chat.say(ASSISTANT, "answer")
    second = chat.say(USER, "second")
    chat.store.admit_library_activity(chat.session_id, second.id, _event(2))
    chat.store.delete_message((first if deleted == "both" else second).id)

    conversation_id = chat.save()

    kept = [] if deleted == "both" else [(chat.saved_id(first), "event-1")]
    assert chat.activity(conversation_id) == kept
    # The left-out event must not hold back what the saved chat records next.
    assert chat.store.pending_library_activity(chat.session_id) == ()
    third = chat.say(USER, "third")
    chat.store.persist_message_if_needed(third.id)
    result = chat.store.capture_library_activity(chat.session_id, third.id, _event(3))
    assert result.status == "saved"
    assert chat.activity(conversation_id) == [*kept, (chat.saved_id(third), "event-3")]


def test_a_canvas_of_a_deleted_reply_is_left_out(chat):
    chat.say(USER, "one")
    kept, page = chat.canvas_reply("kept")
    chat.say(USER, "two")
    deleted, _ = chat.canvas_reply("deleted")
    chat.store.delete_message(deleted.id)

    chat.save()

    assert chat.saved_revisions() == [(page.revision_id, None, 1, chat.saved_id(kept))]


def test_a_chat_is_saved_when_its_only_canvas_was_deleted(chat):
    chat.say(USER, "one")
    reply, _ = chat.canvas_reply("deleted")
    chat.store.delete_message(reply.id)

    chat.save()

    assert chat.saved_revisions() == []
    documents = chat.db.get_connection().execute("SELECT * FROM canvas_documents")
    assert documents.fetchall() == []


def test_an_undone_delete_keeps_the_canvas_and_the_activity(chat):
    question = chat.say(USER, "one")
    chat.store.admit_library_activity(chat.session_id, question.id, _event(1))
    reply, page = chat.canvas_reply("page")
    deleted, _held = delete_subtree_for_undo(chat.store, question.id)
    restore_deleted_subtree(chat.store, deleted)

    conversation_id = chat.save()

    assert chat.saved_revisions() == [(page.revision_id, None, 1, chat.saved_id(reply))]
    assert chat.activity(conversation_id) == [(chat.saved_id(question), "event-1")]


def test_a_gap_left_by_a_deleted_branch_is_closed(chat):
    """Two replies to one question changed the same Canvas; one is deleted."""
    chat.say(USER, "make")
    maker, made = chat.canvas_reply("made")
    question = chat.say(USER, "change")
    original, _ = chat.canvas_reply("original", made)
    chat.store.set_active_leaf(chat.session_id, question.id)
    regenerated, changed = chat.canvas_reply("regenerated", made)
    assert changed.sequence == 3
    chat.store.delete_message(original.id)

    conversation_id = chat.save()

    assert chat.saved_revisions() == [
        (made.revision_id, None, 1, chat.saved_id(maker)),
        (changed.revision_id, made.revision_id, 2, chat.saved_id(regenerated)),
    ]
    # The reply's card shows the number the Canvas opens with, live and saved.
    live = chat.store._message_or_raise(regenerated.id)
    row = chat.db.get_message_by_id(chat.saved_id(regenerated))
    for metadata in (live.metadata, MessageMetadata.from_json(row["metadata_json"])):
        assert [
            (card.revision_id, card.sequence, card.origin.message_id)
            for card in metadata.canvas_cards
        ] == [(changed.revision_id, 2, chat.saved_id(regenerated))]
    opened = CanvasService(chat.db).read_canvas(
        replace(
            chat.scope(),
            conversation_id=conversation_id,
            active_message_ids=chat.store.canvas_active_path_message_ids(
                chat.session_id
            ),
            ephemeral=False,
        ),
        changed.canvas_id,
    )
    assert opened.revision.sequence == 2
    assert opened.source == "<p>regenerated</p>"


def test_an_import_outlives_the_reply_that_made_its_canvas(chat):
    """A block of an earlier reply was put into the Canvas of a later one."""
    chat.say(USER, "show")
    source = chat.say(ASSISTANT, "here is a block")
    chat.say(USER, "make")
    maker, made = chat.canvas_reply("made")
    first = chat.edit("import", source, made)
    second = chat.edit("import again", source, made)
    chat.store.delete_message(maker.id)

    chat.save()

    origin = chat.saved_id(source)
    assert chat.saved_revisions() == [
        (first.revision_id, None, 1, origin),
        (second.revision_id, first.revision_id, 2, origin),
    ]


def test_a_version_continues_from_the_nearest_one_that_is_kept(chat):
    chat.say(USER, "make")
    maker, made = chat.canvas_reply("made")
    chat.say(USER, "change")
    changer, changed = chat.canvas_reply("changed", made)
    imported = chat.edit("import", maker, changed)
    chat.store.delete_message(changer.id)

    chat.save()

    origin = chat.saved_id(maker)
    assert chat.saved_revisions() == [
        (made.revision_id, None, 1, origin),
        (imported.revision_id, made.revision_id, 2, origin),
    ]


def test_two_branches_that_reused_a_number_are_saved(chat):
    """An edit by the user is numbered from its own branch only."""
    chat.say(USER, "make")
    maker, made = chat.canvas_reply("made")
    left = chat.say(USER, "left")
    first = chat.edit("left", left, made)
    chat.store.set_active_leaf(chat.session_id, maker.id)
    right = chat.say(USER, "right")
    second = chat.edit("right", right, made)
    assert first.sequence == second.sequence == 2

    chat.save()

    saved = {row[0]: row[1:] for row in chat.saved_revisions()}
    assert sorted(row[1] for row in saved.values()) == [1, 2, 3]
    for revision, message in ((first, left), (second, right)):
        parent, _number, origin = saved[revision.revision_id]
        assert (parent, origin) == (made.revision_id, chat.saved_id(message))


def test_a_save_that_fails_can_be_tried_again(chat):
    question = chat.say(USER, "one")
    chat.store.admit_library_activity(chat.session_id, question.id, _event(1))
    kept, page = chat.canvas_reply("kept")
    second = chat.say(USER, "two")
    chat.store.admit_library_activity(chat.session_id, second.id, _event(2))
    chat.canvas_reply("deleted", page)
    chat.store.delete_message(second.id)

    with pytest.raises(RuntimeError, match="injected promotion failure"):
        # Written last, once the Canvas and activity rows are in.
        with pytest.MonkeyPatch.context() as patch:
            write = LibraryActivityContribution.write

            def fail(self, **kwargs):
                write(self, **kwargs)
                _FailingContribution().write(**kwargs)

            patch.setattr(LibraryActivityContribution, "write", fail)
            chat.save()
    assert chat.saved_revisions() == []
    conversation_id = chat.save()

    assert chat.saved_revisions() == [(page.revision_id, None, 1, chat.saved_id(kept))]
    assert chat.activity(conversation_id) == [(chat.saved_id(question), "event-1")]


def test_save_and_send_keeps_a_rename_made_while_the_send_was_paused(chat):
    """The rename belongs to the unsent question, which is saved only later."""
    chat.say(USER, "one")
    reply, page = chat.canvas_reply("page")
    unsent = chat.store.append_message(
        chat.session_id, role=USER, content="two", awaits_acceptance=True
    )
    renamed = chat.canvas.interactive_rename_canvas(
        chat.scope(),
        origin_message_id=unsent.id,
        canvas_id=page.canvas_id,
        expected_parent_revision_id=page.revision_id,
        title="New title",
        temporary=True,
    ).revision

    assert chat.store.promote_ephemeral_session(chat.session_id)

    origin = chat.saved_id(reply)
    assert chat.saved_id(unsent) is None
    assert chat.saved_revisions() == [
        (page.revision_id, None, 1, origin),
        (renamed.revision_id, page.revision_id, 2, origin),
    ]


def test_save_keeps_canvas_rename_anchored_under_refused_or_pending_echo(chat):
    """Canvas edits under unsaved refused/pending echoes re-anchor to saved ancestors."""
    chat.say(USER, "one")
    reply, page = chat.canvas_reply("page")
    refused = chat.store.append_message(
        chat.session_id, role=USER, content="refused", awaits_acceptance=True
    )
    chat.store.mark_message_send_blocked(refused.id)
    pending = chat.store.append_message(
        chat.session_id, role=USER, content="pending", awaits_acceptance=True
    )
    renamed_on_refused = chat.canvas.interactive_rename_canvas(
        chat.scope(),
        origin_message_id=refused.id,
        canvas_id=page.canvas_id,
        expected_parent_revision_id=page.revision_id,
        title="Renamed on refused",
        temporary=True,
    ).revision
    renamed_on_pending = chat.canvas.interactive_rename_canvas(
        chat.scope(),
        origin_message_id=pending.id,
        canvas_id=page.canvas_id,
        expected_parent_revision_id=renamed_on_refused.revision_id,
        title="Renamed on pending",
        temporary=True,
    ).revision

    chat.save()

    origin = chat.saved_id(reply)
    assert chat.saved_id(refused) is None
    assert chat.saved_id(pending) is None
    assert chat.saved_revisions() == [
        (page.revision_id, None, 1, origin),
        (renamed_on_refused.revision_id, page.revision_id, 2, origin),
        (renamed_on_pending.revision_id, renamed_on_refused.revision_id, 3, origin),
    ]
