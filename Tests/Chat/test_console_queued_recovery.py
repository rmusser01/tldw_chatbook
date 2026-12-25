"""A queued agent's saved result after a restart (TASK-41284)."""

# ruff: noqa: F811 - fixtures are imported by name

import asyncio
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.console_controller_factory import bind_app, bind_fleet_marks
from Tests.Chat.test_automatic_wake_budget import attempts, close_rig
from Tests.Chat.test_console_fleet_wake import (
    _AppStub,
    _FakeWakeBridge,
    _quiet,
    _RecordingWakeGateway,
    _settle,
)
from Tests.Chat.test_console_queued_wake import (  # noqa: F401
    ask,
    at_rest,
    leave,
    rig,
    wake_spawned,
)
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused
from tldw_chatbook.Chat import console_launch_wake as launch
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.message_metadata import (
    MESSAGE_ORIGIN_QUEUED_DELEGATION,
    MessageMetadata,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.agent import _automatic_work_pause_notice

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

LONG_TASK = "Compare /Users/someone/private/notes.md with the plan. " + "Detail. " * 40


def finish(rig, asked, *, status="done", result="queued answer"):
    """Record a confirmed end, then lose the event that would have announced it."""
    step = {"index": 10_000_010, "kind": "agent_run_completed", "status": status}
    assert rig.db.set_terminal_with_step(
        asked.run_id, status, result, step, queued_receipt=asked.receipt
    )


def damage_chat(rig, sql, *values):
    """Change the saved chat behind the app's back, past its own guards."""
    with closing(sqlite3.connect(rig.store.persistence.db.db_path_str)) as conn, conn:
        conn.create_function(
            "console_semantic_mutation_authorized", 2, lambda *_args: 1
        )
        conn.execute(sql, values)


def rewrite_row(rig, asked, sql, *values):
    damage_chat(
        rig, f"UPDATE messages SET {sql}, version=version+1 WHERE id=?",
        *values, asked.row.persisted_message_id,
    )


@pytest.fixture
async def restart(rig, tmp_path, monkeypatch):
    """Close everything the rig opened and start again from its two files."""
    monkeypatch.setattr(launch, "autowake_enabled", lambda: True)
    opened = []
    runs = tmp_path / "agent_runs.db"
    chat = tmp_path / "chacha.sqlite"

    async def close():
        if not opened:
            await close_rig(rig.parts)
            (tmp_path / "runs.db").rename(runs)
        elif opened[-1] is not None:
            await close_rig(opened[-1].parts)
            opened[-1] = None

    async def start():
        await close()
        AgentRunsDB._swept_paths.discard(str(runs))  # as in a new process
        chacha = CharactersRAGDB(str(chat), client_id="t")
        app = _AppStub(chacha)
        app.app_config = {}
        app.local_chat_conversation_service = ChatConversationService(chacha)
        app.chat_conversation_scope_service = ChatConversationScopeService(
            local_service=app.local_chat_conversation_service, server_service=None
        )
        found = launch.pending_conversations_at_launch(app)
        db = owned_agent_runs_db(runs, client_id="t")
        store = ConsoleChatStore(persistence=ChatPersistenceService(chacha))
        gateway, bridge = _RecordingWakeGateway(), _FakeWakeBridge(db)
        controller = ConsoleChatController(
            store=store, provider_gateway=gateway, agent_bridge=bridge,
            agent_runtime_enabled=False,
        )
        bind_app(controller, app)
        bind_fleet_marks(controller, app)
        wake = controller.fleet_wake
        wake.wire()
        wake.start_recovery()
        monkeypatch.setattr(launch, "_ensure_launch_runtime", lambda _app: controller)
        hydrated = await launch.deliver_launch_wakes(app)
        assert await wake.wait_for_recovery()
        again = SimpleNamespace(
            parts=(chacha, app, db, store, None, gateway, bridge, controller),
            found=found, hydrated=hydrated, db=db, store=store, gateway=gateway,
            wake=wake, chacha=chacha, cid=rig.session.id,
        )
        opened.append(again)
        return again

    yield start
    if opened:
        await close()


def messages(again):
    with again.chacha.transaction() as conn:
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT id, content, deleted FROM messages ORDER BY rowid"
            )
        ]


async def nothing_starts(again):
    await at_rest(again)
    assert await _quiet(lambda: again.gateway.payloads or again.wake._active, 0.4)


def in_review(again, asked, reason):
    snapshot = again.db.automatic_work.snapshot(asked.receipt.work_chain_id)
    assert (snapshot.status, snapshot.pause_reason) == ("review_required", reason)
    assert again.wake.pause_reason(again.cid) == reason
    assert snapshot.used["generation"] == 0
    assert again.db.get_run(asked.run_id)["wake_delivered_at"] is None
    with pytest.raises((AutomaticWorkRefused, ValueError)):
        again.db.automatic_work.claim_wake(
            asked.receipt.work_chain_id, attempt_id=uuid4().hex,
            owner_id=again.wake.runtime_owner_id, session_id=again.cid,
            run_ids=(asked.run_id,),
        )
    assert attempts(again.db) == []


# --- AC#1: a finished result is delivered once ---------------------------------


@pytest.mark.parametrize("status", ["done", "error", "cancelled"])
async def test_a_confirmed_result_is_delivered_once_after_a_restart(
    rig, restart, status
):
    asked = ask(rig, LONG_TASK)
    finish(rig, asked, status=status)

    again = await restart()
    assert (again.found, again.hydrated) == ((again.cid,), 1)
    assert await _settle(
        lambda: again.db.get_run(asked.run_id)["wake_delivered_at"] is not None
    )
    assert len(again.gateway.payloads) == 1
    assert LONG_TASK not in str(again.gateway.payloads)
    assert (asked.row.persisted_message_id, LONG_TASK, 0) in messages(again)
    assert again.wake.pause_reason(again.cid) is None

    third = await restart()
    assert (third.found, third.hydrated) == ((), 0)
    await nothing_starts(third)


async def test_a_result_for_another_branch_waits_there_after_a_restart(rig, restart):
    asked = ask(rig)
    finish(rig, asked)
    leave(rig)

    again = await restart()
    await nothing_starts(again)
    assert again.wake.pause_reason(again.cid) is None
    assert again.wake.has_pending(again.cid)

    (session,) = again.store.sessions()
    (request,) = [
        node_id
        for node_id, node in again.store._nodes_by_session[session.id].items()
        if node.persisted_message_id == asked.row.persisted_message_id
    ]
    again.store.set_active_leaf(session.id, request)
    assert await _settle(
        lambda: again.db.get_run(asked.run_id)["wake_delivered_at"] is not None
    )
    assert len(again.gateway.payloads) == 1


# --- AC#2: a request that cannot be found --------------------------------------


@pytest.mark.parametrize(
    "damage",
    ["never written", "deleted", "run", "origin", "parent", "role", "chat"],
)
async def test_a_missing_or_different_request_keeps_its_result_for_review(
    rig, restart, damage
):
    asked = ask(rig, LONG_TASK)
    finish(rig, asked)
    if damage == "never written":
        damage_chat(
            rig, "UPDATE conversations SET active_leaf_message_id=? WHERE id=?",
            rig.first.persisted_message_id, rig.session.id,
        )
        damage_chat(
            rig, "DELETE FROM messages WHERE id=?", asked.row.persisted_message_id
        )
    elif damage == "deleted":
        rewrite_row(rig, asked, "deleted=1")
    elif damage == "run":
        rewrite_row(rig, asked, "metadata_json=?", MessageMetadata(
            origin=MESSAGE_ORIGIN_QUEUED_DELEGATION, delegated_run_id=uuid4().hex
        ).to_json())
    elif damage == "origin":
        rewrite_row(rig, asked, "metadata_json=NULL")
    elif damage == "parent":
        rewrite_row(rig, asked, "parent_message_id=NULL")
    elif damage == "role":
        rewrite_row(rig, asked, "sender='assistant'")
    else:
        rig.store.persistence.db.add_conversation({"id": "elsewhere", "title": "Other"})
        rewrite_row(rig, asked, "conversation_id='elsewhere'")
    with rig.store.persistence.db.transaction() as conn:
        before = [tuple(row) for row in conn.execute(
            "SELECT id, content, deleted FROM messages ORDER BY rowid")]

    for _ in range(2):  # and the next start says the same
        again = await restart()
        await nothing_starts(again)
        in_review(again, asked, "queued_request_missing")
        assert messages(again) == before
        assert again.db.get_run(asked.run_id)["result"] == "queued answer"
    notice = _automatic_work_pause_notice("queued_request_missing")
    assert "Delegated request could not be restored" in notice
    assert "View all runs" in notice


async def test_news_from_a_vanished_reply_is_kept_for_review(rig, restart):
    """What a wake started belongs under that wake's reply, not just the request."""
    asked = ask(rig)
    finish(rig, asked)
    rig.db.mark_wake_delivered([asked.run_id])
    spawned = wake_spawned(rig, asked)
    rig.db.set_status(spawned.child, "done", "helper answer")
    rewrite_row(rig, SimpleNamespace(row=spawned.reply), "deleted=1")

    again = await restart()
    await nothing_starts(again)
    assert again.wake.pause_reason(again.cid) == "queued_request_missing"
    assert again.db.get_run(spawned.child)["wake_delivered_at"] is None


async def test_one_lost_request_does_not_hold_another(rig, restart):
    lost = ask(rig, "lost")
    finish(rig, lost)
    rewrite_row(rig, lost, "metadata_json=NULL")
    kept = ask(rig, "kept")
    finish(rig, kept)

    again = await restart()
    assert await _settle(
        lambda: again.db.get_run(kept.run_id)["wake_delivered_at"] is not None
    )
    assert again.db.get_run(lost.run_id)["wake_delivered_at"] is None
    assert again.wake.pause_reason(again.cid) == "queued_request_missing"


# --- AC#3: work without a confirmed end ----------------------------------------


@pytest.mark.parametrize("ended", [None, "done", "error", "cancelled"])
@pytest.mark.parametrize("written", [True, False])
async def test_unconfirmed_work_is_shown_for_review_and_starts_nothing(
    rig, restart, ended, written
):
    asked = ask(rig, LONG_TASK)
    if not written:
        rewrite_row(rig, asked, "deleted=1")
    if ended:
        rig.db.set_status(asked.run_id, ended, "looks finished")

    for _ in range(2):
        again = await restart()
        assert (again.found, again.hydrated) == ((), 0)
        await nothing_starts(again)
        in_review(again, asked, "interrupted_work")
        run = again.db.get_run(asked.run_id)
        assert run["status"] == (ended or "error")
        assert run["result"] == ("looks finished" if ended else "Interrupted by app restart")


async def test_opening_the_chat_after_recovery_shows_the_review(rig, restart):
    """The user, not the launch, opens a chat whose agent was cut off."""
    asked = ask(rig)
    again = await restart()
    tree = await launch.load_console_conversation_tree(again.parts[1], again.cid)
    await launch.hydrate_console_session(
        app=again.parts[1], store=again.store, conversation_id=again.cid, tree=tree,
        settings=None,
    )
    again.wake.retry_soon()
    await nothing_starts(again)
    in_review(again, asked, "interrupted_work")
    assert [row.role for row in again.store.messages_for_session(
        again.store.sessions()[0].id
    )] == [ConsoleMessageRole.USER, ConsoleMessageRole.USER]


async def test_a_request_still_being_written_is_not_called_lost(rig):
    """This process may still write the row, so only an earlier one's is checked."""
    asked = ask(rig)
    finish(rig, asked)
    rewrite_row(rig, asked, "metadata_json=NULL")
    await rig.wake.recover()
    await asyncio.sleep(0)
    assert rig.wake.pause_reason(rig.session.id) is None
    snapshot = rig.db.automatic_work.snapshot(asked.receipt.work_chain_id)
    assert snapshot.status == "active"
