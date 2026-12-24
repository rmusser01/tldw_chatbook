"""TASK-33621.195: this device's pre-provider reply row owns a checkpoint.

Regenerate, Edit & resend and Continue save an empty ``accepted`` reply row
before the provider is called. On dev that row had no dispatch checkpoint, so
after a crash it reopened as the inert checkpoint-free owner with no actions.
Now the same transaction writes a device-local checkpoint; provider entry moves
it ``accepted`` -> ``dispatch_started`` with the existing compare-and-swap; and
the window holds the reply's dispatch lock until the reply settles.

Everything here is the real controller, store and SQLite file. "Crash" is the
database copied while the provider hangs (what a killed process leaves), into
another directory, so no live window holds the copy's locks; the relaunch is
the production hydration. Owner decision 2026-11-29: Regenerate and Edit
retry; Continue reopens with Retry disabled as can't-be-rebuilt; wake and goal
rows stay checkpoint-free.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_dispatch_recovery_relaunch import _relaunch
from Tests.Chat.test_console_turn_resend import (
    REPLY,
    _console,
    _controller,
    _Gateway,
    _path,
)
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_UNKNOWN_COPY,
    CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    ConsoleDispatchRecoveryActionId,
    ConsoleDispatchRecoveryKind,
    ConsoleMessageRole,
)
from tldw_chatbook.DB.assistant_generation_state import (
    render_exported_assistant_content,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

# Drives the real controller and store (lessons-testing-evidence.md).
pytestmark = pytest.mark.bootstrap_profile

USER = ConsoleMessageRole.USER
ASSISTANT = ConsoleMessageRole.ASSISTANT
KIND = ConsoleDispatchRecoveryKind
ACTION = ConsoleDispatchRecoveryActionId
LOCK_DIRECTORY = "console_dispatch_locks"
#: The card's wording for a checkpoint-free owner (TASK-33621.30).
UNCONFIRMED_ROW = "Response was accepted but its delivery wasn't confirmed."
UNCONFIRMED_CARD = UNCONFIRMED_ROW + " Send a new message to continue."
NO_RECOVERY = "No response recovery is available."
NOT_SENT = "Mix-in attempt could not be saved; response was not sent."


@pytest.fixture
def databases():
    """Close every database a test opens, newest first."""
    opened: list[CharactersRAGDB] = []
    yield opened
    for db in reversed(opened):
        db.close()


class HangingGateway(_Gateway):
    """Hangs inside the provider call until released, then replies."""

    def __init__(self) -> None:
        super().__init__("ok")
        self.calls = 0
        self.hang = False
        self.checkpoints_seen: list[tuple[str, str] | None] = []
        self.db: CharactersRAGDB | None = None

    async def stream_chat(self, _resolution, messages, **_kwargs):
        self.calls += 1
        self.seen.append(list(messages))
        if self.db is not None:
            rows = checkpoints(self.db)
            self.checkpoints_seen.append(rows[0][:2] if rows else None)
        if self.hang:
            self.started.set()
            await self.release.wait()
        yield REPLY


def checkpoints(db: CharactersRAGDB) -> list[tuple]:
    return [
        tuple(row)
        for row in db.get_connection()
        .execute(
            "SELECT assistant_message_id, state, user_message_id, origin, "
            "checkpoint_revision, reconstructability_json "
            "FROM console_dispatch_checkpoints ORDER BY created_at"
        )
        .fetchall()
    ]


def lock_files(db: CharactersRAGDB) -> list[str]:
    directory = Path(db.db_path).parent / LOCK_DIRECTORY
    return sorted(p.name for p in directory.iterdir()) if directory.exists() else []


def row(db: CharactersRAGDB, message_id: str) -> dict:
    found = db.get_message_by_id(message_id)
    assert found is not None
    return found


def window(tmp_path: Path, databases) -> SimpleNamespace:
    """One Console window with a persisted chat holding one healthy turn."""
    console = _console(tmp_path, databases)
    gateway = HangingGateway()
    gateway.db = console.db
    console.gateway = gateway
    console.controller = _controller(console.store, gateway)
    return console


async def first_turn(console) -> tuple[str, str]:
    result = await console.controller.submit_draft("first question")
    assert result.accepted, result.visible_copy
    user, reply = _path(console)[:2]
    assert (user.role, reply.role) == (USER, ASSISTANT)
    return user.id, reply.id


def conversation_of(console) -> str:
    conversation_id = console.store._sessions[
        console.session_id
    ].persisted_conversation_id
    assert conversation_id is not None
    return conversation_id


async def start_hanging(console, action) -> tuple[asyncio.Task, str]:
    """Run an action until its provider call hangs; return the new reply id."""
    console.gateway.hang = True
    console.gateway.started.clear()
    console.gateway.release.clear()
    before = {m.id for m in console.store.all_messages_for_session(console.session_id)}
    task = asyncio.create_task(action())
    await asyncio.wait_for(console.gateway.started.wait(), 10)
    new = [
        m
        for m in console.store.all_messages_for_session(console.session_id)
        if m.id not in before and m.role is ASSISTANT
    ]
    assert len(new) == 1
    return task, new[0].id


async def finish(console, task) -> object:
    console.gateway.release.set()
    console.gateway.hang = False
    return await asyncio.wait_for(task, 10)


def crash_copy(console, tmp_path: Path, name: str, databases) -> CharactersRAGDB:
    """What a killed window leaves: the file, in a directory no window locks."""
    directory = tmp_path / name
    directory.mkdir()
    with closing(sqlite3.connect(directory / "ChaChaNotes.db")) as copy:
        console.db.get_connection().backup(copy)
    db = CharactersRAGDB(directory / "ChaChaNotes.db", client_id=f"{name}-window")
    databases.append(db)
    return db


async def relaunch(db, conversation_id) -> SimpleNamespace:
    restored = await _relaunch(db, conversation_id)
    gateway = HangingGateway()
    gateway.db = db
    restored.gateway = gateway
    restored.controller = _controller(restored.store, gateway)
    return restored


def actions(recovery) -> list[tuple[str, bool, str]]:
    return [(a.label, a.enabled, a.disabled_reason) for a in recovery.actions]


# -- the checkpoint and its lock, in the window that saves the reply ---------


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["regenerate", "edit"])
async def test_a_reply_saved_before_provider_entry_owns_a_dispatch_started_checkpoint(
    tmp_path, databases, route
) -> None:
    """At the provider call the reply's checkpoint is dispatch_started and locked.

    Red on dev: no checkpoint (the provider saw ``None``) and no lock file.
    """
    console = window(tmp_path, databases)
    user_id, reply_id = await first_turn(console)
    action = (
        (lambda: console.controller.regenerate_message(reply_id))
        if route == "regenerate"
        else (lambda: console.controller.edit_and_resend_message(user_id, "edited"))
    )
    task, new_reply = await start_hanging(console, action)

    [(assistant, state, owner_user, origin, _rev, rebuild)] = checkpoints(console.db)
    assert (assistant, state, origin) == (new_reply, "dispatch_started", "manual")
    parent = row(console.db, new_reply)["parent_message_id"]
    assert owner_user == parent  # the reply's own user row anchors it
    assert row(console.db, owner_user)["sender"] == "user"
    assert json.loads(rebuild)["prefill_reconstructable"] is True
    assert console.gateway.checkpoints_seen[-1] == (new_reply, "dispatch_started")
    assert len(lock_files(console.db)) == 1
    live = console.store.dispatch_recovery_for_session(console.session_id)
    assert live is not None and live.assistant_message_id == new_reply
    assert live.in_flight and not live.recovery_needed

    result = await finish(console, task)

    assert result.accepted, result.visible_copy
    assert checkpoints(console.db) == []
    assert lock_files(console.db) == []
    assert row(console.db, new_reply)["content"] == REPLY
    assert row(console.db, new_reply)["assistant_generation_state"] == "complete"
    assert console.store.dispatch_recovery_for_session(console.session_id) is None


@pytest.mark.asyncio
async def test_a_provider_failure_settles_the_checkpoint_and_frees_the_lock(
    tmp_path, databases
) -> None:
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    console.gateway.mode = "error"

    async def failing(_resolution, _messages, **_kwargs):
        console.gateway.calls += 1
        raise RuntimeError("provider exploded")
        yield ""  # pragma: no cover

    console.gateway.stream_chat = failing
    result = await console.controller.regenerate_message(reply_id)

    assert console.gateway.calls >= 1
    assert result.provider_started or console.gateway.calls
    assert checkpoints(console.db) == []
    assert lock_files(console.db) == []
    assert console.store.dispatch_recovery_for_session(console.session_id) is None


# -- after a crash: Retry, exactly once ---------------------------------------


def capture_actions(console, monkeypatch) -> list[int]:
    """Make Regenerate and Edit & resend freeze Capture On, as a captured chat does.

    Returns the list each captured request freeze appends to.
    """
    from tldw_chatbook.Chat import console_action_capture
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

    monkeypatch.setattr(
        console_action_capture,
        "_capture_mode",
        lambda controller, session_id: (
            ConsoleTraceCaptureMode.CAPTURE_ON,
            controller.capture_policy_snapshot(session_id),
        ),
    )
    frozen: list[int] = []
    freeze = console_action_capture._freeze_request

    def counted(*args, **kwargs):
        frozen.append(1)
        return freeze(*args, **kwargs)

    monkeypatch.setattr(console_action_capture, "_freeze_request", counted)
    return frozen


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ["off", "on"])
@pytest.mark.parametrize("route", ["regenerate", "edit"])
async def test_a_crashed_reply_reopens_with_retry_and_one_retry_sends_once(
    tmp_path, databases, monkeypatch, route, capture
) -> None:
    """AC#1/#5: crash mid-reply, relaunch, Retry anyway sends exactly once.

    Red on dev: the reply reopens as the inert checkpoint-free owner
    (REMOTE_ACCEPTED, no actions) and Retry is refused. ``capture="on"`` runs
    the action down the captured path, which freezes its own request.
    """
    console = window(tmp_path, databases)
    user_id, reply_id = await first_turn(console)
    frozen = capture_actions(console, monkeypatch) if capture == "on" else []
    action = (
        (lambda: console.controller.regenerate_message(reply_id))
        if route == "regenerate"
        else (lambda: console.controller.edit_and_resend_message(user_id, "edited"))
    )
    task, stale = await start_hanging(console, action)
    assert len(frozen) == (1 if capture == "on" else 0)  # the path it took
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)

    restored = await relaunch(db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)

    assert recovery is not None, "the crashed reply reopens with no card"
    assert recovery.kind is KIND.DISPATCH_STARTED
    assert recovery.visible_copy == CONSOLE_DISPATCH_UNKNOWN_COPY
    assert "device" not in recovery.visible_copy.lower()
    assert actions(recovery) == [("Retry anyway", True, ""), ("Discard", True, "")]
    assert restored.store.dispatch_recovery_blocks_submission(restored.session_id)

    result = await restored.controller.retry_dispatch_recovery(restored.session_id)

    assert result.accepted, result.visible_copy
    assert restored.gateway.calls == 1
    # The rows the checkpoint was judged on are the rows the Retry rebuilt:
    # it sent exactly the request the action had sent.
    assert restored.gateway.seen[-1] == console.gateway.seen[-1]
    assert row(db, stale)["content"] == REPLY
    assert row(db, stale)["assistant_generation_state"] == "complete"
    assert checkpoints(db) == []
    assert lock_files(db) == []
    assert restored.store.dispatch_recovery_for_session(restored.session_id) is None

    again = await restored.controller.retry_dispatch_recovery(restored.session_id)

    assert again.accepted is False and again.visible_copy == NO_RECOVERY
    assert restored.gateway.calls == 1


@pytest.mark.asyncio
async def test_a_second_press_during_the_retry_is_refused_with_no_provider_call(
    tmp_path, databases
) -> None:
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, stale = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)
    restored = await relaunch(db, conversation_of(console))
    restored.gateway.hang = True

    first = asyncio.create_task(
        restored.controller.retry_dispatch_recovery(restored.session_id)
    )
    await asyncio.wait_for(restored.gateway.started.wait(), 10)
    second = await restored.controller.retry_dispatch_recovery(restored.session_id)

    assert second.accepted is False
    assert restored.gateway.calls == 1
    restored.gateway.release.set()
    assert (await asyncio.wait_for(first, 10)).accepted
    assert restored.gateway.calls == 1
    assert row(db, stale)["content"] == REPLY


@pytest.mark.asyncio
async def test_a_continue_reply_reopens_as_cannot_be_rebuilt_with_discard(
    tmp_path, databases
) -> None:
    """Q3 (owner 2026-11-29): Retry is disabled for the existing reason.

    Red on dev: no checkpoint, so the card is the inert checkpoint-free one.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, stale = await start_hanging(
        console, lambda: console.controller.continue_from_message(reply_id)
    )
    [(_assistant, _state, _user, _origin, _rev, rebuild)] = checkpoints(console.db)
    assert json.loads(rebuild)["prefill_reconstructable"] is False
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)

    restored = await relaunch(db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)

    assert recovery is not None and recovery.kind is KIND.DISPATCH_STARTED
    assert recovery.assistant_message_id == stale
    assert actions(recovery) == [
        ("Retry anyway", False, CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON),
        ("Discard", True, ""),
    ]
    refused = await restored.controller.retry_dispatch_recovery(restored.session_id)
    assert refused.accepted is False and restored.gateway.calls == 0

    discarded = await restored.controller.discard_dispatch_recovery(restored.session_id)

    assert discarded.accepted, discarded.visible_copy
    assert row(db, stale)["assistant_generation_state"] == "discarded"
    assert checkpoints(db) == [] and lock_files(db) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["regenerate", "edit"])
async def test_a_reply_sent_with_a_native_reasoning_prefill_is_started_and_never_retried(
    tmp_path, databases, route
) -> None:
    """A pinned native reasoning prefill composes with the reply's checkpoint.

    Dev's native prefill gives the stream its own provider-entry step. Red
    before: that step replaced the checkpoint's, so the provider was called
    with the checkpoint still ``accepted`` (a crash then read "not sent"), and
    the checkpoint said a Retry could rebuild a request whose seed it never
    re-sends. A normal send with a native prefill is not rebuildable either
    (``send_reconstructability``'s ``prefilled``).
    """
    from Tests.Chat.test_reasoning_prefill_lifecycle import supported
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    console = window(tmp_path, databases)
    console.gateway.resolve_reasoning_prefill = supported
    seeds: list[object] = []
    stream = console.gateway.stream_chat

    async def seeded(resolution, messages, **kwargs):
        seeds.append(kwargs.get("reasoning_prefill"))
        async for item in stream(resolution, messages, **kwargs):
            yield item

    console.gateway.stream_chat = seeded
    user_id, reply_id = await first_turn(console)
    pinned = await console.store.save_reasoning_prefill_pin(
        console.session_id, PrefillValue(text="Pin")
    )
    assert pinned.save_status == "saved", pinned
    action = (
        (lambda: console.controller.regenerate_message(reply_id))
        if route == "regenerate"
        else (lambda: console.controller.edit_and_resend_message(user_id, "edited"))
    )
    task, stale = await start_hanging(console, action)

    assert seeds[-1] is not None and seeds[-1].value.text == "Pin"
    [(assistant, state, _user, _origin, _rev, rebuild)] = checkpoints(console.db)
    assert (assistant, state) == (stale, "dispatch_started")
    assert console.gateway.checkpoints_seen[-1] == (stale, "dispatch_started")
    assert json.loads(rebuild)["prefill_reconstructable"] is False
    db = crash_copy(console, tmp_path, "crashed", databases)
    result = await finish(console, task)
    assert result.accepted, result.visible_copy
    assert checkpoints(console.db) == [] and lock_files(console.db) == []

    restored = await relaunch(db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)

    assert recovery is not None and recovery.kind is KIND.DISPATCH_STARTED
    assert actions(recovery)[0][:2] == ("Retry anyway", False)
    assert actions(recovery)[1] == ("Discard", True, "")


# -- what stays as it was ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_wake_or_goal_reply_row_stays_checkpoint_free_and_inert(
    tmp_path, databases
) -> None:
    """Q3: the anchorless (wake and goal) pending reply writes no checkpoint."""
    console = window(tmp_path, databases)
    await first_turn(console)
    reply = console.store.append_message(
        console.session_id, role=ASSISTANT, content="", persist=True
    )
    await console.controller.prompt_mixin_service().save_pending_reply(
        console.session_id, reply.id
    )
    assert row(console.db, reply.id)["assistant_generation_state"] == "accepted"
    assert checkpoints(console.db) == []

    restored = await relaunch(console.db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)

    assert recovery is not None and recovery.kind is KIND.REMOTE_ACCEPTED
    assert recovery.actions == () and recovery.visible_copy == UNCONFIRMED_CARD
    assert lock_files(console.db) == []


@pytest.mark.asyncio
async def test_a_pending_reply_owner_holding_its_checkpoint_is_never_replaced(
    tmp_path, databases
) -> None:
    """AC#7: the TASK-33621.30 yield stays limited to checkpoint-free owners.

    Red on dev: the regenerate has no owner, so the other publication lands.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, new_reply = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert owner is not None and owner.checkpoint is not None, "no pending owner"
    assert owner.kind is KIND.DISPATCH_STARTED

    with pytest.raises(RuntimeError, match="Durable dispatch recovery owner changed"):
        console.store.publish_durable_dispatch_checkpoint(
            console.session_id,
            replace(owner.checkpoint, assistant_message_id="another-assistant"),
            in_flight=False,
        )

    assert console.store.dispatch_recovery_for_session(console.session_id) == owner
    assert (await finish(console, task)).accepted
    assert row(console.db, new_reply)["content"] == REPLY


@pytest.mark.asyncio
async def test_a_checkpoint_free_reply_row_reads_the_cards_wording(
    tmp_path, databases
) -> None:
    """AC#6: the row and the card agree; export copy is unchanged.

    Red on dev: the row reads "Response accepted; waiting for dispatch."
    """
    from tldw_chatbook.Widgets.Console.console_transcript import _message_body

    console = window(tmp_path, databases)
    user_id, _reply_id = await first_turn(console)
    # A synced or imported reply: an accepted row with no local checkpoint.
    ChatPersistenceService(console.db).save_pending_assistant(
        conversation_of(console), "synced-reply-1", user_id, None
    )
    console.db.set_conversation_active_leaf(conversation_of(console), "synced-reply-1")

    restored = await relaunch(console.db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)
    assert recovery is not None and recovery.kind is KIND.REMOTE_ACCEPTED
    assert recovery.visible_copy == UNCONFIRMED_CARD
    stale = next(
        m for m in _path(restored) if m.persisted_message_id == "synced-reply-1"
    )

    assert _message_body(stale) == UNCONFIRMED_ROW
    assert recovery.visible_copy.startswith(_message_body(stale))
    assert (
        render_exported_assistant_content(
            role="assistant", content="", state="accepted"
        )
        == "Response accepted; waiting for dispatch."
    )


# -- a refused reply row takes its checkpoint with it ---------------------------


@pytest.mark.asyncio
async def test_a_reply_refused_after_its_save_retires_its_checkpoint(
    tmp_path, databases, monkeypatch
) -> None:
    """The chat's binding moved during the save: the row and its owner both go.

    Without the retirement the tombstoned row's live checkpoint reopens as
    quarantined ownership and refuses every later send in the chat.
    """
    from tldw_chatbook.Chat.console_dispatch_repository import (
        ConsoleDispatchRepository,
    )

    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    persistence = console.store.persistence
    original = persistence.save_conversation_mixin_attempt
    session = console.store._sessions[console.session_id]

    def save_then_rebind(*args, **kwargs):
        saved = original(*args, **kwargs)
        session.conversation_binding_revision += 1  # the owner moved mid-save
        return saved

    monkeypatch.setattr(persistence, "save_conversation_mixin_attempt", save_then_rebind)

    result = await console.controller.regenerate_message(reply_id)

    assert result.visible_copy == NOT_SENT and not result.provider_started
    assert console.gateway.calls == 1  # only the first turn
    assert checkpoints(console.db) == []
    assert lock_files(console.db) == []
    assert (
        ConsoleDispatchRepository(console.db).reconcile_for_session(
            conversation_of(console)
        )
        is None
    )


@pytest.mark.asyncio
async def test_a_reply_whose_owner_cannot_be_published_is_refused_and_retired(
    tmp_path, databases
) -> None:
    """Another live owner holds the session: the saved row is refused, not kept."""
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, live = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    owner = console.store.dispatch_recovery_for_session(console.session_id)
    assert (await finish(console, task)).accepted
    # A stand-in live owner for another reply, with no checkpoint row behind it.
    console.store._dispatch_recoveries_by_session[console.session_id] = replace(
        owner,
        assistant_message_id="another-live-reply",
        in_flight=False,
        runtime_active=True,
        recovery_needed=False,
    )

    result = await console.controller.regenerate_message(live)

    assert result.visible_copy == NOT_SENT and not result.provider_started
    assert console.gateway.calls == 2  # the first turn and the first regenerate
    assert checkpoints(console.db) == []
    assert lock_files(console.db) == []  # the lock taken before the save is let go
    rows = console.db.get_messages_for_conversation(conversation_of(console), limit=50)
    assert not any(r["assistant_generation_state"] == "accepted" for r in rows)


@pytest.mark.asyncio
async def test_a_lock_never_outlives_its_reply_when_the_chat_closes_mid_stream(
    tmp_path, databases
) -> None:
    """AC#10: closing the tab drops the reply's owner without settling it.

    The stream's end releases every lock no live owner still holds, so the
    reply's file does not stay locked (and on disk) for the window's life.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    task, _new_reply = await start_hanging(
        console, lambda: console.controller.regenerate_message(reply_id)
    )
    assert len(lock_files(console.db)) == 1

    console.store.close_session(console.session_id)
    console.gateway.release.set()
    await asyncio.wait_for(task, 10)

    assert lock_files(console.db) == []


# -- rebase onto #3717 (2026-11-30): the exact-rebuild rule ---------------------


def change_the_request(console, monkeypatch, changed: str) -> None:
    """Make the action send something its saved rows do not hold.

    #3717's rule for a normal send (``send_reconstructability``): a Retry
    rebuilds from the saved rows, so prompt mix-ins, a bound skill and rows a
    per-send transform added (here world info) make it unrebuildable.
    """
    if changed == "mixins":
        from Tests.Chat.test_console_prompt_mixin_retry import select

        select(console, monkeypatch, session_id=console.session_id)
    elif changed == "skill":
        async def bind_a_skill(messages, _turn_context):
            return messages, None, (), ("an-example-skill",), ""

        monkeypatch.setattr(
            console.controller, "_apply_skill_substitution", bind_a_skill
        )
    else:
        async def add_world_info(messages, _session_id, _turn_context):
            return [*messages, {"role": "system", "content": "World info: rivers."}]

        monkeypatch.setattr(console.controller, "_apply_world_info", add_world_info)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["regenerate", "edit"])
@pytest.mark.parametrize("changed", ["mixins", "skill", "world_info"])
async def test_a_changed_request_reopens_with_discard_and_the_rebuild_reason(
    tmp_path, databases, monkeypatch, route, changed
) -> None:
    """A Regenerate or Edit & resend the action changed on its way is discard-only.

    Its checkpoint says so, the reopened card disables Retry with #3717's one
    reason and offers Discard, and a Retry press is refused with that same
    reason and no provider call. Before the rebase the checkpoint always said
    rebuildable: the card offered Retry and the Retry rebuilt a different
    request (or, for mix-ins, was refused only once pressed).
    """
    console = window(tmp_path, databases)
    user_id, reply_id = await first_turn(console)
    change_the_request(console, monkeypatch, changed)
    action = (
        (lambda: console.controller.regenerate_message(reply_id))
        if route == "regenerate"
        else (lambda: console.controller.edit_and_resend_message(user_id, "edited"))
    )
    task, stale = await start_hanging(console, action)
    [(_assistant, _state, _user, _origin, _rev, rebuild)] = checkpoints(console.db)
    assert json.loads(rebuild)["evidence_reconstructable"] is False
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)

    restored = await relaunch(db, conversation_of(console))
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)

    assert recovery is not None and recovery.assistant_message_id == stale
    assert actions(recovery) == [
        ("Retry anyway", False, CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON),
        ("Discard", True, ""),
    ]
    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)
    assert (retried.accepted, retried.visible_copy) == (
        False,
        CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    )
    assert restored.gateway.calls == 0

    discarded = await restored.controller.discard_dispatch_recovery(
        restored.session_id
    )
    assert discarded.accepted, discarded.visible_copy
    assert checkpoints(db) == [] and lock_files(db) == []


def rebuildable(sent: tuple, rebuilt: tuple, mixins: tuple = ()) -> bool:
    """Whether a Regenerate that sent ``sent`` is offered a Retry rebuilding ``rebuilt``."""
    from tldw_chatbook.Chat.console_pending_reply_checkpoint import (
        pending_reply_checkpoint,
    )
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleRequestRoute

    spec = pending_reply_checkpoint(
        SimpleNamespace(
            store=SimpleNamespace(session_is_ephemeral=lambda _session_id: False)
        ),
        owner_id="session-1",
        route=ConsoleRequestRoute.REGENERATE,
        prefill=None,
        prefill_from_one_shot=False,
        turn_context=SimpleNamespace(
            library_authority=SimpleNamespace(attempt_id="attempt-1"),
            resolved_destination=object(),
            prompt_mixins=SimpleNamespace(items=mixins),
        ),
        attempt_id="attempt-1",
        sent_messages=sent,
        rebuild_rows=lambda: rebuilt,
    )
    assert spec is not None
    return spec.reconstructability.evidence_reconstructable


def test_a_reply_with_mixins_is_never_rebuildable_even_when_its_rows_match() -> None:
    """The offer follows #3717's claim, which refuses a recorded mix-in attempt.

    Composing mix-ins normally changes the anchor row, so the row comparison
    already catches them; this pins the rule itself, so a mix-in that leaves
    the rows unchanged is not offered a Retry the claim would then refuse.
    """
    rows = ({"role": "user", "content": "question"},)

    assert rebuildable(rows, rows) is True
    assert rebuildable(rows, rows, mixins=("a-mixin",)) is False


def test_the_comparison_ignores_only_the_two_saved_ids() -> None:
    """The native message id decides which rows get thinking and continuation
    sidecars, so rows naming other messages are another request; the saved
    message and conversation ids never go out, so a different spelling of them
    is the same one.
    """
    from tldw_chatbook.Chat.console_chat_controller import NATIVE_MESSAGE_ID_KEY
    from tldw_chatbook.Chat.console_prepared_request import (
        PERSISTED_CONVERSATION_ID_KEY,
        PERSISTED_MESSAGE_ID_KEY,
    )

    def user_row(native: str, persisted: str) -> tuple:
        return (
            {
                "role": "user",
                "content": "question",
                NATIVE_MESSAGE_ID_KEY: native,
                PERSISTED_MESSAGE_ID_KEY: persisted,
                PERSISTED_CONVERSATION_ID_KEY: f"conversation-{persisted}",
            },
        )

    assert rebuildable(user_row("u-1", "p-1"), user_row("u-1", "p-2")) is True
    assert rebuildable(user_row("u-1", "p-1"), user_row("u-2", "p-1")) is False


# -- delta review of the #3717 composition (2026-11-30) --------------------------


async def crash_and_reopen(console, tmp_path, databases, action):
    """Run ``action`` to its provider call, crash, relaunch; return the window."""
    task, stale = await start_hanging(console, action)
    [(_a, _s, _u, _o, _r, rebuild)] = checkpoints(console.db)
    db = crash_copy(console, tmp_path, "crashed", databases)
    await finish(console, task)
    restored = await relaunch(db, conversation_of(console))
    return restored, stale, json.loads(rebuild)


@pytest.mark.asyncio
async def test_an_edit_in_a_greeted_chat_reopens_discard_only(tmp_path, databases) -> None:
    """Edit & resend builds its own system rows, without the chat's greeting note.

    A Retry rebuilds from the chat's history, which says the assistant already
    opened the chat, so it would send a different request. Red when the
    checkpoint compared the action's request with the action's own saved rows:
    Retry was offered and sent the extra system row.
    """
    console = window(tmp_path, databases)
    console.store.append_message(
        console.session_id, role=ASSISTANT, content="Greetings, traveler.", persist=True
    )
    result = await console.controller.submit_draft("first question")
    assert result.accepted, result.visible_copy
    user_id = next(r.id for r in _path(console) if r.role is USER)

    restored, _stale, flags = await crash_and_reopen(
        console,
        tmp_path,
        databases,
        lambda: console.controller.edit_and_resend_message(user_id, "edited"),
    )

    assert flags["evidence_reconstructable"] is False
    recovery = restored.store.dispatch_recovery_for_presentation(restored.session_id)
    assert actions(recovery) == [
        ("Retry anyway", False, CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON),
        ("Discard", True, ""),
    ]
    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)
    assert (retried.accepted, retried.visible_copy) == (
        False,
        CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    )
    assert restored.gateway.calls == 0


@pytest.mark.asyncio
async def test_a_regenerate_in_a_greeted_chat_still_retries_exactly(
    tmp_path, databases
) -> None:
    """A Regenerate reads the same history a Retry rebuilds, greeting included."""
    console = window(tmp_path, databases)
    console.store.append_message(
        console.session_id, role=ASSISTANT, content="Greetings, traveler.", persist=True
    )
    result = await console.controller.submit_draft("first question")
    assert result.accepted, result.visible_copy
    reply_id = _path(console)[-1].id

    restored, _stale, flags = await crash_and_reopen(
        console,
        tmp_path,
        databases,
        lambda: console.controller.regenerate_message(reply_id),
    )

    assert flags["evidence_reconstructable"] is True
    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)
    assert retried.accepted, retried.visible_copy
    assert restored.gateway.seen[-1] == console.gateway.seen[-1]


@pytest.mark.asyncio
async def test_a_regenerate_of_a_continued_reply_reopens_discard_only(
    tmp_path, databases
) -> None:
    """Regenerating a reply whose previous row is an assistant row.

    The action adds a synthetic "continue" instruction that the chat's history
    does not hold, so a Retry would send an assistant-last request instead. Red
    when the comparison's two sides both carried that synthetic row.
    """
    console = window(tmp_path, databases)
    _user_id, reply_id = await first_turn(console)
    continued = await console.controller.continue_from_message(reply_id)
    assert continued.accepted, continued.visible_copy
    last = _path(console)[-1]
    assert last.role is ASSISTANT and last.id != reply_id

    restored, _stale, flags = await crash_and_reopen(
        console,
        tmp_path,
        databases,
        lambda: console.controller.regenerate_message(last.id),
    )

    assert flags["evidence_reconstructable"] is False
    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)
    assert (retried.accepted, retried.visible_copy) == (
        False,
        CONSOLE_DISPATCH_UNRECONSTRUCTABLE_REASON,
    )
    assert restored.gateway.calls == 0


def automatic_library(console, queries: list[str]) -> None:
    """Give ``console`` an Automatic Library policy and a search that records queries."""
    from Tests.Chat.test_console_automatic_library_preparation import _row
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyCandidate,
    )

    async def search(query, *_args, **_kwargs):
        queries.append(query)
        note_id = console.db.add_note(title="Colors", content="EVIDENCE-TEXT")
        return {"runtime_backend": "local", "results": [_row("EVIDENCE-TEXT", note_id)]}

    bind_app(
        console.controller,
        SimpleNamespace(
            chachanotes_db=console.db,
            library_rag_search_service=SimpleNamespace(search=search),
        ),
    )
    console.store.stage_session_library_policy(
        console.session_id,
        ConsoleLibraryPolicyCandidate(
            auto_retrieve=ConsoleAutoRetrieve.AUTOMATIC,
            assistant_access=ConsoleAssistantLibraryAccess.BLOCKED,
        ),
    )


def with_library(restored, queries: list[str]) -> None:
    """The relaunched window's search records into the same ``queries``."""
    from Tests.Chat.test_console_automatic_library_preparation import _row

    async def search(query, *_args, **_kwargs):
        queries.append(query)
        note_id = restored.db.add_note(title="Colors", content="EVIDENCE-TEXT")
        return {"runtime_backend": "local", "results": [_row("EVIDENCE-TEXT", note_id)]}

    bind_app(
        restored.controller,
        SimpleNamespace(
            chachanotes_db=restored.db,
            library_rag_search_service=SimpleNamespace(search=search),
        ),
    )


@pytest.mark.asyncio
async def test_a_recovered_regenerate_in_an_automatic_chat_resends_exactly(
    tmp_path, databases
) -> None:
    """Owner decision 2026-11-30, "Send it exactly".

    The Regenerate searched no Library, so its Retry does not either: no
    second query, no evidence, the same request. Red before: the Retry ran a
    search the action never ran and sent the evidence it found.
    """
    queries: list[str] = []
    console = window(tmp_path, databases)
    automatic_library(console, queries)
    _user_id, reply_id = await first_turn(console)
    assert queries == ["first question"]  # the send itself searched

    restored, _stale, _flags = await crash_and_reopen(
        console,
        tmp_path,
        databases,
        lambda: console.controller.regenerate_message(reply_id),
    )
    assert queries == ["first question"]  # the Regenerate did not
    with_library(restored, queries)

    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)

    assert retried.accepted, retried.visible_copy
    assert queries == ["first question"]
    assert restored.gateway.seen[-1] == console.gateway.seen[-1]
    assert "EVIDENCE-TEXT" not in json.dumps(restored.gateway.seen[-1])


@pytest.mark.asyncio
async def test_a_recovered_send_in_an_automatic_chat_still_searches_again(
    tmp_path, databases
) -> None:
    """A normal send's Retry keeps #3717's rule: it searched, so it searches again."""
    queries: list[str] = []
    console = window(tmp_path, databases)
    automatic_library(console, queries)
    await first_turn(console)

    restored, _stale, _flags = await crash_and_reopen(
        console,
        tmp_path,
        databases,
        lambda: console.controller.submit_draft("second question"),
    )
    assert queries == ["first question", "second question"]
    with_library(restored, queries)

    retried = await restored.controller.retry_dispatch_recovery(restored.session_id)

    assert retried.accepted, retried.visible_copy
    assert queries == ["first question", "second question", "second question"]
    assert "EVIDENCE-TEXT" in json.dumps(restored.gateway.seen[-1])


# -- N2: the rebuild read runs only when it can decide the offer ---------------


def count_rebuild_reads(monkeypatch) -> dict[str, int]:
    """Count the checkpoints ``PendingReply`` builds and the rebuild reads it makes."""
    from tldw_chatbook.Chat import console_pending_reply_checkpoint as module

    counts = {"checkpoints": 0, "reads": 0}
    build, read = module.pending_reply_checkpoint, module._retry_rebuild_rows

    def counted_build(*args, **kwargs):
        counts["checkpoints"] += 1
        return build(*args, **kwargs)

    def counted_read(*args, **kwargs):
        counts["reads"] += 1
        return read(*args, **kwargs)

    monkeypatch.setattr(module, "pending_reply_checkpoint", counted_build)
    monkeypatch.setattr(module, "_retry_rebuild_rows", counted_read)
    return counts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["plain", "continue", "prefill", "mixins", "skill", "temporary"]
)
async def test_the_rebuild_read_runs_only_when_it_can_decide_the_offer(
    tmp_path, databases, monkeypatch, case
) -> None:
    """The read serializes the whole history, images included, on the event loop.

    A Continue, a pinned prefill, prompt mix-ins and a bound skill are never
    rebuildable, and a temporary chat saves no checkpoint, so none of them
    reads it. A plain Regenerate does, once, and stays rebuildable. Red before:
    every pending reply read it before anything else was checked.
    """
    console = window(tmp_path, databases)
    session_id = console.session_id
    if case == "temporary":
        session_id = console.store.create_session(session_id="temp", ephemeral=True).id
        sent = await console.controller.submit_draft("question", session_id=session_id)
        assert sent.accepted, sent.visible_copy
        reply_id = sent.assistant_message_id
    else:
        _user_id, reply_id = await first_turn(console)
    if case == "prefill":
        # This window's chat has no settings snapshot to pin one in.
        monkeypatch.setattr(
            console.controller, "_pinned_prefill_for_session", lambda _id: "Sure:"
        )
    elif case in {"mixins", "skill"}:
        change_the_request(console, monkeypatch, case)
    counts = count_rebuild_reads(monkeypatch)

    result = await (
        console.controller.continue_from_message(reply_id)
        if case == "continue"
        else console.controller.regenerate_message(reply_id)
    )

    assert result.accepted, result.visible_copy
    assert counts == {"checkpoints": 1, "reads": 1 if case == "plain" else 0}
