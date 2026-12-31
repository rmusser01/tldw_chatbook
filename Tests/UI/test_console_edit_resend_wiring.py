"""Screen wiring for Console branching Phase B Task 3.

After Task 1 widened the edit modal to return ``ConsoleEditResult`` instead
of a bare string, ``_apply_edit`` still called ``store.update_message_content``
with the whole dataclass -- breaking in-place Save (regression covered by
``Tests/UI/test_console_native_chat_flow_messages.py::
test_console_selected_message_edit_action_opens_modal_and_saves_content``).
This file pins the branch this task adds: ``resend=False`` keeps routing to
``store.update_message_content`` (restored), ``resend=True`` routes to the
NEW ``controller.edit_and_resend_message`` path via a ``console-run`` worker,
gated by the same ``run_state.is_send_allowed`` check as retry/regenerate/
continue -- and the modal is only offered ``can_resend=True`` for a USER
message (the only role ``edit_and_resend_message`` accepts).
"""

from unittest.mock import AsyncMock

import pytest
from textual.widgets import TextArea

from Tests.UI.app_factory import attach_chachanotes_db
from Tests.UI.test_console_native_chat_flow import (
    _choose_message_more_action,
    _select_llamacpp_console,
    _select_when_ingested,
    _wait_for_modal,
    _wait_for_selector,
    _wait_until,
)
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)

from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError
from tldw_chatbook.Widgets.Console import ConsoleTranscript


# The ConsoleHarness tests build the full app, whose config participants refuse
# a per-test profile sandbox (raw_source_selection_changed), as in the native
# chat flow suite.
pytestmark = pytest.mark.bootstrap_profile

CONSOLE_RUN_ALREADY_RUNNING_COPY = "A run is already running in this tab."


async def _open_edit_modal(console, pilot, message_id: str):
    """Select ``message_id`` and click its Edit action; return the pushed modal.

    A freshly mounted Console replays its first syncs about 0.2 s later
    (TASK-38696), so the transcript may not hold a just-appended message yet,
    and ``select_message`` ignores an id it has not ingested: the Edit action
    never mounted (TASK-47790). Select once it is ingested, as the native chat
    flow suite does, and wait for the modal on the top screen.
    """
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    await _select_when_ingested(pilot, transcript, message_id)
    await console._sync_native_console_chat_ui()
    await _wait_for_selector(
        console, pilot, f"#console-message-action-edit-{message_id}"
    )
    await pilot.click(f"#console-message-action-edit-{message_id}")
    return await _wait_for_modal(console.app, pilot, "#console-edit-message-modal")


async def _cancel_edit_modal(console, pilot) -> None:
    """Cancel the open edit modal and wait until the Console is on top again."""
    await pilot.click("#console-edit-message-cancel")
    await _wait_until(
        pilot,
        lambda: console.app.screen_stack[-1] is console,
        lambda: f"the edit modal stayed open: {console.app.screen_stack[-1]!r}",
    )


@pytest.mark.asyncio
async def test_edit_modal_offers_resend_only_for_user_message():
    """A USER message's edit modal shows the resend button; an ASSISTANT
    message's does not -- ``edit_and_resend_message`` only accepts USER rows."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        user_message = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="hi"
        )
        assistant_message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="hello"
        )
        await console._sync_native_console_chat_ui()

        user_modal = await _open_edit_modal(console, pilot, user_message.id)
        assert user_modal.query("#console-edit-message-resend")
        await _cancel_edit_modal(console, pilot)

        assistant_modal = await _open_edit_modal(console, pilot, assistant_message.id)
        assert not assistant_modal.query("#console-edit-message-resend")
        await _cancel_edit_modal(console, pilot)


@pytest.mark.asyncio
async def test_edit_save_still_routes_to_update_message_content_in_place():
    """``resend=False`` (Save) must still land through the ORIGINAL in-place
    path, not the new resend worker -- this is the transitional-break fix."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="original"
        )
        await console._sync_native_console_chat_ui()

        controller = console._ensure_console_chat_controller()
        spy_resend = AsyncMock()
        controller.edit_and_resend_message = spy_resend

        edit_modal = await _open_edit_modal(console, pilot, message.id)
        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        editor.text = "edited in place"
        await pilot.click("#console-edit-message-save")
        await _wait_until(
            pilot,
            lambda: store.get_message(message.id).content == "edited in place",
            lambda: f"the save never landed: {store.get_message(message.id).content!r}",
        )

    assert store.get_message(message.id).content == "edited in place"
    assert console._last_console_action.action_id == "edit"
    spy_resend.assert_not_awaited()


def _write_refused(**_kwargs):
    return False


def _write_conflict(**_kwargs):
    raise ConflictError("changed elsewhere")


async def _save_an_edit(role, *, ephemeral, write=None):
    """Edit one message through the mounted modal; return its text and the notices."""
    app = _build_test_app()
    attach_chachanotes_db(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        assert store.persistence is not None
        session = store.create_session(title="t", ephemeral=ephemeral)
        message = store.append_message(
            session.id, role=role, content="original", persist=True
        )
        assert (message.persisted_message_id is None) is ephemeral
        await console._sync_native_console_chat_ui()
        if write is not None:
            store.persistence.update_message_content = write
        notices: list[str] = []
        app.notify = lambda text, **_kwargs: notices.append(str(text))

        edit_modal = await _open_edit_modal(console, pilot, message.id)
        edit_modal.query_one("#console-edit-message-body", TextArea).text = "edited"
        await pilot.click("#console-edit-message-save")
        await _wait_until(
            pilot,
            lambda: any("dit" in notice for notice in notices),
            lambda: f"the save said nothing: {notices!r}",
        )
        return store.get_message(message.id).content, notices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role", [ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT]
)
async def test_edit_save_keeps_the_text_in_a_temporary_chat(role):
    """TASK-75683: with a database attached the edit was dropped, yet confirmed."""
    content, notices = await _save_an_edit(role, ephemeral=True)

    assert content == "edited"
    assert "Edited message." in notices


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [_write_refused, _write_conflict])
async def test_edit_save_never_confirms_an_edit_the_database_refused(write):
    content, notices = await _save_an_edit(
        ConsoleMessageRole.ASSISTANT, ephemeral=False, write=write
    )

    assert content == "original"
    assert "Edited message." not in notices
    assert "Could not save the edit. The message is unchanged." in notices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write", "notice"),
    [
        (_write_refused, "Could not save the rating."),
        (_write_conflict, "Could not save the rating."),
        (None, "This chat is being saved. Try again in a moment."),
    ],
    ids=["refused", "conflict", "being-saved"],
)
async def test_a_rating_that_was_not_kept_is_never_confirmed(write, notice):
    app = _build_test_app()
    attach_chachanotes_db(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.create_session(title="t", ephemeral=write is None)
        message = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="a", persist=True
        )
        await console._sync_native_console_chat_ui()
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        await _select_when_ingested(pilot, transcript, message.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(
            console, pilot, f"#console-message-action-more-{message.id}"
        )
        if write is None:
            assert store._reserve_ephemeral_promotion(store._sessions[session.id])
        else:
            store.persistence.update_message_content = write
        notices: list[str] = []
        app.notify = lambda text, **_kwargs: notices.append(str(text))

        await _choose_message_more_action(console, pilot, message.id, "feedback-up")
        await _wait_until(pilot, lambda: notices, lambda: "the rating said nothing")

    assert notices == [notice]
    assert store.get_message(message.id).feedback is None


@pytest.mark.asyncio
async def test_edit_and_resend_dispatches_controller_edit_and_resend_message():
    """``resend=True`` (Edit & resend) routes to
    ``controller.edit_and_resend_message`` via a ``console-run`` worker,
    leaving the original message untouched (the controller forks a branch)."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        # Edit & resend, like every replay, refuses while the provider needs
        # setup (ee39f00e3c); a local llama.cpp target needs no key.
        await _select_llamacpp_console(console)
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="original"
        )
        await console._sync_native_console_chat_ui()

        controller = console._ensure_console_chat_controller()
        spy_resend = AsyncMock(
            return_value=ConsoleSubmitResult(
                accepted=True, should_clear_draft=True, visible_copy=""
            )
        )
        controller.edit_and_resend_message = spy_resend

        edit_modal = await _open_edit_modal(console, pilot, message.id)
        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        editor.text = "edited and resent"
        await pilot.click("#console-edit-message-resend")
        await _wait_until(
            pilot,
            lambda: spy_resend.await_count > 0,
            lambda: "Edit & resend never reached the controller",
        )

    spy_resend.assert_awaited_once_with(message.id, "edited and resent")
    # The in-place path must NOT have fired -- the original node is untouched.
    assert store.get_message(message.id).content == "original"


@pytest.mark.asyncio
async def test_open_edit_modal_notifies_and_returns_on_stale_message_id():
    """Qodo PR #811 finding 3: ``_open_console_message_edit_modal`` calls
    ``store.get_message(message_id)`` (added for ``can_resend``) to decide
    whether to offer resend. A stale/removed id must not raise -- it should
    notify with the same copy the in-place-save ``KeyError`` path already
    uses (below, in this same function) and return without pushing a
    modal."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="original"
        )
        stale_id = message.id
        store.delete_message(stale_id)

        notices: list[tuple[str, str]] = []
        app.notify = lambda message_text, **kwargs: notices.append(
            (str(message_text), kwargs.get("severity", ""))
        )

        screens_before = len(host.screen_stack)
        # Must not raise despite the id no longer existing in the store.
        await console._open_console_message_edit_modal(
            message_id=stale_id, content="original"
        )
        await pilot.pause()

        assert len(host.screen_stack) == screens_before
        assert not host.screen_stack[-1].query("#console-edit-message-modal")
        assert (
            "Console message action target no longer exists.",
            "error",
        ) in notices


@pytest.mark.asyncio
async def test_edit_and_resend_blocked_while_a_run_is_already_active():
    """Mirrors retry/regenerate/continue's mid-run gate (TASK-232): a
    ``console-run`` worker must never be spawned while one is already
    streaming -- it would cancel the in-flight run at creation time, before
    the controller's own rejection can run."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        message = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="original"
        )
        await console._sync_native_console_chat_ui()

        controller = console._ensure_console_chat_controller()
        spy_resend = AsyncMock()
        controller.edit_and_resend_message = spy_resend
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
        )

        notices: list[str] = []
        app.notify = lambda message_text, **kwargs: notices.append(str(message_text))

        edit_modal = await _open_edit_modal(console, pilot, message.id)
        editor = edit_modal.query_one("#console-edit-message-body", TextArea)
        editor.text = "edited and resent"
        await pilot.click("#console-edit-message-resend")
        await _wait_until(
            pilot,
            lambda: any(CONSOLE_RUN_ALREADY_RUNNING_COPY in note for note in notices),
            lambda: f"no already-running notice: {notices!r}",
        )

    spy_resend.assert_not_awaited()
    assert any(CONSOLE_RUN_ALREADY_RUNNING_COPY in note for note in notices)
