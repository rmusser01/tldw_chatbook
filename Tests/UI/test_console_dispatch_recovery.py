from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widgets import Static

import tldw_chatbook.Chat.console_chat_models as recovery_models
from tldw_chatbook.Chat.console_chat_models import ConsoleControllerActivity
from tldw_chatbook.Chat.console_prompt_queue import PromptQueueSnapshot
from tldw_chatbook.UI.Console_Modules.prompt_queue import (
    derive_prompt_queue_presentation,
)


@pytest.fixture(autouse=True)
def _disable_model_catalog_refresh():
    """These pure projection/widget tests never start the full application."""
    yield


def _model_symbols():
    required = (
        "ConsoleDispatchRecoveryAction",
        "ConsoleDispatchRecoveryActionId",
        "ConsoleDispatchRecoveryKind",
        "ConsoleDispatchRecoveryState",
    )
    missing = [name for name in required if not hasattr(recovery_models, name)]
    assert not missing, f"dispatch recovery model is missing: {', '.join(missing)}"
    return tuple(getattr(recovery_models, name) for name in required)


def _ui_module():
    try:
        module = importlib.import_module(
            "tldw_chatbook.UI.Console_Modules.dispatch_recovery"
        )
    except ModuleNotFoundError:
        pytest.fail("Textual dispatch recovery projection is missing", pytrace=False)
    required = (
        "ConsoleDispatchRecoveryRegion",
        "derive_dispatch_recovery_presentation",
    )
    missing = [name for name in required if not hasattr(module, name)]
    assert not missing, f"dispatch recovery UI is missing: {', '.join(missing)}"
    return module


def _state(*, started: bool = False, in_flight: bool = False, remote: bool = False):
    action_type, action_id, kind, state_type = _model_symbols()
    if remote:
        return state_type(
            kind=(kind.REMOTE_DISPATCH_STARTED if started else kind.REMOTE_ACCEPTED),
            assistant_message_id="assistant-1",
            conversation_id="conversation-1",
            # TASK-33621.30: a checkpoint-free owner names no device.
            visible_copy=(
                "Response delivery status is unknown; it may have reached the "
                "provider. Send a new message to continue."
                if started
                else "Response was accepted but its delivery wasn't confirmed. "
                "Send a new message to continue."
            ),
            actions=(),
        )
    actions = (
        action_type(
            action_id=(action_id.RETRY_ANYWAY if started else action_id.RETRY_RESPONSE),
            label="Retry anyway" if started else "Retry response",
            enabled=not in_flight,
            disabled_reason="Recovery action is already in progress."
            if in_flight
            else "",
        ),
        action_type(
            action_id=action_id.DISCARD,
            label="Discard",
            enabled=not in_flight,
            disabled_reason="Recovery action is already in progress."
            if in_flight
            else "",
        ),
    )
    return state_type(
        kind=kind.DISPATCH_STARTED if started else kind.ACCEPTED,
        assistant_message_id="assistant-1",
        conversation_id="conversation-1",
        visible_copy=(
            "Response delivery status is unknown."
            if started
            else "Response accepted; waiting for dispatch."
        ),
        warning=(
            "Retry anyway may send a duplicate request because delivery status "
            "is unknown."
            if started
            else ""
        ),
        actions=actions,
        in_flight=in_flight,
    )


def test_presentation_projects_model_owned_accepted_labels_literally() -> None:
    module = _ui_module()

    presentation = module.derive_dispatch_recovery_presentation(_state())

    assert presentation.visible is True
    assert presentation.visible_copy == "Response accepted; waiting for dispatch."
    assert presentation.warning == ""
    assert presentation.markup is False
    assert [
        (action.action_id, action.label, action.enabled, action.disabled_reason)
        for action in presentation.actions
    ] == [
        ("retry_response", "Retry response", True, ""),
        ("discard", "Discard", True, ""),
    ]


def test_dispatch_started_projects_literal_duplicate_warning() -> None:
    module = _ui_module()

    presentation = module.derive_dispatch_recovery_presentation(_state(started=True))

    assert presentation.visible_copy == "Response delivery status is unknown."
    assert presentation.warning == (
        "Retry anyway may send a duplicate request because delivery status is unknown."
    )
    assert [action.label for action in presentation.actions] == [
        "Retry anyway",
        "Discard",
    ]


@pytest.mark.parametrize("started", [False, True])
def test_in_flight_state_disables_repeated_actions_idempotently(started: bool) -> None:
    module = _ui_module()
    state = _state(started=started, in_flight=True)

    first = module.derive_dispatch_recovery_presentation(state)
    second = module.derive_dispatch_recovery_presentation(state)

    assert first == second
    assert all(action.enabled is False for action in first.actions)
    assert {action.disabled_reason for action in first.actions} == {
        "Recovery action is already in progress."
    }
    # TASK-33621.6 AC#4: the claimed action is visibly running.
    assert first.warning == module.DISPATCH_RECOVERY_BUSY_COPY


@pytest.mark.parametrize("started", [False, True])
def test_remote_or_imported_recovery_is_visible_but_has_no_source_action(
    started: bool,
) -> None:
    module = _ui_module()

    presentation = module.derive_dispatch_recovery_presentation(
        _state(started=started, remote=True)
    )

    assert presentation.visible is True
    assert presentation.actions == ()
    assert presentation.markup is False


def test_widget_constructs_dynamic_copy_with_markup_disabled() -> None:
    module = _ui_module()
    region = module.ConsoleDispatchRecoveryRegion(_state(started=True))

    children = list(region.compose())
    dynamic = [child for child in children if isinstance(child, Static)]

    assert len(dynamic) == 2
    assert all(item._render_markup is False for item in dynamic)
    assert str(dynamic[0].render()) == "Response delivery status is unknown."
    assert str(dynamic[1].render()) == (
        "Retry anyway may send a duplicate request because delivery status is unknown."
    )


@pytest.mark.asyncio
async def test_inactive_recovery_preserves_children_across_session_change() -> None:
    region = _ui_module().ConsoleDispatchRecoveryRegion(session_id="first")

    class RecoveryApp(App[None]):
        def compose(self):
            yield region

    async with RecoveryApp().run_test() as pilot:
        copy = region.query_one("#console-dispatch-recovery-copy", Static)
        assert region.sync_recovery("second", None)
        await pilot.pause()
        assert region._session_id == "second"
        assert not region.has_class("-visible")
        assert region.query_one("#console-dispatch-recovery-copy", Static) is copy

        assert region.sync_recovery("second", _state(remote=True))
        await pilot.pause()
        assert region.has_class("-visible")
        remote_copy = str(
            region.query_one("#console-dispatch-recovery-copy", Static).renderable
        )
        assert remote_copy == _state(remote=True).visible_copy
        assert "device" not in remote_copy.lower()

        assert region.sync_recovery("third", None)
        await pilot.pause()
        assert not region.has_class("-visible")
        final_copy = region.query_one("#console-dispatch-recovery-copy", Static)
        assert str(final_copy.renderable) == ""


def _empty_queue_snapshot() -> PromptQueueSnapshot:
    return PromptQueueSnapshot(
        session_id="session-1",
        revision=0,
        entries=(),
        waiting_count=0,
        claimed_count=0,
        total_count=0,
        mode=SimpleNamespace(value="paused"),
        pause_reason=None,
        reservation=SimpleNamespace(value="released"),
        expected_context_epoch=0,
        closing=False,
    )


def _activity() -> ConsoleControllerActivity:
    return ConsoleControllerActivity(
        session_id="session-1",
        occupies_slot=False,
        preparing_before_acceptance=False,
        accepted_live_turn=True,
        needs_approval=False,
        queued_count=0,
        queue_paused=True,
        terminal_notification_eligible=False,
    )


def test_queue_presentation_cannot_offer_resume_while_dispatch_recovery_blocks() -> (
    None
):
    """The shelf keeps its own queue vocabulary while a response recovery blocks it.

    The recovery's actions live only on the #console-dispatch-recovery card.
    TASK-33625.5 removed the shelf's copy of them, which production never
    reached, so this pins the input production passes:
    ``presentation_for``'s ``dispatch_recovery_blocked``.
    """

    presentation = derive_prompt_queue_presentation(
        _empty_queue_snapshot(),
        _activity(),
        dispatch_recovery_blocked=True,
    )

    assert presentation.state_label == "Paused for response recovery"
    assert presentation.pause_label == "Resume"
    assert presentation.pause_enabled is False
    assert presentation.primary_action == "toggle-pause"


def test_unreconstructable_reason_is_model_owned_and_markup_neutral() -> None:
    action_type, action_id, kind, state_type = _model_symbols()
    reason = (
        "Retry is unavailable because the original request cannot be rebuilt exactly. "
        "Discard, then Resend the message."
    )
    state = state_type(
        kind=kind.ACCEPTED,
        assistant_message_id="assistant-1",
        conversation_id="conversation-1",
        visible_copy="Response accepted; waiting for dispatch.",
        actions=(
            action_type(
                action_id=action_id.RETRY_RESPONSE,
                label="Retry response",
                enabled=False,
                disabled_reason=reason,
            ),
            action_type(
                action_id=action_id.DISCARD,
                label="Discard",
                enabled=True,
            ),
        ),
    )

    presentation = _ui_module().derive_dispatch_recovery_presentation(state)

    assert presentation.actions[0].disabled_reason == reason
    assert presentation.markup is False


@pytest.mark.asyncio
async def test_retry_anyway_is_busy_at_once_until_its_outcome_arrives() -> None:
    """TASK-33621.6 AC#4: the row stayed byte-identical for 4.2 s.

    Pressing Retry anyway now disables both buttons and says it is retrying
    before the controller has claimed the owner; finishing restores them.
    """
    from textual.app import App
    from textual.widgets import Button

    module = _ui_module()
    intents: list[tuple] = []

    class _Host(App):
        def compose(self):
            yield module.ConsoleDispatchRecoveryRegion(
                _state(started=True),
                session_id="session-1",
                on_action=lambda *intent: intents.append(intent),
            )

    host = _Host()
    async with host.run_test(size=(100, 12)) as pilot:
        region = host.query_one(module.ConsoleDispatchRecoveryRegion)
        retry = region.query_one("#console-dispatch-recovery-retry_anyway", Button)
        discard = region.query_one("#console-dispatch-recovery-discard", Button)
        warning = region.query_one("#console-dispatch-recovery-warning", Static)
        assert not retry.disabled and not discard.disabled

        retry.press()
        await pilot.pause()

        assert [intent[2] for intent in intents] == ["retry_anyway"]
        assert retry.disabled and discard.disabled
        assert str(warning.render()) == (
            "Retrying… actions are disabled until it finishes."
        )

        intents[0][3]()  # the outcome arrived
        await pilot.pause()
        assert not retry.disabled and not discard.disabled
        assert str(warning.render()) == (
            "Retry anyway may send a duplicate request because delivery status is unknown."
        )


@pytest.mark.asyncio
async def test_a_new_equal_snapshot_releases_the_busy_state_it_drops() -> None:
    """Review follow-up: a sync with an unchanged presentation dropped the
    pending intent but left 'Discarding…' and both buttons disabled, and the
    stale completion could no longer restore them."""
    from textual.app import App
    from textual.widgets import Button

    module = _ui_module()
    intents: list[tuple] = []

    class _Host(App):
        def compose(self):
            yield module.ConsoleDispatchRecoveryRegion(
                _state(started=True),
                session_id="session-1",
                on_action=lambda *intent: intents.append(intent),
            )

    host = _Host()
    async with host.run_test(size=(100, 12)) as pilot:
        region = host.query_one(module.ConsoleDispatchRecoveryRegion)
        retry = region.query_one("#console-dispatch-recovery-retry_anyway", Button)
        discard = region.query_one("#console-dispatch-recovery-discard", Button)
        warning = region.query_one("#console-dispatch-recovery-warning", Static)

        discard.press()
        await pilot.pause()
        assert str(warning.render()) == "Discarding…"

        assert region.sync_recovery("session-1", _state(started=True)) is False
        intents[0][3]()  # the stale completion is ignored
        await pilot.pause()

        assert not retry.disabled and not discard.disabled
        assert str(warning.render()) == (
            "Retry anyway may send a duplicate request because delivery status is unknown."
        )


@pytest.mark.asyncio
async def test_dispatch_recovery_region_clamps_height_and_uses_compact_buttons() -> None:
    """ADR-376 (F-02): recovery card clamps to max-height 3 with 1-row compact buttons."""
    from textual.containers import Horizontal
    from textual.widgets import Button

    from Tests.UI.consolidated_css import ConsolidatedCSSApp

    module = _ui_module()

    class _Host(ConsolidatedCSSApp):
        def compose(self):
            yield module.ConsoleDispatchRecoveryRegion(
                _state(started=True),
                session_id="session-1",
            )

    host = _Host()
    async with host.run_test(size=(80, 24)) as pilot:
        region = host.query_one(module.ConsoleDispatchRecoveryRegion)
        actions = region.query_one("#console-dispatch-recovery-actions", Horizontal)
        buttons = list(actions.query(Button))
        await pilot.pause()

        assert region.region.height <= 3, region.region
        assert actions.region.height == 1, actions.region
        assert len(buttons) == 2
        for btn in buttons:
            assert btn.region.height == 1, btn.region
            assert btn.styles.min_width.value == 10, btn.styles.min_width
