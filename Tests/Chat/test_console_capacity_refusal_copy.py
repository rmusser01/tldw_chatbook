"""TASK-34100.5 AC#3 (entry-exit-handoff-03): a pre-dispatch capacity refusal.

The live first send after setup read: 'This request cannot fit the selected
model. Response reservation and safety margin leave no model input capacity.
Summarizing older turns cannot make enough room. Repair the model limit,
reduce mandatory context or the response maximum, or allow older turns to be
omitted.' -- internal terms, no model named, no way to fix it, under a
'Response accepted; waiting for dispatch' panel whose Retry could only be
refused again.

TASK-34350 (merged to dev first, owner ruling 2026-10-03) now owns the copy
and refuses a composer send before it is committed: the alert names the
model, what fills the window and the setting that changes it, and says when
the window is assumed and where to set the real one. These tests pin that
outcome for AC#3, and pin AC#3's own half for a turn the context preflight
refuses AFTER it was accepted (a send that skips the pre-commit check): the
card reads 'Not sent', and Retry is refused for every caller.

Real controller, real store and real ChaChaNotes persistence; only the
network is faked (the harness of ``test_console_compaction_live_session``).
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from Tests.Chat.test_console_compaction_live_session import (
    _LiveProviderGateway,
    _close_live_databases,  # noqa: F401 - autouse fixture
    _live_controller,
    _system_rows,
)
from Tests.Chat.test_console_trace_action_calls import close_idle_handles  # noqa: F401 - fixture
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_context_budget_copy import MODEL_WINDOW_SETTING
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextCarryForwardMode,
    ContextCompactionMode,
)

pytestmark = pytest.mark.bootstrap_profile

_UNKNOWN_MODEL = "brand-new-model-x"
#: The context policy's internal reasons, which must never reach the user.
_POLICY_JARGON = (
    "Response reservation and safety margin leave no model input capacity",
    "Mandatory request material",
    "Repair the model limit",
    "cannot fit the selected model",
)


#: TASK-34100.2 AC#1 (rewritten on purpose): an assumed window now caps the
#: reply reservation (min(max_tokens, window // 4)), so a 4,096-token
#: reservation no longer leaves the assumed 4,096-token window without input
#: capacity -- the shipped OpenAI-default failure these tests reproduced is
#: gone. A message that outgrows what the capped reservation leaves is still
#: refused before dispatch, with the same copy and recovery under test here.
_OVERFLOWING_DRAFT = "hello there " * 3000


class _UnknownWindowGateway(_LiveProviderGateway):
    """The selected model has no catalog window: the provider fallback (4,096
    tokens, unverified) applies, with a 4,096-token reply maximum (capped for
    the assumed window, TASK-34100.2 AC#1); ``_OVERFLOWING_DRAFT`` fills
    what is left."""

    async def resolve_for_send(self, selection):
        resolution = await super().resolve_for_send(selection)
        return replace(resolution, model=_UNKNOWN_MODEL, max_tokens=4096)

    def prepare_chat_request(self, resolution, messages, **kwargs):
        return self._real.prepare_chat_request(resolution, messages, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", (ContextCompactionMode.ASK, ContextCompactionMode.AUTOMATIC))
@pytest.mark.parametrize("ephemeral", (False, True), ids=("durable", "temporary"))
async def test_buddy_overflow_gets_the_composer_reason_before_commit(tmp_path, monkeypatch, mode, ephemeral):
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Utils import token_counter

    monkeypatch.setitem(token_counter.PROVIDER_CONTEXT_WINDOWS, "openai", 4096)
    _db, store, controller, gateway = _live_controller(
        tmp_path, gateway=_UnknownWindowGateway(),
        overrides=ConsoleContextPolicyOverrides(compaction_mode=mode),
    )
    session_id = "session-1"
    if ephemeral:
        session_id = store.create_session(ephemeral=True).id
        store.set_session_context_policy_overrides(
            session_id, ConsoleContextPolicyOverrides(compaction_mode=mode)
        )
    composer = await controller.submit_draft(_OVERFLOWING_DRAFT, session_id=session_id)
    assert not composer.accepted and "was not sent" in composer.visible_copy.lower()
    store.set_session_draft(session_id, "My Console draft")
    buddy = await controller.submit_draft(
        _OVERFLOWING_DRAFT, session_id=session_id, preserve_composer=True
    )

    assert buddy.visible_copy == composer.visible_copy
    assert not buddy.accepted and not buddy.should_clear_draft
    assert store.session_draft(session_id) == "My Console draft"
    assert store.dispatch_recovery_for_presentation(session_id) is None
    assert all(message.role is ConsoleMessageRole.SYSTEM for message in store.messages_for_session(session_id))
    assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_a_temporary_buddy_can_send_after_older_history_is_trimmed(tmp_path, monkeypatch):
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Utils import token_counter

    monkeypatch.setitem(token_counter.PROVIDER_CONTEXT_WINDOWS, "openai", 4096)
    _db, store, controller, gateway = _live_controller(tmp_path, gateway=_UnknownWindowGateway())
    session_id = store.create_session(ephemeral=True).id
    store.append_message(session_id, role=ConsoleMessageRole.USER, content=_OVERFLOWING_DRAFT)
    store.append_message(session_id, role=ConsoleMessageRole.ASSISTANT, content="Earlier answer.")

    result = await controller.submit_draft("New question.", session_id=session_id, preserve_composer=True)

    assert result.accepted
    assert gateway.stream_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("assistant_kind", "prefill", "eligible"), [
    ("console", None, True), ("console", "Pinned prefix", False), ("character", None, False),
])
async def test_capacity_probe_uses_the_dispatch_tool_eligibility(
    tmp_path, monkeypatch, assistant_kind, prefill, eligible
):
    _db, store, controller, gateway = _live_controller(tmp_path)
    owner = store.create_session(assistant_kind=assistant_kind)
    monkeypatch.setattr(controller, "_agent_runtime_enabled", True)
    monkeypatch.setattr(controller, "_agent_bridge", object())
    probe = AsyncMock()
    monkeypatch.setattr(controller, "_apply_conversation_memory_preflight", probe)
    resolution = await gateway.resolve_for_send(None)

    await controller._assess_context_compaction(
        session_id=owner.id, resolution=resolution, provider_messages=[],
        uncommitted_user_message_id=None, prefill=prefill,
    )

    assert probe.await_args.kwargs["agent_tools_enabled"] is eligible


@pytest.mark.asyncio
async def test_ask_refusal_on_a_user_row_names_resend(tmp_path, monkeypatch):
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_turn_preparation import ContextCompactionHold

    _db, store, controller, gateway = _live_controller(
        tmp_path, overrides=ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.ASK)
    )
    assert (await controller.submit_draft("An ordinary first message", session_id="session-1")).accepted
    user = next(row for row in store.messages_for_session("session-1") if row.role is ConsoleMessageRole.USER)
    hold = ContextCompactionHold(
        session_id="session-1", used_tokens=1300, trigger_tokens=1200, budget_tokens=1500, estimated=False,
    )
    monkeypatch.setattr(controller, "_assess_context_compaction", AsyncMock(return_value=(hold, None)))
    calls = gateway.stream_calls

    result = await controller.continue_from_message(user.id)

    assert not result.accepted
    assert result.visible_copy.startswith("Not resent:")
    assert gateway.stream_calls == calls


@pytest.mark.asyncio
async def test_unknown_window_refusal_names_the_model_and_the_fix(
    tmp_path, monkeypatch
) -> None:
    from tldw_chatbook.Utils import token_counter

    monkeypatch.setitem(token_counter.PROVIDER_CONTEXT_WINDOWS, "openai", 4096)
    _db, store, controller, gateway = _live_controller(
        tmp_path,
        gateway=_UnknownWindowGateway(),
        overrides=ConsoleContextPolicyOverrides(),
    )

    result = await controller.submit_draft(_OVERFLOWING_DRAFT, session_id="session-1")

    assert gateway.stream_calls == 0, "the refusal must happen before dispatch"
    assert result.accepted is False and result.should_clear_draft is False
    rows = [row for row in _system_rows(store) if _UNKNOWN_MODEL in row]
    assert len(rows) == 1, _system_rows(store)
    copy = rows[0]
    assert copy.startswith("Your message was not sent:")
    # The cause and its setting, and the window flagged as a guess with
    # where to set the real one -- only because it is one.
    assert "Max tokens" in copy
    # Rewritten on purpose (review of #3057, R4 M13): the word is "assumed".
    assert "(assumed)" in copy
    # Rewritten on purpose (capture finding 17): the pointer is the constant
    # both Chat settings views spell, "Settings ▸ Providers & Models (F4)".
    assert MODEL_WINDOW_SETTING in copy
    for jargon in _POLICY_JARGON:
        assert jargon not in copy
    # Refused before commit: no 'Response accepted' recovery panel, and no
    # Retry that could append a second copy of the row.
    assert store.dispatch_recovery_for_session("session-1") is None
    retry = await controller.retry_dispatch_recovery("session-1")
    assert retry.accepted is False
    assert [row for row in _system_rows(store) if _UNKNOWN_MODEL in row] == [copy]


@pytest.mark.asyncio
async def test_a_known_window_refusal_never_claims_the_size_is_unknown(
    tmp_path,
) -> None:
    """A verified window that the request outgrows is a different reason."""

    class _TinyKnownWindow(_LiveProviderGateway):
        async def resolve_for_send(self, selection):
            resolution = await super().resolve_for_send(selection)
            return replace(resolution, max_tokens=900)

    _db, store, controller, gateway = _live_controller(
        tmp_path,
        gateway=_TinyKnownWindow(context_window=1000),
        overrides=ConsoleContextPolicyOverrides(),
    )

    await controller.submit_draft("hello " * 400, session_id="session-1")

    assert gateway.stream_calls == 0
    rows = [row for row in _system_rows(store) if "gpt-test-live" in row]
    assert len(rows) == 1, _system_rows(store)
    assert "assumed" not in rows[0]
    assert "isn't known" not in rows[0]
    assert "1,000-token context window" in rows[0]
    for jargon in _POLICY_JARGON:
        assert jargon not in rows[0]


@pytest.mark.asyncio
async def test_a_refused_send_reads_not_sent_and_names_the_working_path(
    tmp_path, monkeypatch
) -> None:
    """The live first send showed 'Response accepted; waiting for dispatch.'
    with an enabled Retry under a refusal that no Retry could change. Retry
    replays the accepted turn with its frozen model and limit (live: Retry
    after Alt+M failed again under the old model), so the card says the
    message was not sent, keeps Retry disabled even after a setting changes,
    and names the path that works: Discard, then Resend."""
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleDispatchRecoveryActionId,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Utils import token_counter

    monkeypatch.setitem(token_counter.PROVIDER_CONTEXT_WINDOWS, "openai", 4096)
    _db, store, controller, gateway = _live_controller(
        tmp_path,
        gateway=_UnknownWindowGateway(),
        overrides=ConsoleContextPolicyOverrides(),
    )

    # A missing admission assessment leaves the stream preflight responsible
    # for refusing the accepted turn and retaining its recovery owner.
    monkeypatch.setattr(controller, "_assess_context_compaction", AsyncMock(return_value=(None, None)))
    await controller.submit_draft(
        _OVERFLOWING_DRAFT, session_id="session-1", preserve_composer=True
    )

    def shown_actions():
        # The card's own projection: what the user sees and can press.
        from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
            derive_dispatch_recovery_presentation,
        )

        owner = store.dispatch_recovery_for_presentation("session-1")
        assert owner is not None, "the turn still needs Discard"
        shown = derive_dispatch_recovery_presentation(owner)
        return shown, {
            ConsoleDispatchRecoveryActionId(action.action_id): action
            for action in shown.actions
        }

    shown, actions = shown_actions()
    assert "accepted" not in shown.visible_copy.lower(), shown.visible_copy
    assert "waiting for dispatch" not in shown.visible_copy
    assert "Not sent" in shown.visible_copy
    assert "Discard and Resend" in shown.visible_copy
    assert shown.warning == ""
    retry = actions[ConsoleDispatchRecoveryActionId.RETRY_RESPONSE]
    assert retry.enabled is False
    assert "Discard, then Resend" in retry.disabled_reason
    assert actions[ConsoleDispatchRecoveryActionId.DISCARD].enabled is True

    # A changed model cannot reach this frozen turn: Retry stays disabled.
    store.replace_session_settings(
        "session-1",
        ConsoleSessionSettings(provider="openai", model="gpt-4.1-mini"),
    )
    _shown, actions = shown_actions()
    assert actions[ConsoleDispatchRecoveryActionId.RETRY_RESPONSE].enabled is False
    assert gateway.stream_calls == 0


@pytest.mark.asyncio
async def test_the_controller_itself_refuses_retry_for_a_refused_send(
    tmp_path, monkeypatch
) -> None:
    """Review round 1 (F13): Retry was disabled only on the presented card;
    ``controller.retry_dispatch_recovery`` still claimed RETRY_RESPONSE from
    the raw owner and replayed the frozen turn. Any caller now gets the
    card's reason and nothing is claimed or sent."""
    from tldw_chatbook.Chat.console_predispatch_block import RETRY_DISABLED_REASON
    from tldw_chatbook.Utils import token_counter

    monkeypatch.setitem(token_counter.PROVIDER_CONTEXT_WINDOWS, "openai", 4096)
    _db, store, controller, gateway = _live_controller(
        tmp_path,
        gateway=_UnknownWindowGateway(),
        overrides=ConsoleContextPolicyOverrides(),
    )
    monkeypatch.setattr(controller, "_assess_context_compaction", AsyncMock(return_value=(None, None)))
    await controller.submit_draft(
        _OVERFLOWING_DRAFT, session_id="session-1", preserve_composer=True
    )
    rows_before = list(_system_rows(store))

    result = await controller.retry_dispatch_recovery("session-1")

    assert result.accepted is False
    assert result.visible_copy == RETRY_DISABLED_REASON
    owner = store.dispatch_recovery_for_session("session-1")
    assert owner is not None and not owner.in_flight, "nothing was claimed"
    assert list(_system_rows(store)) == rows_before
    assert gateway.stream_calls == 0


def test_the_refusal_record_is_bounded() -> None:
    """Review round 1 (F13): the record of refused turns cannot grow with a
    long session; the oldest is forgotten first."""
    from tldw_chatbook.Chat import console_predispatch_block as blocks

    first = "assistant-bounded-0"
    blocks.note_predispatch_block(first)
    for index in range(1, blocks.MAX_NOTED_BLOCKS + 1):
        blocks.note_predispatch_block(f"assistant-bounded-{index}")

    assert not blocks.is_predispatch_block(first)
    assert blocks.is_predispatch_block(f"assistant-bounded-{blocks.MAX_NOTED_BLOCKS}")
    assert len(blocks._NOTED) == blocks.MAX_NOTED_BLOCKS


def test_the_store_carries_no_predispatch_side_table() -> None:
    """Review round 1 (F8): the store is over its size budget; the record
    lives beside the presentation, not in the store."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    assert not hasattr(store, "_predispatch_blocks")
    assert not hasattr(ConsoleChatStore, "note_predispatch_block")


def test_a_repeated_preflight_refusal_row_is_recognised() -> None:
    """A retried turn the preflight refuses again for the same reason must
    not append a second copy of the row the session already ends with."""
    from tldw_chatbook.Chat.console_predispatch_block import is_repeat_of_last_row
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    store = ConsoleChatStore()
    store.create_session(session_id="s", title="Chat 1")
    store.append_message("s", role=ConsoleMessageRole.SYSTEM, content="Refused.")

    assert is_repeat_of_last_row(store, "s", "Refused.")
    assert not is_repeat_of_last_row(store, "s", "Refused for another reason.")
    store.append_message("s", role=ConsoleMessageRole.USER, content="again")
    assert not is_repeat_of_last_row(store, "s", "Refused.")
    assert not is_repeat_of_last_row(store, "no-such-session", "Refused.")


def test_only_an_overflow_alert_marks_a_turn_not_sent() -> None:
    """Other preflight refusals (a compaction threshold, a changed character)
    keep the ordinary recovery card; only the copy the overflow alert
    produced marks the turn refused before dispatch."""
    from tldw_chatbook.Chat import console_predispatch_block as blocks

    alert = "Your message was not sent: it does not fit (overflow-unit-test)."
    assert blocks.remember_overflow_alert(alert) == alert
    assert blocks.remember_overflow_alert(None) is None

    blocks.note_if_overflow_alert("assistant-other-refusal", "Character changed.")
    blocks.note_if_overflow_alert("assistant-overflow-refusal", alert)

    assert not blocks.is_predispatch_block("assistant-other-refusal")
    assert blocks.is_predispatch_block("assistant-overflow-refusal")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [ContextCompactionMode.ASK, ContextCompactionMode.AUTOMATIC])
@pytest.mark.parametrize("source", ["mixin", "prefill"])
async def test_resend_budgets_replay_inputs_before_clearing_the_stopped_turn(
    tmp_path, monkeypatch, mode, source
):
    import asyncio
    from types import SimpleNamespace

    from Tests.Chat.test_console_compaction_live_session import _MODEL
    from Tests.Chat.test_console_prompt_mixin_retry import A, capture_mode, select
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Chat.console_turn_resend import resend_turn

    started = asyncio.Event()

    class StalledGateway(_LiveProviderGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.stream_calls += 1
            if self.stream_calls == 1:
                started.set()
                await asyncio.Future()
            yield "unexpected replay"

    _db, store, controller, gateway = _live_controller(
        tmp_path,
        gateway=StalledGateway(),
        overrides=ConsoleContextPolicyOverrides(compaction_mode=mode),
    )
    capture_mode(monkeypatch, False)
    session_id = "session-1"
    if source == "mixin":
        _, scope = select(SimpleNamespace(store=store, controller=controller), monkeypatch)
        scope.records[A.record_uuid]["prompt_definition"]["body"] = "hello there " * 1200
    first = asyncio.create_task(
        controller.submit_draft("A short prompt", session_id=session_id)
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
    finally:
        controller.stop_active_run()
        await first
    messages = store.messages_for_session(session_id)
    old_rows = [
        (row.id, row.status, row.content)
        for row in messages
        if row.role is not ConsoleMessageRole.SYSTEM
    ]
    user = next(row for row in messages if row.role is ConsoleMessageRole.USER)
    if source == "prefill":
        store.replace_session_settings(
            session_id,
            ConsoleSessionSettings(
                provider="openai", model=_MODEL, pinned_prefill=" x" * 1600
            ),
        )
    gateway.context_window = 1024

    result = await resend_turn(controller, user.id)

    assert not result.accepted
    assert "1,024" in result.visible_copy
    assert "/compact" not in result.visible_copy
    assert [
        (row.id, row.status, row.content)
        for row in store.messages_for_session(session_id)
        if row.role is not ConsoleMessageRole.SYSTEM
    ] == old_rows
    assert gateway.stream_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [ContextCompactionMode.ASK, ContextCompactionMode.AUTOMATIC])
async def test_buddy_refuses_overflow_when_the_only_exchange_is_kept(tmp_path, mode):
    _db, store, controller, gateway = _live_controller(
        tmp_path,
        overrides=ConsoleContextPolicyOverrides(
            compaction_mode=mode,
            carry_forward_mode=ContextCarryForwardMode.MEMORY_WITH_LATEST_EXCHANGE,
        ),
    )
    session_id = "session-1"
    first = await controller.submit_draft("First question.", session_id=session_id)
    assert first.accepted
    store.set_session_draft(session_id, "Console draft")
    gateway.context_window = 800

    result = await controller.submit_draft(
        "New question.", session_id=session_id, preserve_composer=True
    )

    assert not result.accepted
    assert "no older complete" in result.visible_copy
    assert "/compact" not in result.visible_copy
    assert store.session_draft(session_id) == "Console draft"
    assert store.dispatch_recovery_for_presentation(session_id) is None
    assert gateway.stream_calls == 1 and gateway.auxiliary_calls == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("close_idle_handles", "shut_down_console_controllers")
@pytest.mark.parametrize("fits", [True, False], ids=["fitting", "oversized"])
async def test_a_captured_retry_budgets_the_hook_context_it_sends(
    tmp_path, monkeypatch, fits
):
    """A run hook's context is sent with Capture On too (ADR-337 amendment
    2026-11-30, TASK-33620.1.18.1.9), so a captured Retry's replay admission
    budgets it, as dispatch will send it. A context that fits goes out after
    the user's message and is captured; one that cannot fit refuses the Retry
    before it is committed, and nothing is sent."""
    from Tests.Chat.test_console_trace_action_calls import _calls, _console, _failed_turn
    from tldw_chatbook.Agents.run_hooks import HookOutcome

    context = " x" * (20 if fits else 1600)
    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, plain_path=True, replies=replies
    ) as app:
        failed = await _failed_turn(app, replies)
        resolve = app.gateway.resolve_for_send
        prepare = app.gateway.prepare_chat_request

        async def resolve_small(*args, **kwargs):
            return replace(await resolve(*args, **kwargs), max_tokens=120)

        def prepare_small(*args, **kwargs):
            return prepare(*args, **(kwargs | {"context_window_override_tokens": 1024}))

        async def legacy_hook(*_args, **_kwargs):
            return HookOutcome(context=context)

        monkeypatch.setattr(app.gateway, "resolve_for_send", resolve_small)
        monkeypatch.setattr(app.gateway, "prepare_chat_request", prepare_small)
        monkeypatch.setattr(app.controller, "_legacy_submission_hook_input", legacy_hook)
        app.store.set_session_context_policy_overrides(
            app.session.id,
            ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.AUTOMATIC),
        )
        calls_before, sent_before = len(_calls(app)), len(app.sent)

        result = await app.controller.retry_message(failed.id)

        if not fits:
            assert not result.accepted, "the oversized Retry was committed"
            assert "Your message was not sent" in result.visible_copy
            assert len(app.sent) == sent_before
            assert len(_calls(app)) == calls_before
            return
        assert result.accepted, result.visible_copy
        assert len(app.sent) == sent_before + 1
        assert [row["content"] for row in app.wire()[-2:]] == ["And now?", context]
        assert [call[:2] for call in _calls(app)[calls_before:]] == [("retry", "complete")]


@pytest.mark.asyncio
@pytest.mark.usefixtures("close_idle_handles", "shut_down_console_controllers")
async def test_a_captured_retry_keeps_its_prefill_when_the_user_changes_the_pin(
    tmp_path, monkeypatch
):
    from Tests.Chat.test_console_trace_action_calls import (
        _calls,
        _console,
        _failed_turn,
        _retry_reply,
    )

    replies = []
    async with _console(
        tmp_path, monkeypatch, project=False, hosted=True, replies=replies
    ) as app:
        await _failed_turn(app, replies)
        apply_dictionaries = app.controller._apply_chat_dictionaries

        async def change_pin(*args, **kwargs):
            rows = await apply_dictionaries(*args, **kwargs)
            app.store.set_session_pinned_prefill(app.session.id, "Later prefix")
            return rows

        monkeypatch.setattr(app.controller, "_apply_chat_dictionaries", change_pin)
        before = len(_calls(app))

        assert (await _retry_reply(app)).accepted
        assert len(_calls(app)) == before + 1
