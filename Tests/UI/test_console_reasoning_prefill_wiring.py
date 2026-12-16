"""Production command/Context entries and canonical native editor ownership."""

import pytest
from textual.widgets import Button, TextArea

from Tests.UI.test_chat_screen_context_modal import ChatScreenHarness
from Tests.UI.test_chat_screen_context_modal import (
    app_instance as _app_instance_fixture,
)
from Tests.UI.test_console_goal_command import wait_until

from tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal import (
    ConsoleReasoningPrefillModal,
)

app_instance = _app_instance_fixture
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["command", "context"])
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_production_entries_open_same_editor_and_apply_to_origin(
    app_instance, entry, size
):
    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=size) as pilot:
        screen = app.screen
        controller = screen._ensure_console_chat_controller()
        session = controller.store.ensure_session(title="Test")
        await pilot.pause()
        if entry == "command":
            await screen._dispatch_console_command(
                screen._console_command_registry.parse("/reasoning-prefill")
            )
        else:
            screen.action_view_chat_context()
            await wait_until(
                pilot, lambda: bool(app.screen.query("#console-reasoning-prefill-edit"))
            )
            app.screen.query_one("#console-reasoning-prefill-edit", Button).press()
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, ConsoleReasoningPrefillModal)
                and isinstance(app.focused, TextArea)
                and app.focused.id == "reasoning-next_send-text"
            ),
        )
        modal = app.screen
        area = modal.query_one("#reasoning-next_send-text", TextArea)
        assert app.focused is area
        area.load_text(" exact\ninput ")
        state = controller.store.reasoning_prefill_state(session.id)
        modal.query_one("#reasoning-next_send-save", Button).press()
        await wait_until(
            pilot, lambda: state.next_value is not None and not modal._pending
        )
        assert state.next_value.text == " exact\ninput "
        assert app.screen is modal


@pytest.mark.asyncio
async def test_async_pin_save_rejects_origin_switch_and_preserves_both_drafts(
    app_instance, monkeypatch
):
    import asyncio
    import threading

    started, release = threading.Event(), threading.Event()
    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        origin = store.create_session(title="Origin", ephemeral=True)

        def write(request):
            started.set()
            release.wait(5)

        monkeypatch.setattr(store, "_write_reasoning_prefill_save", write)
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        modal.query_one("#reasoning-next_send-text", TextArea).load_text("other draft")
        pin = modal.query_one("#reasoning-pinned-text", TextArea)
        pin.load_text("submitted pin")
        modal.query_one("#reasoning-pinned-save", Button).press()
        assert await asyncio.to_thread(started.wait, 3)
        newer = store.create_session(title="Other")
        pin.load_text("typed while saving")
        release.set()
        await pilot.pause()
        assert modal.section_dirty("pinned") and modal.section_dirty("next_send")
        assert pin.text == "typed while saving"
        assert store.reasoning_prefill_state(newer.id).pinned_value is None
        assert (
            store.reasoning_prefill_state(origin.id).pinned_value.text
            == "submitted pin"
        )
        await pilot.press("escape")
        assert app.screen is modal


@pytest.mark.asyncio
async def test_context_disposable_exact_body_never_enters_snapshot_or_export(
    app_instance,
):
    import json

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.Widgets.Console.console_conversation_inspector import (
        ConsoleConversationInspector,
    )

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.ensure_session(title="Preview")
        state = store.reasoning_prefill_state(owner.id)
        from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

        store.append_message(owner.id, role=ConsoleMessageRole.USER, content="Question")
        seed = "PRIVATE-NATIVE-CANARY\n  exact seed "
        state.set_next(PrefillValue(text=seed))
        before = state.inspect()
        screen.action_view_chat_context()
        await pilot.pause()
        inspector = app.screen
        assert isinstance(inspector, ConsoleConversationInspector)

        await pilot.pause()
        await inspector._load_snapshot()
        await pilot.pause()
        assert inspector._reasoning_prefill_body == seed
        assert "PRIVATE-NATIVE-CANARY" not in json.dumps(
            inspector.snapshot.next_send_payload
        )
        assert "PRIVATE-NATIVE-CANARY" not in inspector._format_export_text()
        assert state.inspect() == before
        assert inspector._token_estimate is None
        await pilot.press("escape")
        await pilot.pause()
        assert inspector._reasoning_prefill_body is None


def test_native_prefill_summary_blocks_authority_without_seed_body():
    from tldw_chatbook.Chat.console_display_state import (
        ConsoleDisplayRow,
        ConsoleInspectorState,
    )
    from tldw_chatbook.Widgets.Console.console_send_authority_summary import (
        project_console_send_authority,
    )

    projected = project_console_send_authority(
        ConsoleInspectorState(
            rows=(
                ConsoleDisplayRow(
                    "Reasoning prefill",
                    "Next send · Unverified · 20 characters",
                    status="blocked",
                ),
            )
        )
    )
    assert projected.run == "Blocked"
    assert "Next send" in projected.scope


@pytest.mark.asyncio
async def test_consumed_next_seed_cannot_be_rearmed_from_stale_modal(app_instance):
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(80, 24)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.ensure_session()
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="once"))
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        state.reserve("turn")
        state.begin_attempt("turn", "attempt")
        state.settle("turn", attempt_id="attempt", outcome="complete", dispatched=True)
        modal.query_one("#reasoning-next_send-save", Button).press()
        await pilot.pause()
        assert state.next_value is None
        assert modal.query_one("#reasoning-next_send-text", TextArea).text == "once"
        assert modal.expected_revision < state.editor_revision
        modal.query_one("#reasoning-refresh", Button).press()
        await pilot.pause()
        assert modal.expected_revision == state.editor_revision
        assert state.next_value is None


@pytest.mark.asyncio
async def test_preview_detects_lease_transition_during_snapshot(app_instance):
    from tldw_chatbook.Chat.console_chat_models import ConsoleContextSnapshot
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import inspector_bindings

    app = ChatScreenHarness(app_instance)
    async with app.run_test():
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.ensure_session()
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="next"))
        state.set_pinned(PrefillValue(text="pin"))

        async def snapshot():
            state.reserve("other-turn")
            return ConsoleContextSnapshot(
                current_messages=[],
                next_send_payload={
                    "reasoning_prefill": {"source": "pinned", "input_tokens": 12}
                },
            )

        bindings = inspector_bindings(screen, snapshot)
        bindings["reasoning_prefill_set_visible"](True)
        result = await bindings["snapshot_factory"]()
        body, _ = bindings["reasoning_prefill_preview"]()
        assert body is None
        assert result.next_send_payload["reasoning_prefill"]["input_tokens"] is None
        assert result.next_send_payload["reasoning_prefill"]["unavailable"]


@pytest.mark.asyncio
async def test_disable_retains_text_reveals_pin_and_updates_summary(app_instance):
    from textual.widgets import Checkbox, Static

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(80, 24)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.create_session(ephemeral=True)
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="private override"))
        state.set_pinned(PrefillValue(text="private pin"))
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        modal.query_one("#reasoning-next_send-enabled", Checkbox).value = False
        modal.query_one("#reasoning-next_send-save", Button).press()
        await pilot.pause()
        assert state.next_value.text == "private override"
        assert state.preview_snapshot().source == "pinned"
        summary = str(modal.query_one("#reasoning-summary", Static).render())
        assert "Effective source: pinned" in summary
        assert "private override" not in summary and "private pin" not in summary
        assert "Unverified" in summary or "Unsupported" in summary
        assert not modal.section_dirty("next_send")


@pytest.mark.asyncio
async def test_change_model_preserves_editor_drafts(app_instance):
    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        screen._ensure_console_chat_controller().store.ensure_session()
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        modal.query_one("#reasoning-next_send-text", TextArea).load_text(
            "retained draft"
        )
        modal.query_one("#reasoning-model", Button).press()
        await pilot.pause()
        assert app.screen is not modal
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is modal
        assert (
            modal.query_one("#reasoning-next_send-text", TextArea).text
            == "retained draft"
        )


@pytest.mark.asyncio
async def test_costs_only_never_acquires_seed_and_leaving_explicit_view_clears_it(
    app_instance,
):
    from textual.widgets import TabbedContent

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.Widgets.Console.console_conversation_inspector import (
        TAB_COSTS,
        TAB_NEXT_SEND,
    )

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.ensure_session()
        store.reasoning_prefill_state(owner.id).set_next(
            PrefillValue(text="COSTS-PRIVATE-CANARY")
        )
        screen._context_spend._open_console_cost_breakdown()
        await pilot.pause()
        inspector = app.screen
        assert inspector.snapshot.next_send_payload == {}
        assert inspector._reasoning_prefill_body is None
        assert all(
            "COSTS-PRIVATE-CANARY" not in area.text
            for area in inspector.query(TextArea)
        )
        outer = inspector.query_one("#console-inspector-tabs", TabbedContent)
        outer.active = TAB_NEXT_SEND
        await wait_until(
            pilot, lambda: inspector._reasoning_prefill_body == "COSTS-PRIVATE-CANARY"
        )
        await pilot.click(outer.get_tab(TAB_COSTS))
        await pilot.pause()
        assert outer.active == TAB_COSTS
        assert inspector._reasoning_prefill_body is None
        assert all(
            "COSTS-PRIVATE-CANARY" not in area.text
            for area in inspector.query(TextArea)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["next_send", "pinned"])
async def test_mounted_reserved_owner_survives_clear_until_failure_release(
    app_instance, source
):
    from textual.widgets import Static

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import inspector_rows

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.create_session(ephemeral=True)
        state = store.reasoning_prefill_state(owner.id)
        setter = state.set_next if source == "next_send" else state.set_pinned
        setter(PrefillValue(text="RESERVED-PRIVATE-CANARY"))
        state.reserve("accepted-turn")
        state.begin_attempt("accepted-turn", "attempt")
        setter(None)
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        text = str(modal.query_one("#reasoning-summary", Static).render())
        assert f"Accepted {source}: 1" in text
        assert "RESERVED-PRIVATE-CANARY" not in text
        assert inspector_rows(screen, owner.id)
        state.settle(
            "accepted-turn", attempt_id="attempt", outcome="failed", dispatched=True
        )
        modal.query_one("#reasoning-refresh", Button).press()
        await pilot.pause()
        assert "delete the failed response" in str(
            modal.query_one("#reasoning-summary", Static).render()
        )
        assert state.settle(
            "accepted-turn", attempt_id="attempt", outcome="released", dispatched=False
        )
        modal.query_one("#reasoning-refresh", Button).press()
        await pilot.pause()
        assert "Accepted " not in str(
            modal.query_one("#reasoning-summary", Static).render()
        )
        assert inspector_rows(screen, owner.id) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["consume", "replace"])
async def test_pin_save_await_cannot_acknowledge_competing_next_owner(
    app_instance, monkeypatch, change
):
    import asyncio
    import threading

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    started, release = threading.Event(), threading.Event()
    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.create_session(ephemeral=True)
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="accepted once"))

        def write(request):
            started.set()
            release.wait(5)

        monkeypatch.setattr(store, "_write_reasoning_prefill_save", write)
        await screen._dispatch_console_command(
            screen._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        modal = app.screen
        pin = modal.query_one("#reasoning-pinned-text", TextArea)
        pin.load_text("submitted pin")
        modal.query_one("#reasoning-pinned-save", Button).press()
        assert await asyncio.to_thread(started.wait, 3)
        if change == "consume":
            state.reserve("turn")
            state.begin_attempt("turn", "attempt")
            state.settle(
                "turn", attempt_id="attempt", outcome="complete", dispatched=True
            )
        else:
            state.set_next(PrefillValue(text="new armed owner"))
        pin.load_text("newer pin draft")
        release.set()
        await pilot.pause()
        assert pin.text == "newer pin draft" and modal.section_dirty("pinned")
        assert modal.expected_revision < state.editor_revision
        assert (
            state.next_value is None
            if change == "consume"
            else state.next_value.text == "new armed owner"
        )
        assert state.pinned_value.text == "submitted pin"


@pytest.mark.asyncio
async def test_wrapper_never_captures_costs_body_and_discards_late_completion(
    app_instance, monkeypatch
):
    import asyncio

    from tldw_chatbook.Chat.console_chat_models import ConsoleContextSnapshot
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import inspector_bindings

    app = ChatScreenHarness(app_instance)
    async with app.run_test():
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.ensure_session()
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="WRAPPER-LATE-PRIVATE"))
        calls = []
        original = state.preview_snapshot

        def capture():
            calls.append(True)
            return original()

        monkeypatch.setattr(state, "preview_snapshot", capture)
        gate = asyncio.Event()
        gate.set()
        started = asyncio.Event()

        async def factory():
            started.set()
            await gate.wait()
            return ConsoleContextSnapshot(current_messages=[], next_send_payload={})

        bindings = inspector_bindings(screen, factory)
        await bindings["snapshot_factory"]()
        assert calls == []
        assert bindings["reasoning_prefill_preview"]() == (None, "")
        bindings["reasoning_prefill_set_visible"](True)
        started.clear()
        gate.clear()
        pending = asyncio.create_task(bindings["snapshot_factory"]())
        try:
            await asyncio.wait_for(started.wait(), 3)
        finally:
            gate.set()
        bindings["reasoning_prefill_set_visible"](False)
        gate.set()
        await pending
        assert bindings["reasoning_prefill_preview"]() == (None, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["edit", "clear", "disable"])
async def test_return_from_editor_rebuilds_explicit_native_preview(
    app_instance, change
):
    from textual.widgets import Checkbox

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.create_session(ephemeral=True)
        state = store.reasoning_prefill_state(owner.id)
        state.set_next(PrefillValue(text="OLD-PRIVATE-A"))
        screen.action_view_chat_context()
        await pilot.pause()
        inspector = app.screen
        await wait_until(
            pilot, lambda: inspector._reasoning_prefill_body == "OLD-PRIVATE-A"
        )

        inspector.query_one("#console-reasoning-prefill-edit", Button).press()
        await wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, ConsoleReasoningPrefillModal)
                and isinstance(app.focused, TextArea)
                and app.focused.id == "reasoning-next_send-text"
            ),
        )
        modal = app.screen
        assert inspector._reasoning_prefill_body is None
        assert all(
            "OLD-PRIVATE-A" not in area.text for area in inspector.query(TextArea)
        )
        if change == "edit":
            modal.query_one("#reasoning-next_send-text", TextArea).load_text(
                "NEW-PRIVATE-B"
            )
        elif change == "disable":
            modal.query_one("#reasoning-next_send-enabled", Checkbox).value = False
        modal.query_one(
            "#reasoning-next_send-clear"
            if change == "clear"
            else "#reasoning-next_send-save",
            Button,
        ).press()
        expected = "NEW-PRIVATE-B" if change == "edit" else None
        await wait_until(
            pilot,
            lambda: modal.expected_revision == state.editor_revision
            and not modal.section_dirty("next_send")
            and not modal._pending,
        )
        await pilot.press("escape")
        await wait_until(
            pilot,
            lambda: app.screen is inspector
            and inspector._snapshot_ready
            and not inspector.next_send_loading
            and inspector._reasoning_prefill_body == expected,
        )
        assert all(
            "OLD-PRIVATE-A" not in area.text for area in inspector.query(TextArea)
        )


@pytest.mark.asyncio
async def test_delayed_preview_completion_cannot_repopulate_suspended_inspector(
    app_instance,
):
    import asyncio


    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    app = ChatScreenHarness(app_instance)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.screen
        store = screen._ensure_console_chat_controller().store
        owner = store.create_session(ephemeral=True)
        store.reasoning_prefill_state(owner.id).set_next(
            PrefillValue(text="SUSPEND-PRIVATE")
        )
        screen.action_view_chat_context()
        await pilot.pause()
        inspector = app.screen
        await wait_until(
            pilot, lambda: inspector._snapshot_ready and not inspector.next_send_loading
        )
        original = inspector._snapshot_factory
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def delayed():
            result = await original()
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            finished.set()
            return result

        inspector._snapshot_factory = delayed
        inspector.action_refresh()
        await asyncio.wait_for(started.wait(), 3)
        inspector.query_one("#console-reasoning-prefill-edit", Button).press()
        await pilot.pause()
        release.set()
        await asyncio.wait_for(finished.wait(), 3)
        await pilot.pause()
        assert isinstance(app.screen, ConsoleReasoningPrefillModal)
        assert inspector._reasoning_prefill_body is None
        assert all(
            "SUSPEND-PRIVATE" not in area.text for area in inspector.query(TextArea)
        )
