"""Mounted exact-owner Buddy commands over the real Console controller/store."""

import asyncio
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Input, Static, TextArea

from Tests.Chat.test_console_runtime_lifetime import (
    ConsoleChatStore,
    _pending_call,
    _StalledGateway,
)
from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Persona_Buddy.interaction import BuddyBinding
from Tests.Chat.console_controller_factory import bind_app, bind_runtime_app

pytestmark = pytest.mark.bootstrap_profile


def pending_image():
    from tldw_chatbook.Chat.attachment_core import PendingAttachment

    return PendingAttachment(
        file_path="/tmp/buddy-private.png",
        display_name="private.png",
        file_type="image",
        insert_mode="attachment",
        data=b"private-image",
        mime_type="image/png",
        original_size=13,
        processed_size=13,
    )


#: Deadlines for the two real-Console journeys (TASK-41138, review r15ti-rev1),
#: from the slowest wait measured through run.sh: the real send's waits took
#: up to 2.2 s serially and 3.3 s at -n 3 (load ~58); the cold-home first send
#: took 9.7-13.9 s from press to provider (load 55-75: the first send's
#: personal-context bootstrap and storage evidence reads, off the UI loop).
REAL_CONSOLE_WAIT_SECONDS = 15.0
COLD_HOME_SEND_SECONDS = 30.0


async def until(predicate, seconds: float = 5):
    deadline = asyncio.get_running_loop().time() + seconds
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


class Harness(ConsolidatedCSSApp):
    CSS_PATH = str(
        Path(__file__).resolve().parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss"
    )

    def __init__(self):
        super().__init__()
        self.gateway = _StalledGateway()
        self.store = ConsoleChatStore()
        self.target = self.store.create_session()
        self.target.title = "Bound conversation"
        self.other = self.store.create_session()
        self.other.draft = "Unrelated Console draft"
        self.controller = ConsoleChatController(
            store=self.store, provider_gateway=self.gateway
        )
        bind_app(self.controller, self)
        self.controller.on_submission_accepted = lambda: setattr(
            self.other, "draft", ""
        )
        self.controller.set_pending_approval = lambda payload: None
        self.controller._interrupt_host.POLL_SECONDS = 0.01
        self.console_runtime = ConsoleRuntime(self)
        self.console_runtime.set_chat_store(self.store)
        bind_runtime_app(self.controller, self.console_runtime)
        self.console_runtime.set_chat_controller(self.controller)

    def compose(self) -> ComposeResult:
        yield Input(id="underlying-input")

    async def on_unmount(self):
        await self.console_runtime.dispose()


def _request_retained_round(app, kind, session_id):
    if kind == "approval":
        return app.controller.request_mcp_approvals(
            [_pending_call()], session_id=session_id
        )
    if kind == "skill_install":
        return app.controller.request_skill_install_confirm(
            "https://example.com/skill", session_id=session_id
        )
    return app.controller.request_skill_script_confirm(
        {"skill_name": "Demo", "script_path": "demo.py"}, session_id=session_id
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ("approval", "skill_install", "skill_script"))
async def test_buddy_rendered_typed_head_spends_one_visible_allowance(kind, monkeypatch):
    from Tests.UI.test_console_headless_approval import _DecisionClock
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    clock = _DecisionClock()
    app.controller.decision_monotonic_clock = clock
    app.controller.mcp_approval_timeout_seconds = lambda: 5.0
    app.controller.skill_install_confirm_timeout_seconds = lambda: 5.0
    app.controller.skill_script_confirm_timeout_seconds = lambda: 5.0
    expired_ids = []
    sweep = app.controller.expire_pending_decisions

    def observe_sweep():
        # The waiting worker also sweeps. Either caller can settle the head first.
        expired = sweep()
        expired_ids.extend(expired)
        return expired

    monkeypatch.setattr(app.controller, "expire_pending_decisions", observe_sweep)
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        pending = asyncio.create_task(
            asyncio.to_thread(_request_retained_round, app, kind, app.target.id)
        )
        try:
            await until(
                lambda: app.controller.pending_decision_projection(app.target.id)
            )
            modal.refresh_projection()
            head = app.controller.pending_decision_projection(app.target.id)
            assert head is not None
            clock.advance(2.0)
            # Reprojecting/hiding Console must not erase the displayed Buddy claim.
            app.controller.set_answerable_decision(app.target.id, None)
            assert (
                app.controller.pending_decision_projection(
                    app.target.id
                ).remaining_active_seconds
                == 3.0
            )
            modal.on_screen_suspend()
            clock.advance(600.0)
            assert app.controller.expire_pending_decisions() == ()
            assert not pending.done()
            modal.on_screen_resume()
            await pilot.pause()
            assert (
                app.controller.pending_decision_projection(app.target.id).decision_id
                == head.decision_id
            )
            clock.advance(3.0)
            app.controller.expire_pending_decisions()
            result = await asyncio.wait_for(pending, 3)
            assert expired_ids == [head.decision_id]
            assert result in (
                {"write_file": "timeout"},
                False,
                {"allow": False, "remember": False},
            )
            assert app.store.active_session_id == app.other.id
            assert app.other.draft == "Unrelated Console draft"
        finally:
            app.controller.begin_shutdown()
            await asyncio.wait_for(pending, 3)


@pytest.mark.asyncio
async def test_completed_buddy_release_fences_inflight_expiry_snapshot(monkeypatch):
    import threading

    from Tests.UI.test_console_headless_approval import _DecisionClock
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    controller = app.controller
    clock = _DecisionClock()
    controller.decision_monotonic_clock = clock
    controller.mcp_approval_timeout_seconds = lambda: 5.0
    monkeypatch.setattr(controller._interrupt_host, "POLL_SECONDS", 60)
    async with app.run_test(size=(100, 36)) as pilot:
        modal = open_buddy_conversation(
            app, BuddyBinding.for_session(app.target), allow_voice=False
        )
        await pilot.pause()
        pending = asyncio.create_task(
            asyncio.to_thread(_request_retained_round, app, "approval", app.target.id)
        )
        captured, release = threading.Event(), threading.Event()
        original = controller._interrupt_host.rendered_decision_ids

        def snapshot(session_id):
            result = original(session_id)
            if threading.current_thread() is refresher:
                captured.set()
                assert release.wait(3), "test failed to release expiry snapshot"
            return result

        refresher = threading.Thread(target=controller.expire_pending_decisions)
        try:
            await until(lambda: controller.pending_decision_projection(app.target.id))
            modal.refresh_projection()
            head = controller.pending_decision_projection(app.target.id)
            monkeypatch.setattr(
                controller._interrupt_host, "rendered_decision_ids", snapshot
            )
            clock.advance(1)
            refresher.start()
            await until(captured.is_set)
            modal.on_screen_suspend()
            state = controller._pending_approval_rounds[head.decision_id]
            assert state["active_since"] is None
            assert state["remaining_active_seconds"] == 4.0
            release.set()
            await asyncio.to_thread(refresher.join, 3)
            assert not refresher.is_alive()
            assert state["active_since"] is None
            assert app.target.id not in controller._answerable_decision_by_session
            clock.advance(600)
            assert controller.expire_pending_decisions() == ()
            assert state["remaining_active_seconds"] == 4.0
            assert not pending.done()
        finally:
            release.set()
            controller._cancel_pending_decisions_for_session(app.target.id)
            await asyncio.wait_for(pending, 3)


@pytest.mark.asyncio
async def test_buddy_decision_clock_resumes_after_the_host_was_hidden():
    """ADR-385 Rule 3: the hide drops the claim, so the show must look for it."""
    from Tests.UI.test_console_headless_approval import _DecisionClock
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    controller = app.controller
    clock = _DecisionClock()
    controller.decision_monotonic_clock = clock
    controller.mcp_approval_timeout_seconds = lambda: 5.0
    async with app.run_test(size=(100, 36)) as pilot:
        modal = open_buddy_conversation(
            app, BuddyBinding.for_session(app.target), allow_voice=False
        )
        await pilot.pause()
        pending = asyncio.create_task(
            asyncio.to_thread(_request_retained_round, app, "approval", app.target.id)
        )
        try:
            await until(lambda: controller.pending_decision_projection(app.target.id))
            modal.refresh_projection()
            head = controller.pending_decision_projection(app.target.id)
            state = controller._pending_approval_rounds[head.decision_id]
            clock.advance(1)

            app.presentation_hidden = True
            controller._interrupt_host.refresh_decision_clocks()
            assert app.target.id not in controller._answerable_decision_by_session
            clock.advance(600)
            assert state["active_since"] is None
            assert state["remaining_active_seconds"] == 4.0

            app.presentation_hidden = False
            controller._interrupt_host.refresh_decision_clocks()
            assert app.target.id in controller._answerable_decision_by_session
            clock.advance(1)
            shown = controller.pending_decision_projection(app.target.id)
            assert shown.remaining_active_seconds == 3.0
        finally:
            controller._cancel_pending_decisions_for_session(app.target.id)
            await asyncio.wait_for(pending, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("later_kind", ("skill_install", "skill_script"))
async def test_buddy_typed_mixed_head_blocks_later_or_other_owner_resolution(
    later_kind,
):
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        first = asyncio.create_task(
            asyncio.to_thread(_request_retained_round, app, "approval", app.target.id)
        )
        pending = [first]
        try:
            await until(
                lambda: app.controller.pending_decision_projection(app.target.id)
            )
            later = asyncio.create_task(
                asyncio.to_thread(
                    _request_retained_round, app, later_kind, app.target.id
                )
            )
            pending.append(later)
            host = app.controller._interrupt_host
            await until(lambda: host.head_round_payload(later_kind, app.target.id))
            modal.refresh_projection()
            head = app.controller.pending_decision_projection(app.target.id)
            later_id = host.head_round_payload(later_kind, app.target.id)["request_id"]
            decision = False if later_kind == "skill_install" else (False, False)
            assert set(modal.coordinator.decision_payloads(binding)) == {"approval"}
            assert not modal.coordinator.resolve_decision(
                binding, later_kind, later_id, decision
            )
            assert not modal.coordinator.resolve_decision(
                BuddyBinding.for_session(app.other),
                "approval",
                head.decision_id,
                {"write_file": "deny"},
            )
            assert not modal.coordinator.resolve_decision(
                binding, "approval", "missing", {"write_file": "deny"}
            )
            assert modal.coordinator.resolve_decision(
                binding, "approval", head.decision_id, {"write_file": "deny"}
            )
            assert await asyncio.wait_for(first, 3) == {"write_file": "deny"}
            await until(
                lambda: (
                    app.controller.pending_decision_projection(
                        app.target.id
                    ).decision_id
                    == later_id
                )
            )
            modal.refresh_projection()
            assert modal.coordinator.resolve_decision(
                binding, later_kind, later_id, decision
            )
            await asyncio.wait_for(later, 3)
            app.target.conversation_binding_revision += 1
            assert not modal.coordinator.resolve_decision(
                binding, later_kind, later_id, decision
            )
            assert app.store.active_session_id == app.other.id
        finally:
            app.controller.begin_shutdown()
            await asyncio.wait_for(asyncio.gather(*pending), 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary", ("console_overlap", "render_failure", "rebind", "finishing")
)
async def test_buddy_clock_claim_keeps_render_and_owner_boundaries(
    boundary, monkeypatch
):
    from Tests.UI.test_console_headless_approval import _DecisionClock
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation
    from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard

    app = Harness()
    clock = _DecisionClock()
    app.controller.decision_monotonic_clock = clock
    app.controller.mcp_approval_timeout_seconds = lambda: 5.0
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        pending = asyncio.create_task(
            asyncio.to_thread(_request_retained_round, app, "approval", app.target.id)
        )
        try:
            await until(
                lambda: app.controller.pending_decision_projection(app.target.id)
            )
            modal.refresh_projection()
            head = app.controller.pending_decision_projection(app.target.id)
            assert not app.controller.set_answerable_decision(
                app.target.id, head.decision_id
            )
            clock.advance(1.0)
            if boundary == "console_overlap":
                # Exercise the real Console claim API; its independent rendering
                # gate is covered by the adjacent runtime-router controls.
                app.controller.switch_session(app.target.id)
                assert app.controller.set_answerable_decision(
                    app.target.id, head.decision_id
                )
                modal.on_screen_suspend()
                clock.advance(1.0)
                assert (
                    app.controller.pending_decision_projection(
                        app.target.id
                    ).remaining_active_seconds
                    == 3.0
                )
                app.controller.set_answerable_decision(app.target.id, None)
            elif boundary == "render_failure":

                def fail_render(*args, **kwargs):
                    raise RuntimeError("card render failed")

                monkeypatch.setattr(
                    modal.query_one(ChatApprovalCard), "set_batch", fail_render
                )
                with pytest.raises(RuntimeError, match="card render failed"):
                    modal.refresh_projection()
                modal._timer.pause()
            elif boundary == "rebind":
                app.target.conversation_binding_revision += 1
                assert not modal.coordinator.resolve_decision(
                    binding, "approval", head.decision_id, {"write_file": "allow_once"}
                )
                app.controller.expire_pending_decisions()
            else:
                with app.controller._approval_state_lock:
                    app.controller._parked_approval_payloads[head.decision_id][
                        "phase"
                    ] = "finishing"
                modal.refresh_projection()
                assert modal.query_one(ChatApprovalCard).display
                assert not modal.coordinator.resolve_decision(
                    binding, "approval", head.decision_id, {"write_file": "allow_once"}
                )
            remaining = app.controller.pending_decision_projection(
                app.target.id
            ).remaining_active_seconds
            assert remaining == (3.0 if boundary == "console_overlap" else 4.0)
            clock.advance(600.0)
            assert app.controller.expire_pending_decisions() == ()
            assert not pending.done()
        finally:
            app.controller.begin_shutdown()
            await asyncio.wait_for(pending, 3)


@pytest.mark.asyncio
async def test_buddy_send_targets_bound_session_and_survives_modal_close():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(100, 36)) as pilot:
        opener = app.query_one(Input)
        opener.focus()
        base = app.screen
        binding = BuddyBinding.for_session(app.target)
        other_attachment = pending_image()
        app.store.add_pending_attachment(app.other.id, other_attachment)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        modal.query_one("#buddy-reply", TextArea).load_text("Directed reply")
        modal.query_one("#buddy-send", Button).press()
        await until(app.gateway.started.is_set)
        assert app.store.active_session_id == app.other.id
        assert app.other.draft == "Unrelated Console draft"
        assert app.store.pending_attachments(app.other.id) == [other_attachment]
        assert (
            app.store.messages_for_session(app.target.id)[0].content == "Directed reply"
        )
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is base)
        assert app.controller.in_flight_run_count() == 1
        assert app.focused is opener
        app.gateway.never_release.set()
        await until(lambda: app.controller.in_flight_run_count() == 0)
        assert (
            app.store.messages_for_session(app.target.id)[-1].content == "partialnever"
        )
        assert not app.store.messages_for_session(app.other.id)


@pytest.mark.asyncio
async def test_buddy_drafts_and_approval_use_exact_binding():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        modal.query_one("#buddy-reply", TextArea).load_text("Keep this draft")
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        assert modal.query_one("#buddy-reply", TextArea).text == "Keep this draft"
        pending = asyncio.create_task(
            asyncio.to_thread(
                app.controller.request_mcp_approvals,
                [_pending_call()],
                session_id=app.target.id,
            )
        )
        try:
            from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import (
                ChatApprovalCard,
            )

            card = modal.query_one(ChatApprovalCard)
            await until(lambda: card.display)
            round_id = app.controller._interrupt_host.head_round_payload(
                "approval", app.target.id
            )["round_id"]
            # A forged round belonging to the other conversation never resolves.
            assert (
                modal.coordinator.resolve_decision(
                    binding, "approval", "wrong-round", {}
                )
                is False
            )
            card.post_message(
                ChatApprovalCard.ApprovalDecided({"c1": "deny"}, round_id=round_id)
            )
            await asyncio.wait_for(pending, 3)
            assert app.store.active_session_id == app.other.id
        finally:
            if not pending.done():
                app.controller.begin_shutdown()
                await pending


@pytest.mark.asyncio
async def test_closed_owner_does_not_fall_back_or_start_microphone():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        app.store.close_session(app.target.id)
        modal = open_buddy_conversation(app, binding)
        await pilot.pause()
        assert modal.query_one("#buddy-send", Button).disabled
        assert modal.query_one("#buddy-mic", Button).disabled
        assert app.store.active_session_id == app.other.id


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ("question", "skill_install", "skill_script"))
async def test_buddy_existing_decision_cards_resolve_only_the_bound_round(kind):
    from Tests.Chat.test_console_ask_user_round import _questions
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation
    from tldw_chatbook.Widgets.Chat_Widgets.chat_question_card import ChatQuestionCard
    from tldw_chatbook.Widgets.Chat_Widgets.chat_task_cards import ChatTaskCards
    from tldw_chatbook.Widgets.Chat_Widgets.skill_install_confirm_card import (
        SkillInstallConfirmCard,
    )
    from tldw_chatbook.Widgets.Chat_Widgets.skill_script_confirm_card import (
        SkillScriptConfirmCard,
    )

    app = Harness()
    async with app.run_test(size=(100, 36)) as pilot:
        setattr(app.controller, "set_pending_" + kind, lambda payload: None)
        requests = {
            "question": lambda: app.controller.request_user_questions(
                _questions(), session_id=app.target.id
            ),
            "skill_install": lambda: app.controller.request_skill_install_confirm(
                "https://example.com/skill", session_id=app.target.id
            ),
            "skill_script": lambda: app.controller.request_skill_script_confirm(
                {"skill_name": "Demo", "script_path": "demo.py"},
                session_id=app.target.id,
            ),
        }
        pending = asyncio.create_task(asyncio.to_thread(requests[kind]))
        try:
            # Registration comes before the payload is parked (TASK-48718).
            await until(
                lambda: (
                    app.controller._interrupt_host.head_round_payload(
                        kind, app.target.id
                    )
                    is not None
                )
            )
            binding = BuddyBinding.for_session(app.target)
            modal = open_buddy_conversation(app, binding, allow_voice=False)
            await pilot.pause()
            modal.refresh_projection()
            payload = app.controller._interrupt_host.head_round_payload(
                kind, app.target.id
            )
            request_id = payload["request_id"]
            assert not modal.coordinator.resolve_decision(
                BuddyBinding.for_session(app.other), kind, request_id, False
            )
            if kind == "question":
                card = modal.query_one(ChatQuestionCard)
                event = ChatTaskCards.QuestionAnswered([], request_id)
            elif kind == "skill_install":
                card = modal.query_one(SkillInstallConfirmCard)
                event = SkillInstallConfirmCard.InstallDecided(False, request_id)
            else:
                card = modal.query_one(SkillScriptConfirmCard)
                event = SkillScriptConfirmCard.ScriptDecided(False, False, request_id)
            assert card.display
            card.post_message(event)
            await asyncio.wait_for(pending, 3)
            assert app.store.active_session_id == app.other.id
        finally:
            if not pending.done():
                app.controller.begin_shutdown()
                await pending


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ("question", "skill_install", "skill_script"))
async def test_explicit_buddy_retains_headless_decisions_after_close(kind):
    from Tests.Chat.test_console_ask_user_round import _questions
    from Tests.UI.test_console_headless_approval import _DecisionClock
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    clock = _DecisionClock()
    app.controller.decision_monotonic_clock = clock
    app.controller.skill_install_confirm_timeout_seconds = lambda: 5.0
    app.controller.skill_script_confirm_timeout_seconds = lambda: 5.0
    async with app.run_test(size=(100, 36)) as pilot:
        assert app.console_runtime.view is None
        if kind == "question":
            assert app.controller.set_pending_question is None
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)

        def request(session_id):
            if kind == "question":
                return app.controller.request_user_questions(
                    _questions(), session_id=session_id
                )
            if kind == "skill_install":
                return app.controller.request_skill_install_confirm(
                    "https://example.com/skill", session_id=session_id
                )
            return app.controller.request_skill_script_confirm(
                {"skill_name": "Demo", "script_path": "demo.py"}, session_id=session_id
            )

        if kind == "question":
            # No-view questions still require the exact retained Buddy target.
            assert request(app.other.id) == {"answered": False, "reason": "cancelled"}
        else:
            # ADR-336's domain routers retain hidden skills, never authorize
            # execution or consume a finite allowance just by being installed.
            sibling = asyncio.create_task(asyncio.to_thread(request, app.other.id))
            try:
                await until(
                    lambda: app.controller.pending_decision_projection(app.other.id)
                )
                head = app.controller.pending_decision_projection(app.other.id)
                assert head.decision_type == kind
                assert app.controller._answerable_decision_by_session == {}
                clock.advance(600.0)
                assert app.controller.expire_pending_decisions() == ()
                current = app.controller.pending_decision_projection(app.other.id)
                assert current.decision_id == head.decision_id
                assert current.remaining_active_seconds == 5.0
                assert not sibling.done()
            finally:
                app.controller._cancel_pending_decisions_for_session(app.other.id)
                result = await asyncio.wait_for(sibling, 3)
                assert result == (
                    False
                    if kind == "skill_install"
                    else {"allow": False, "remember": False}
                )
        pending = asyncio.create_task(asyncio.to_thread(request, app.target.id))
        try:
            await until(
                lambda: (
                    kind in modal.coordinator.decision_payloads(binding)
                    or pending.done()
                )
            )
            assert not pending.done()
            reopened = open_buddy_conversation(app, binding, allow_voice=False)
            await pilot.pause()
            payload = reopened.coordinator.decision_payloads(binding)[kind]
            decision = (
                []
                if kind == "question"
                else (False, False)
                if kind == "skill_script"
                else False
            )
            assert reopened.coordinator.resolve_decision(
                binding, kind, payload["request_id"], decision
            )
            await asyncio.wait_for(pending, 3)
            assert app.store.active_session_id == app.other.id
            app.target.conversation_binding_revision += 1
            assert not app.controller._interrupt_host.has_retained_decision_target(
                app.target.id
            )
        finally:
            if not pending.done():
                app.controller.begin_shutdown()
                await pending


@pytest.mark.asyncio
async def test_draft_follows_same_conversation_canonical_binding():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    app.target.ephemeral = False
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        modal.query_one("#buddy-reply", TextArea).load_text("Keep this private draft")
        await pilot.pause()
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        app.target.persisted_conversation_id = "now-saved"
        canonical = BuddyBinding.for_session(app.target)
        reopened = open_buddy_conversation(app, canonical, allow_voice=False)
        await pilot.pause()
        assert (
            reopened.query_one("#buddy-reply", TextArea).text
            == "Keep this private draft"
        )
        assert app.store.active_session_id == app.other.id


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ("deleted", "profile"))
async def test_saved_load_revalidates_after_io_without_selecting(monkeypatch, change):
    import tldw_chatbook.Chat.console_conversation_hydration as hydration
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    record = {"id": "saved-conversation", "runtime_backend": "local", "title": "Saved"}
    app.local_chat_conversation_service = SimpleNamespace(
        get_conversation_metadata=lambda _: record
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def load(_app, target):
        assert target == "saved-conversation"
        started.set()
        await release.wait()
        return {"conversation": record, "roots": []}

    monkeypatch.setattr(hydration, "load_console_conversation_tree", load)
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding(
            "conversation",
            "saved:saved-conversation",
            conversation_id="saved-conversation",
        )
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await started.wait()
        if change == "deleted":
            record["deleted"] = True
        else:
            app.chachanotes_db = object()
        release.set()
        await until(lambda: not modal.coordinator.restoring)
        await pilot.pause()
        assert modal.coordinator.resolve(binding) is None
        assert app.store.active_session_id == app.other.id
        assert len(app.store.sessions()) == 2
        assert not app.gateway.started.is_set()


@pytest.mark.asyncio
async def test_failed_cold_bootstrap_keeps_explicit_console_recovery(monkeypatch):
    import tldw_chatbook.Chat.console_launch_wake as wake
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    app.console_runtime.set_chat_store(None)
    app.console_runtime.set_chat_controller(None)
    app.local_chat_conversation_service = SimpleNamespace(
        get_conversation_metadata=lambda _: {"runtime_backend": "local"}
    )
    monkeypatch.setattr(wake, "_ensure_launch_runtime", lambda _app: None)
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding(
            "conversation", "saved:available", conversation_id="available"
        )
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await until(lambda: not modal.coordinator.restoring)
        await pilot.pause()
        assert modal.query_one("#buddy-send", Button).disabled
        assert not modal.query_one("#buddy-open-console", Button).disabled
        assert "Open Console" in modal.coordinator.notices[binding]
        assert not app.gateway.started.is_set()


@pytest.mark.asyncio
async def test_concurrent_saved_loader_retains_the_exact_buddy_decision_owner(
    monkeypatch,
):
    import tldw_chatbook.Chat.console_conversation_hydration as hydration
    from Tests.Chat.test_console_ask_user_round import _questions
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    conversation_id = "concurrent-saved"
    record = {"id": conversation_id, "runtime_backend": "local", "title": "Saved"}
    app.local_chat_conversation_service = SimpleNamespace(
        get_conversation_metadata=lambda _: record
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def load(_app, target):
        assert target == conversation_id
        started.set()
        await release.wait()
        return {"conversation": record, "roots": []}

    monkeypatch.setattr(hydration, "load_console_conversation_tree", load)
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding(
            "conversation", "saved:" + conversation_id, conversation_id=conversation_id
        )
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await started.wait()
        restored = app.store.create_session(ephemeral=False, activate=False)
        app.store.rebind_persisted_conversation(restored.id, conversation_id)
        release.set()
        await until(lambda: not modal.coordinator.restoring)
        await pilot.pause()
        assert modal.coordinator.resolve(binding) is restored
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        pending = asyncio.create_task(
            asyncio.to_thread(
                app.controller.request_user_questions,
                _questions(),
                session_id=restored.id,
            )
        )
        try:
            await until(
                lambda: (
                    "question" in modal.coordinator.decision_payloads(binding)
                    or pending.done()
                )
            )
            assert not pending.done()
            reopened = open_buddy_conversation(app, binding, allow_voice=False)
            await pilot.pause()
            payload = reopened.coordinator.decision_payloads(binding)["question"]
            assert reopened.coordinator.resolve_decision(
                binding, "question", payload["request_id"], []
            )
            await asyncio.wait_for(pending, 3)
            assert app.store.active_session_id == app.other.id
        finally:
            if not pending.done():
                app.controller.begin_shutdown()
                await pending


@pytest.mark.asyncio
async def test_dictation_finishes_into_reviewable_draft_without_sending():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()

    class Voice:
        discarded = False

        def start(self, **kwargs):
            assert app.buddy_speech_coordinator.queue.state.input_active

        def stop_and_transcribe(self):
            return "Dictated words"

        def discard(self):
            self.discarded = True

    voice = Voice()
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding)
        modal.coordinator.voice_factory = lambda **kwargs: voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        mic.press()
        await until(lambda: str(mic.label) == "Finish dictation")
        mic.press()
        await until(lambda: modal.coordinator.drafts.get(binding) == "Dictated words")
        await until(
            lambda: modal.query_one("#buddy-reply", TextArea).text == "Dictated words"
        )
        assert voice.discarded
        assert not app.buddy_speech_coordinator.queue.state.input_active
        assert not app.gateway.started.is_set()


@pytest.mark.asyncio
async def test_buddy_cancels_model_preparation_and_ignores_late_notice():
    from tldw_chatbook.Chat.console_voice_input import (
        VoiceModelPreparing,
        WARMUP_MESSAGE,
        WARMUP_MESSAGE_FIRST_RUN,
        WARMUP_STILL_PREPARING_MESSAGE,
    )
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    show_quiet_notice, release, discarded, finished = (threading.Event() for _ in range(4))
    release_retry = threading.Event()
    voices = []
    discard_threads = []

    class Voice:
        def __init__(self, *, on_event):
            self.on_event = on_event
            voices.append(self)

        def start(self, *, on_buffer_limit):
            if self is not voices[0]:
                self.on_event(self, VoiceModelPreparing(WARMUP_MESSAGE))
                release_retry.wait(15)
                return
            self.on_event(self, VoiceModelPreparing(WARMUP_MESSAGE_FIRST_RUN))
            show_quiet_notice.wait(15)
            self.on_event(self, VoiceModelPreparing(WARMUP_STILL_PREPARING_MESSAGE))
            release.wait(15)
            self.on_event(self, VoiceModelPreparing("Late preparation notice"))
            on_buffer_limit()
            finished.set()

        def discard(self):
            if self is voices[0]:
                discard_threads.append(threading.get_ident())
                discarded.set()

    app = Harness()
    async with app.run_test(size=(60, 20)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = Voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        notice = modal.query_one("#buddy-reply-notice", Static)
        draft = modal.query_one("#buddy-reply", TextArea)
        draft.load_text("Keep this draft")
        await pilot.pause()
        mic.press()

        try:
            await until(lambda: str(notice.renderable) == WARMUP_MESSAGE_FIRST_RUN)
            assert WARMUP_MESSAGE_FIRST_RUN in notice.render_line(0).text
            assert str(mic.label) == "Cancel dictation"
            assert mic.region.bottom <= app.size.height
            assert not mic.disabled

            show_quiet_notice.set()
            await until(lambda: str(notice.renderable) == WARMUP_STILL_PREPARING_MESSAGE)
            assert WARMUP_STILL_PREPARING_MESSAGE in notice.render_line(0).text
            mic.press()
            await until(discarded.is_set)
            assert discard_threads[0] != threading.get_ident()
            assert str(notice.renderable) == (
                "Dictation cancelled. Model preparation may continue in the "
                "background. Quit to stop it."
            )
            assert str(mic.label) == "Dictate"
            assert modal.coordinator.voice_status(modal) == "idle"
            assert not release.is_set()
            await until(lambda: not app.buddy_speech_coordinator.queue.state.input_active)

            mic.press()
            await until(lambda: str(notice.renderable) == WARMUP_MESSAGE)
            release.set()
            await until(finished.is_set)
            await pilot.pause()
            modal.refresh_projection(force=False)
            assert str(notice.renderable) == WARMUP_MESSAGE
            assert str(mic.label) == "Cancel dictation"
            assert app.buddy_speech_coordinator.queue.state.input_active

            release_retry.set()
            await until(lambda: str(mic.label) == "Finish dictation")
            assert str(notice.renderable) == ""
            assert draft.text == "Keep this draft"
            assert not app.gateway.started.is_set()
        finally:
            show_quiet_notice.set()
            release.set()
            release_retry.set()


@pytest.mark.asyncio
async def test_painted_buddy_cancel_retires_capture_after_startup(monkeypatch):
    from tldw_chatbook.Chat.console_voice_input import (
        VoiceModelPreparing,
        WARMUP_CANCELLED_MESSAGE,
        WARMUP_MESSAGE_FIRST_RUN,
    )
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    return_from_start = threading.Event()
    discarded = threading.Event()
    transcribed = threading.Event()

    class Voice:
        def __init__(self, *, on_event):
            self.on_event = on_event

        def start(self, **kwargs):
            self.on_event(self, VoiceModelPreparing(WARMUP_MESSAGE_FIRST_RUN))
            assert return_from_start.wait(15)

        def stop_and_transcribe(self):
            transcribed.set()
            return "Unwanted words"

        def discard(self):
            discarded.set()

    app = Harness()
    async with app.run_test(size=(60, 20)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = Voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        notice = modal.query_one("#buddy-reply-notice", Static)
        draft = modal.query_one("#buddy-reply", TextArea)
        draft.load_text("Keep this draft")
        await pilot.pause()
        mic.press()

        try:
            await until(lambda: str(notice.renderable) == WARMUP_MESSAGE_FIRST_RUN)
            await until(lambda: not mic.has_class("-active"))
            modal._timer.pause()
            return_from_start.set()
            await until(lambda: modal.coordinator.voice_status(modal) == "recording")
            assert str(mic.label) == "Cancel dictation"
            assert "Cancel dictation" in mic.render_line(0).text

            # A refresh can even land between posting Pressed and its delivery.
            press = mic.press

            def press_then_refresh():
                pressed = press()
                modal.refresh_projection()
                return pressed

            monkeypatch.setattr(mic, "press", press_then_refresh)
            assert await pilot.click(mic)
            await until(discarded.is_set)
            await pilot.pause()
            assert not transcribed.is_set()
            assert str(notice.renderable) == WARMUP_CANCELLED_MESSAGE
            assert draft.text == "Keep this draft"
            assert not app.gateway.started.is_set()
        finally:
            return_from_start.set()


@pytest.mark.asyncio
async def test_buddy_dictation_retry_waits_for_local_microphone_release():
    from tldw_chatbook.Chat.console_voice_input import (
        VoiceModelPreparing,
        WARMUP_MESSAGE_FIRST_RUN,
    )
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    return_from_start = threading.Event()
    release_entered = threading.Event()
    release_microphone = threading.Event()
    voices = []

    class Voice:
        def __init__(self, *, on_event):
            self.on_event = on_event
            self.discards = 0
            self.microphone_open = False
            voices.append(self)

        def start(self, **kwargs):
            self.microphone_open = True
            if self is voices[0]:
                self.on_event(self, VoiceModelPreparing(WARMUP_MESSAGE_FIRST_RUN))
                assert return_from_start.wait(15)

        def discard(self):
            self.discards += 1
            if self is voices[0] and self.discards == 1:
                release_entered.set()
                assert release_microphone.wait(15)
            self.microphone_open = False

    app = Harness()
    async with app.run_test(size=(60, 20)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = Voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        notice = modal.query_one("#buddy-reply-notice", Static)
        mic.press()

        try:
            await until(lambda: str(notice.renderable) == WARMUP_MESSAGE_FIRST_RUN)
            starter = next(
                worker for worker in app.workers if worker.name == "_start_voice"
            )
            mic.press()
            await until(release_entered.is_set)
            assert str(mic.label) == "Dictate"
            assert modal.coordinator.voice_status(modal) == "idle"
            assert voices[0].microphone_open

            mic.press()
            await pilot.pause()
            assert len(voices) == 1
            assert str(notice.renderable) == (
                "The microphone is still being released. Try again in a moment."
            )

            return_from_start.set()
            await starter.wait()
            assert voices[0].discards == 1
            release_microphone.set()
            await until(lambda: not app.buddy_speech_coordinator.queue.state.input_active)
            assert not voices[0].microphone_open
            mic.press()
            await until(lambda: str(mic.label) == "Finish dictation")
            assert len(voices) == 2
        finally:
            return_from_start.set()
            release_microphone.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cleanup_fails", "expected_notice"),
    (
        (
            False,
            "Speech model preparation is still finishing. Nothing was recorded. "
            "Try again when ready, or quit to stop background work.",
        ),
        (
            True,
            "Speech model cleanup failed. Nothing was recorded. "
            "Quit and restart the app before trying again.",
        ),
    ),
    ids=("pending", "cleanup-failed"),
)
async def test_buddy_dictation_retry_explains_retained_model(
    monkeypatch, cleanup_fails, expected_notice
):
    from Tests.Chat.test_console_voice_input import _WarmableService
    from tldw_chatbook.Chat import console_voice_input as voice_input
    from tldw_chatbook.UI.Console_Modules.dictation import (
        ConsoleStreamingDictationSession,
    )
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    entered = threading.Event()
    release = threading.Event()

    class HeldTranscriber:
        def transcribe_buffer(self, **kwargs):
            entered.set()
            assert release.wait(15)
            return {"text": ""}

        def cleanup(self):
            if cleanup_fails:
                raise RuntimeError("private native failure")

    monkeypatch.setattr(voice_input, "_MODEL_PREPARATION_ADMISSION", threading.Lock())
    monkeypatch.setattr(voice_input, "_ACTIVE_MODEL_PREPARATION", None)
    monkeypatch.setattr(voice_input, "_WARMED_MODELS", set())
    monkeypatch.setattr(voice_input, "probe", lambda: voice_input.Availability(True))
    monkeypatch.setattr(
        voice_input,
        "resolve",
        lambda: voice_input.EffectiveConfig(
            provider="faster-whisper",
            model="test-model",
            language="en",
            configured_provider="faster-whisper",
            was_overridden=False,
        ),
    )
    monkeypatch.setattr(voice_input, "warm_before_capture_enabled", lambda: True)
    monkeypatch.setattr(voice_input, "download_progress_probe", lambda: None)
    first = _WarmableService(transcriber=HeldTranscriber())
    retry = _WarmableService()
    services = iter((first, retry))

    def make_voice(*, on_event):
        return ConsoleStreamingDictationSession(
            on_event=on_event, service_factory=lambda **kwargs: next(services)
        )

    app = Harness()
    work = None
    async with app.run_test(size=(60, 20)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = make_voice
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        notice = modal.query_one("#buddy-reply-notice", Static)
        mic.press()

        try:
            await until(entered.is_set)
            work = voice_input._ACTIVE_MODEL_PREPARATION
            await until(
                lambda: str(notice.renderable)
                in (voice_input.WARMUP_MESSAGE_FIRST_RUN, voice_input.WARMUP_MESSAGE)
            )
            mic.press()
            await until(lambda: not app.buddy_speech_coordinator.queue.state.input_active)
            assert str(notice.renderable) == voice_input.WARMUP_CANCELLED_MESSAGE
            if cleanup_fails:
                release.set()
                await until(lambda: work.cleanup_failed)

            mic.press()
            await pilot.pause()
            await until(
                lambda: str(notice.renderable)
                not in ("", voice_input.WARMUP_CANCELLED_MESSAGE)
            )
            assert str(notice.renderable) == expected_notice
            assert not first.started
            assert not retry.started
        finally:
            release.set()
            if work is not None:
                await asyncio.to_thread(work.thread.join, 5)
                assert not work.thread.is_alive()


@pytest.mark.asyncio
async def test_buddy_dictation_start_keeps_other_errors_private():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    class Voice:
        def __init__(self, **kwargs):
            pass

        def start(self, **kwargs):
            raise RuntimeError("Speech model cleanup failed. Private device detail.")

        def discard(self):
            pass

    app = Harness()
    async with app.run_test(size=(60, 20)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = Voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        notice = modal.query_one("#buddy-reply-notice", Static)
        modal.query_one("#buddy-mic", Button).press()
        await until(lambda: str(notice.renderable))
        assert str(notice.renderable) == (
            "Microphone capture could not start. Check Console voice settings."
        )


@pytest.mark.asyncio
async def test_closing_buddy_discards_microphone_and_ignores_late_result():
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()

    class Voice:
        discarded = False

        def start(self, **kwargs):
            pass

        def discard(self):
            self.discarded = True

    voice = Voice()
    async with app.run_test(size=(90, 28)) as pilot:
        modal = open_buddy_conversation(app, BuddyBinding.for_session(app.target))
        modal.coordinator.voice_factory = lambda **kwargs: voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        modal.query_one("#buddy-mic", Button).press()
        await until(lambda: modal.coordinator.voice_status(modal) == "recording")
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        await until(lambda: voice.discarded)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal", ("attachment", "repurposed", "deleted", "busy", "command")
)
async def test_buddy_refuses_unseen_input_and_unavailable_owners(refusal):
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(80, 24)) as pilot:
        if refusal == "deleted":
            app.target.ephemeral = False
            app.target.persisted_conversation_id = "deleted-conversation"
            app.local_chat_conversation_service = SimpleNamespace(
                get_conversation_metadata=lambda _: None
            )
        binding = BuddyBinding.for_session(app.target)
        if refusal == "attachment":
            app.store.add_pending_attachment(app.target.id, pending_image())
        elif refusal == "repurposed":
            app.target.conversation_binding_revision += 1
        elif refusal == "busy":
            app.controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING), session_id=app.target.id
            )
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        reply = "/new" if refusal == "command" else "Do not redirect me"
        modal.coordinator.request_send(binding, reply)
        await until(lambda: binding not in modal.coordinator.submitting)
        assert modal.coordinator.notices[binding]
        assert modal.coordinator.drafts[binding] == reply
        assert not app.gateway.started.is_set()
        assert not app.store.messages_for_session(app.other.id)
        if refusal == "attachment":
            assert (
                app.store.pending_attachments(app.target.id)[0].data == b"private-image"
            )
        assert not modal.query("#buddy-mic")
        assert modal.query_one("#buddy-close").region.bottom <= app.size.height


@pytest.mark.asyncio
@pytest.mark.parametrize("late_phase", ("starting", "transcribing"))
async def test_late_voice_completion_after_close_cannot_change_the_draft(late_phase):
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    gate = threading.Event()
    started = threading.Event()

    class Voice:
        discards = 0

        def start(self, **kwargs):
            if late_phase == "starting":
                started.set()
                gate.wait(5)

        def stop_and_transcribe(self):
            started.set()
            gate.wait(5)
            return "late private speech"

        def discard(self):
            self.discards += 1

    voice = Voice()
    app = Harness()
    async with app.run_test(size=(90, 28)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding)
        modal.coordinator.voice_factory = lambda **kwargs: voice
        modal.coordinator.voice_availability = lambda: SimpleNamespace(ok=True)
        await pilot.pause()
        modal.query_one("#buddy-reply", TextArea).load_text("Keep typed words")
        await pilot.pause()
        mic = modal.query_one("#buddy-mic", Button)
        mic.press()
        if late_phase == "transcribing":
            await until(lambda: str(mic.label) == "Finish dictation")
            mic.press()
        await until(started.is_set)
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        # The discard runs in the modal's on_unmount, after the pop (review
        # r15ti-rev1: asserting right after the pop was flaky).
        await until(lambda: voice.discards)
        gate.set()
        await pilot.pause(0.1)
        assert modal.coordinator.drafts[binding] == "Keep typed words"
        assert not app.gateway.started.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", (False, True))
@private_profile_test
async def test_real_console_buddy_send_preserves_both_durable_console_drafts(
    request: pytest.FixtureRequest, monkeypatch, tmp_path, saved
):
    wait = partial(until, seconds=REAL_CONSOLE_WAIT_SECONDS)
    from Tests.UI.test_console_native_chat_flow import (
        _configure_native_ready_console,
        _ReadyResolutionGateway,
        _select_llamacpp_console,
    )
    from Tests.UI.test_console_screen_reuse import (
        _boot_settled,
        _press_until_screen,
    )
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.config import save_settings_to_cli_config
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation
    from tldw_chatbook.Widgets.Console import ConsoleComposerBar

    # The stalled stream_chat gateway observes draft ownership on the native
    # streaming path; the default agent bridge has a separate execution seam.
    assert save_settings_to_cli_config(
        {
            "first_run": {"setup_completed": True},
            "splash_screen": {"enabled": False},
            "model_catalog": {"auto_refresh_enabled": False},
            "console": {"agent_runtime": False},
        }
    )

    class Gateway(_ReadyResolutionGateway):
        started = threading.Event()
        release = threading.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "reply"
            while not self.release.is_set():
                await asyncio.sleep(0.01)

        async def aclose(self):
            pass

    gateway = Gateway()
    app = TldwCli()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    async with app.run_test(size=(170, 48)) as pilot:
        await _boot_settled(app, pilot)
        await _press_until_screen(pilot, "ctrl+2", "ChatScreen")
        console = app.screen
        await _select_llamacpp_console(console)
        controller = console._ensure_console_chat_controller()
        target = controller.store.ensure_session()
        binding = BuddyBinding.for_session(target)
        reply = "Same durable Console draft"
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft(reply)
        target.draft = reply
        other = controller.new_session()
        await console._sync_native_console_chat_ui()
        # The composer must belong to `other` before it is typed into; else
        # leaving Console banks this text into `target` (review r15ti-rev1).
        await wait(lambda: console._console_visible_draft_session_id == other.id)
        composer.load_draft("Unrelated visible composer")
        other.draft = "Unrelated visible composer"
        await _press_until_screen(pilot, "ctrl+1", "HomeScreen")
        prior_workspace = controller.store.workspace_context.active_workspace_id
        if saved:
            conversation_id = app.local_chat_conversation_service.create_conversation(
                title="Unloaded saved conversation",
                runtime_backend="local",
                scope_type="global",
            )
            # A saved Console turn carries its durable Library policy; a raw
            # legacy Chat row is deliberately refused by the commit guard.
            controller.store.persistence.console_library_policy_repository.insert(
                conversation_id,
                controller.store.session_library_policy_candidate(target.id),
            )
            app.chachanotes_db.add_message(
                {
                    "conversation_id": conversation_id,
                    "sender": "user",
                    "role": "user",
                    "content": "Earlier saved message",
                }
            )
            binding = BuddyBinding(
                "conversation",
                "saved:" + conversation_id,
                conversation_id=conversation_id,
            )
            assert binding.resolve_session(controller.store.sessions()) is None
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        try:
            if saved:
                await wait(lambda: modal.coordinator.resolve(binding) is not None)
                target = modal.coordinator.resolve(binding)
                target.draft = reply
                assert target.persisted_conversation_id == conversation_id
                assert (
                    controller.store.messages_for_session(target.id)[0].content
                    == "Earlier saved message"
                )
                assert (
                    controller.store.workspace_context.active_workspace_id
                    == prior_workspace
                )
            # Restore completion publishes the owner before the next visible
            # projection enables Send. Wait for the action a user can perform.
            await wait(lambda: not modal.query_one("#buddy-send", Button).disabled)
            modal.query_one("#buddy-reply", TextArea).load_text(reply)
            modal.query_one("#buddy-send", Button).press()
            coordinator = modal.coordinator
            await wait(
                lambda: binding in coordinator.submitting or coordinator.notices.get(binding)
            )
            await until(
                lambda: gateway.started.is_set() or binding not in coordinator.submitting,
                seconds=COLD_HOME_SEND_SECONDS,
            )
            assert gateway.started.is_set(), coordinator.notices.get(binding)
            assert target.persisted_conversation_id
            assert modal.coordinator.resolve(binding) is target
            assert target.draft == reply
            assert other.draft == "Unrelated visible composer"
            assert composer.draft_text() == "Unrelated visible composer"
            assert controller.store.active_session_id == other.id
            modal.query_one("#buddy-close", Button).press()
            await wait(lambda: type(app.screen).__name__ == "HomeScreen")
            assert controller.in_flight_run_count() == 1
            gateway.release.set()
            await wait(lambda: controller.in_flight_run_count() == 0)
            assert target.draft == reply
            assert not controller.store.messages_for_session(other.id)
            reopened = open_buddy_conversation(
                app, BuddyBinding.for_session(target), allow_voice=False
            )
            await pilot.pause()
            reopened.query_one("#buddy-open-console", Button).press()
            await wait(lambda: app.screen.__class__.__name__ == "ChatScreen")
            await wait(
                lambda: (
                    controller.store.active_session_id == target.id
                    and composer.draft_text() == reply
                )
            )
        finally:
            gateway.release.set()
            await controller.shutdown()


@pytest.mark.asyncio
@private_profile_test
async def test_cold_home_saved_buddy_bootstraps_only_after_explicit_open(
    request: pytest.FixtureRequest, monkeypatch, tmp_path
):
    wait = partial(until, seconds=COLD_HOME_SEND_SECONDS)
    from Tests.UI.test_console_native_chat_flow import (
        _configure_native_ready_console,
        _ReadyResolutionGateway,
    )
    from Tests.UI.test_console_screen_reuse import _boot_settled
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_library_policy import (
        ConsoleAssistantLibraryAccess,
        ConsoleAutoRetrieve,
        ConsoleLibraryPolicyCandidate,
    )
    from tldw_chatbook.config import save_settings_to_cli_config
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    assert save_settings_to_cli_config(
        {
            "first_run": {"setup_completed": True},
            "splash_screen": {"enabled": False},
            "model_catalog": {"auto_refresh_enabled": False},
            "general": {"default_tab": "home"},
        }
    )

    class Gateway(_ReadyResolutionGateway):
        started = threading.Event()

        async def stream_chat(self, resolution, messages, **kwargs):
            self.started.set()
            yield "Cold reply"

        async def aclose(self):
            pass

    gateway = Gateway()
    app = TldwCli()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    async with app.run_test(size=(150, 45)) as pilot:
        await _boot_settled(app, pilot)
        assert app.screen.__class__.__name__ == "HomeScreen"
        runtime = app.console_runtime
        assert runtime.chat_store is None and runtime.chat_controller is None
        conversation_id = app.local_chat_conversation_service.create_conversation(
            title="Cold saved Console", runtime_backend="local", scope_type="global"
        )
        ChatPersistenceService(
            app.chachanotes_db
        ).console_library_policy_repository.insert(
            conversation_id,
            ConsoleLibraryPolicyCandidate(
                ConsoleAutoRetrieve.NEVER, ConsoleAssistantLibraryAccess.BLOCKED
            ),
        )
        app.chachanotes_db.add_message(
            {
                "conversation_id": conversation_id,
                "sender": "assistant",
                "role": "assistant",
                "content": "Saved result to review",
            }
        )
        binding = BuddyBinding(
            "conversation", "saved:" + conversation_id, conversation_id=conversation_id
        )
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        try:
            await wait(lambda: modal.coordinator.resolve(binding) is not None)
            await wait(lambda: not modal.query_one("#buddy-send", Button).disabled)
            store = runtime.chat_store
            target = modal.coordinator.resolve(binding)
            assert store.active_session_id is None
            assert (
                store.messages_for_session(target.id)[0].content
                == "Saved result to review"
            )
            modal.query_one("#buddy-reply", TextArea).load_text("Follow up from Home")
            modal.query_one("#buddy-send", Button).press()
            await wait(gateway.started.is_set)
            modal.query_one("#buddy-close", Button).press()
            await wait(lambda: app.screen.__class__.__name__ == "HomeScreen")
            assert store.active_session_id is None
            assert runtime.view is None
            await wait(lambda: runtime.chat_controller.in_flight_run_count() == 0)
            from Tests.Chat.test_console_ask_user_round import _questions

            for kind in ("question", "approval"):
                controller = runtime.chat_controller
                assert controller.set_pending_question is None
                assert controller._ask_user_wiring(target.id)
                if kind == "question":
                    pending = asyncio.create_task(
                        asyncio.to_thread(
                            controller.request_user_questions,
                            _questions(),
                            session_id=target.id,
                        )
                    )
                else:
                    pending = asyncio.create_task(
                        asyncio.to_thread(
                            controller.request_mcp_approvals,
                            [_pending_call()],
                            session_id=target.id,
                        )
                    )
                try:
                    # pending_total() counts the registration, which comes
                    # before the card payload is parked (TASK-48718).
                    await wait(
                        lambda kind=kind, pending=pending: (
                            kind in modal.coordinator.decision_payloads(binding)
                            or pending.done()
                        )
                    )
                    assert not pending.done()
                    reopened = open_buddy_conversation(app, binding, allow_voice=False)
                    await pilot.pause()
                    payload = reopened.coordinator.decision_payloads(binding)[kind]
                    assert reopened.coordinator.resolve_decision(
                        binding,
                        kind,
                        payload.get("request_id") or payload.get("round_id"),
                        [] if kind == "question" else {"c1": "deny"},
                    )
                    await asyncio.wait_for(pending, 3)
                    reopened.query_one("#buddy-close", Button).press()
                    await wait(lambda: app.screen.__class__.__name__ == "HomeScreen")
                    assert store.active_session_id is None
                finally:
                    if not pending.done():
                        controller.begin_shutdown()
                        await pending
        finally:
            if runtime.chat_controller is not None:
                await runtime.chat_controller.shutdown()


@pytest.mark.asyncio
async def test_recorder_buffer_callback_runs_on_textual_app_thread():
    from tldw_chatbook.UI.Navigation.buddy_conversation import (
        BuddyConversationCoordinator,
        _VoiceCapture,
    )

    app = Harness()
    callback = []
    threads = []
    finished = asyncio.Event()

    class Recorder:
        def start(self, *, on_buffer_limit):
            callback.append(on_buffer_limit)

        def discard(self):
            pass

    class Speech:
        async def wait_silent(self):
            pass

    async with app.run_test():
        coordinator = BuddyConversationCoordinator(app)
        binding = BuddyBinding.for_session(app.target)
        owner = object()
        capture = _VoiceCapture(binding, app.target, Recorder(), "", Speech())
        coordinator._voices[owner] = capture

        def finish(callback_owner, callback_capture):
            assert callback_owner is owner
            assert callback_capture is capture
            threads.append(threading.get_ident())
            finished.set()

        coordinator._request_voice_finish = finish
        await coordinator._start_voice(owner, capture)
        await asyncio.to_thread(callback[0])
        await asyncio.wait_for(finished.wait(), 2)
        assert threads == [threading.get_ident()]
        assert capture.status == "recording"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase", ["tree", "attachments", "cursor", "continuations", "generation"]
)
@pytest.mark.parametrize("change", [False, True])
async def test_saved_buddy_bulk_reads_allow_loop_progress_and_recheck_owner(
    tmp_path, monkeypatch, phase, change
):
    from tldw_chatbook.Chat.chat_conversation_scope_service import (
        ChatConversationScopeService,
    )
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    db = CharactersRAGDB(tmp_path / "restore.db", "buddy-restore")
    local = ChatConversationService(db)
    target = local.create_conversation(
        title="Saved", runtime_backend="local", scope_type="global"
    )
    db.add_message(
        {
            "conversation_id": target,
            "sender": "user",
            "role": "user",
            "content": "Saved input",
        }
    )
    app = Harness()
    app.chachanotes_db = db
    app.local_chat_conversation_service = local
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=local, server_service=None
    )
    persistence = ChatPersistenceService(db)
    app.store.persistence = persistence
    service, name = {
        "tree": (local, "get_conversation_tree"),
        "attachments": (db, "get_attachments_for_messages"),
        "cursor": (db, "get_conversation_active_cursor"),
        "continuations": (db, "get_messages_for_conversation"),
        "generation": (persistence, "get_generation_metadata_for_messages"),
    }[phase]
    original = getattr(service, name)
    entered, release = threading.Event(), threading.Event()
    reads = []
    main_thread = threading.get_ident()

    def delayed(*args, **kwargs):
        reads.append(threading.get_ident())
        entered.set()
        assert release.wait(3), "bulk read blocked the event loop"
        return original(*args, **kwargs)

    monkeypatch.setattr(service, name, delayed)
    closed = []
    close = db.close_connection

    def close_worker():
        close()
        closed.append((threading.get_ident(), getattr(db._local, "conn", None)))

    monkeypatch.setattr(db, "close_connection", close_worker)
    published = []
    restore = app.store.restore_persisted_session

    def restore_on_app(**kwargs):
        published.append(threading.get_ident())
        return restore(**kwargs)

    monkeypatch.setattr(app.store, "restore_persisted_session", restore_on_app)
    try:
        async with app.run_test():
            binding = BuddyBinding(
                "conversation", "saved:" + target, conversation_id=target
            )
            modal = open_buddy_conversation(app, binding, allow_voice=False)
            await until(entered.is_set)
            assert reads == [reads[0]] and reads[0] != main_thread
            assert not published
            if change:
                app.chachanotes_db = object()
            release.set()
            await until(lambda: not modal.coordinator.restoring)
            if change:
                assert modal.coordinator.resolve(binding) is None
                assert not published
            else:
                restored = modal.coordinator.resolve(binding)
                assert restored is not None
                assert published == [main_thread]
                assert (
                    app.store.messages_for_session(restored.id)[0].content
                    == "Saved input"
                )
            assert app.store.active_session_id == app.other.id
            assert any(
                thread != main_thread and connection is None
                for thread, connection in closed
            )
            assert db.get_conversation_by_id(target)["id"] == target
            assert len(reads) == 1 and reads[0] != main_thread
    finally:
        release.set()
        db.close_connection()


@pytest.mark.asyncio
async def test_deferred_transcript_scroll_after_close_keeps_draft(monkeypatch):
    from tldw_chatbook.UI.Navigation.buddy_conversation import open_buddy_conversation

    app = Harness()
    async with app.run_test(size=(100, 36)) as pilot:
        binding = BuddyBinding.for_session(app.target)
        modal = open_buddy_conversation(app, binding, allow_voice=False)
        await pilot.pause()
        modal.query_one("#buddy-reply", TextArea).load_text("Retain after close")
        await pilot.pause()
        callbacks = []
        original_after_refresh = modal.call_after_refresh
        monkeypatch.setattr(modal, "call_after_refresh", callbacks.append)
        modal._last_transcript = None
        modal.refresh_projection()
        assert callbacks == [modal._scroll_latest]
        monkeypatch.setattr(modal, "call_after_refresh", original_after_refresh)
        modal.query_one("#buddy-close", Button).press()
        await until(lambda: app.screen is not modal)
        await pilot.pause()
        assert not modal._visible
        assert not list(modal.query("#buddy-conversation-body"))
        callbacks[0]()
        await pilot.pause()
        assert modal.coordinator.drafts[binding] == "Retain after close"
        assert app.store.active_session_id == app.other.id
        assert app.other.draft == "Unrelated Console draft"
        assert not app.gateway.started.is_set()
