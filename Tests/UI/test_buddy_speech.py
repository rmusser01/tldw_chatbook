"""App-owned named speech follows trusted sources without activating Console."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Persona_Buddy.interaction import BuddyBinding
from tldw_chatbook.UI.Navigation.buddy_speech import BuddySpeechCoordinator
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership

pytestmark = pytest.mark.bootstrap_profile

DESTINATION = "sha256:" + "b" * 64


class Handler:
    def __init__(self):
        self.spoken = []
        self.destination = SimpleNamespace(
            fingerprint=DESTINATION,
            provider_label="Configured TTS",
            sanitized_destination="https://speech.example",
            charges_may_apply=True,
        )
        self.resolving = None

    async def resolve_console_speech_destination(self, *_args):
        if self.resolving is not None:
            await self.resolving.wait()
        return self.destination

    async def speak_guarded_utterance(self, text, **kwargs):
        assert kwargs["validator"]()
        assert kwargs["expected_destination_fingerprint"] == DESTINATION
        self.spoken.append(text)
        return True


def setup():
    store = ConsoleChatStore()
    session = store.create_session(title="Research", ephemeral=True)
    message = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="Owned response"
    )
    other = store.create_session(ephemeral=True)
    handler = Handler()
    app = SimpleNamespace(audio_output=AudioOutputOwnership(), app_config={})
    # The real runtime and controller: a stand-in with an attribute the class
    # never had kept every test here green while speech never worked.
    app.console_runtime = ConsoleRuntime(app)
    app.console_runtime.set_chat_store(store)
    app.console_runtime.set_chat_controller(
        ConsoleChatController(
            store=store,
            provider_gateway=SimpleNamespace(),
            hook_permissions_accessor=app.console_runtime.ensure_hook_permissions,
        )
    )

    async def ensure():
        return handler

    app._ensure_tts_handler = ensure
    return app, store, session, other, message, handler


@pytest.mark.asyncio
async def test_hidden_named_reply_uses_consent_and_does_not_select_or_acknowledge():
    app, store, owner, other, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == ["Research. Owned response"]
        assert store.active_session_id == other.id
        assert not owner.speech_preferences.auto_speak
    finally:
        await speech.aclose()


async def wait_until(condition):
    """Wait for app-owned polling (one tick a second) to reach a state."""
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_background_poll_speaks_with_the_real_console_runtime():
    app, store, owner, _, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await wait_until(lambda: handler.spoken or speech.notice)
        assert handler.spoken == ["Research. Owned response"]
        assert speech.notice == ""
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_disposed_runtime_queues_no_speech():
    app, store, owner, _, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    await app.console_runtime.dispose()
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == [] and speech.queue.state.queued == 0
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_unavailable_notice_clears_once_a_later_poll_succeeds(monkeypatch):
    """A workspace's first poll raises while its saved results still load."""
    from tldw_chatbook.UI.Navigation.buddy_workspace import BuddyWorkspaceCoordinator

    app, *_ = setup()
    loading = True

    async def snapshot(_self):
        if loading:
            raise ValueError("Loading saved results.")
        return "Workspace", ()

    monkeypatch.setattr(BuddyWorkspaceCoordinator, "snapshot", snapshot)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding("workspace", "workspace"), True)
    try:
        await wait_until(lambda: "unavailable" in speech.notice)
        loading = False
        await wait_until(lambda: speech.notice == "")
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_a_failed_poll_keeps_the_instruction_the_user_still_needs(monkeypatch):
    app, _store, owner, *_ = setup()
    speech = BuddySpeechCoordinator(app)
    refresh, polls = speech.refresh, 0

    async def flaky():
        nonlocal polls
        polls += 1
        if polls == 2:
            raise RuntimeError("transient")
        await refresh()

    monkeypatch.setattr(speech, "refresh", flaky)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await wait_until(lambda: "Confirm" in speech.notice)
        await wait_until(lambda: polls >= 4)
        assert speech.needs_consent
        assert "Confirm" in speech.notice
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_hiding_and_showing_the_buddy_does_not_repeat_a_reply():
    app, store, owner, other, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    binding = BuddyBinding.for_session(owner)
    speech = BuddySpeechCoordinator(app)

    async def show(shown, enabled=True):
        speech.configure(shown, enabled)
        await speech.refresh()
        await speech.queue.wait_idle()

    try:
        await show(binding)
        assert len(handler.spoken) == 1
        await show(binding, False)
        await show(binding)
        assert len(handler.spoken) == 1
        store.append_message(
            owner.id, role=ConsoleMessageRole.ASSISTANT, content="A newer reply"
        )
        await show(binding)
        assert len(handler.spoken) == 2
        await show(BuddyBinding.for_session(other))
        await show(binding)
        assert len(handler.spoken) == 3, "a changed binding starts clean"
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_a_reply_cut_off_by_a_rename_is_spoken_when_shown_again():
    app, store, owner, _, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    binding = BuddyBinding.for_session(owner)
    speaking = asyncio.Event()

    async def endless(text, **_kwargs):
        handler.spoken.append(text)
        speaking.set()
        await asyncio.Event().wait()

    speak, handler.speak_guarded_utterance = handler.speak_guarded_utterance, endless
    speech = BuddySpeechCoordinator(app)
    speech.configure(binding, True)
    try:
        await speech.refresh()
        await speaking.wait()
        owner.title = "Renamed"
        await speech.refresh()  # drops the snapshot that has the old title
        await speech.queue.wait_idle()
        handler.speak_guarded_utterance = speak
        speech.configure(binding, False)
        speech.configure(binding, True)
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == [
            "Research. Owned response",
            "Renamed. Owned response",
        ]
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_a_changed_profile_starts_clean():
    app, store, owner, _, _, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    binding = BuddyBinding.for_session(owner)
    speech = BuddySpeechCoordinator(app)
    try:
        for database in (None, object()):
            app.chachanotes_db = database
            speech.configure(binding, True)
            await speech.refresh()
            await speech.queue.wait_idle()
        assert len(handler.spoken) == 2
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_confirming_a_destination_speaks_only_what_was_refused():
    app, store, owner, _, _, handler = setup()
    app.call_from_thread = lambda callback, *args: callback(*args)
    app.push_screen = lambda _modal, decided: decided(True)
    store.confirm_auto_speak_destination(owner.id, DESTINATION)

    async def speak(text, **_kwargs):
        handler.spoken.append(text)
        return True

    handler.speak_guarded_utterance = speak
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    settle = None
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == ["Research. Owned response"]
        handler.destination.fingerprint = "sha256:" + "c" * 64
        settle = await ROUNDS["skill_install"][0](app, owner.id)
        await speech.refresh()
        await speech.queue.wait_idle()
        assert speech.needs_consent and len(handler.spoken) == 1
        speech.request_consent()
        await speech._consent_task
        await speech.queue.wait_idle()
        assert not speech.needs_consent
        assert len(handler.spoken) == 2
        assert handler.spoken[1].startswith("Research. Approval is needed.")
    finally:
        if settle is not None:
            await settle()
        await speech.aclose()


@pytest.mark.asyncio
async def test_showing_the_buddy_again_still_asks_for_a_missing_consent():
    app, _store, owner, *_ = setup()
    binding = BuddyBinding.for_session(owner)
    speech = BuddySpeechCoordinator(app)
    try:
        for enabled in (True, False, True):
            speech.configure(binding, enabled)
            await speech.refresh()
            await speech.queue.wait_idle()
            assert speech.needs_consent is enabled
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_no_destination_consent_means_no_synthesis_or_background_modal():
    app, _store, owner, _, _, handler = setup()
    app.push_screen = lambda *_args: pytest.fail(
        "Background speech must not steal focus"
    )
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == []
        assert speech.needs_consent
        assert owner.speech_preferences.consent_destination is None
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_explicit_consent_revalidates_changed_destination_before_speech():
    app, _, owner, _, _, handler = setup()
    callbacks = []
    app.push_screen = lambda screen, callback: callbacks.append(callback)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        speech.request_consent()
        await asyncio.sleep(0)
        handler.destination = SimpleNamespace(fingerprint="sha256:" + "c" * 64)
        callbacks[0](True)
        await speech._consent_task
        assert handler.spoken == []
        assert "changed" in speech.notice
    finally:
        await speech.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["assistant", "close", "profile", "binding", "content", "newer_audio"]
)
async def test_owner_revalidated_after_destination_await(change):
    app, store, owner, other, message, handler = setup()
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    handler.resolving = asyncio.Event()
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if change == "assistant":
            owner.assistant_id = "different"
        elif change == "close":
            store.close_session(owner.id)
        elif change == "profile":
            app.console_runtime = None
        elif change == "content":
            store.update_message_content(message.id, "Edited while preparing speech")
        elif change == "newer_audio":
            app.audio_output.begin_intent()
        else:
            speech.configure(BuddyBinding.for_session(other), True)
        handler.resolving.set()
        await speech.queue.wait_idle()
        assert handler.spoken == []
    finally:
        await speech.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["version", "is_active", "deleted"])
async def test_persona_revision_and_retirement_revoke_queued_speech(change):
    app, store, owner, _, _, handler = setup()
    record = {"id": "persona", "version": 1, "is_active": True}
    owner.assistant_kind, owner.assistant_id = "persona", "persona"
    app.local_character_persona_service = SimpleNamespace(
        get_persona_profile=lambda _id: dict(record)
    )
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    handler.resolving = asyncio.Event()
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        record[change] = {"version": 2, "is_active": False, "deleted": True}[change]
        handler.resolving.set()
        await speech.queue.wait_idle()
        assert handler.spoken == []
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_speech_controls_only_change_presentation():
    from textual.widgets import Button

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_speech_controls import (
        BuddySpeechControls,
    )

    app, _, owner, _, _, _ = setup()
    speech = BuddySpeechCoordinator(app)
    speech.enabled = True
    ui = App()
    async with ui.run_test(size=(80, 24)) as pilot:
        await ui.screen.mount(BuddySpeechControls(speech))
        ui.query_one("#buddy-speech-pause", Button).press()
        await pilot.pause()
        assert speech.queue.state.paused
        ui.query_one("#buddy-speech-mute", Button).press()
        await pilot.pause()
        assert speech.queue.state.muted
        assert not owner.speech_preferences.auto_speak
    await speech.aclose()


@pytest.mark.asyncio
async def test_rebind_dismisses_owned_destination_confirmation_without_consent():
    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Widgets.Console.console_auto_speak_consent import (
        AutoSpeakConsentModal,
    )

    app, _, owner, other, _, handler = setup()
    ui = App()
    ui.audio_output = app.audio_output
    ui.app_config = app.app_config
    ui.console_runtime = app.console_runtime
    ui._ensure_tts_handler = app._ensure_tts_handler
    speech = BuddySpeechCoordinator(ui)
    async with ui.run_test() as pilot:
        speech.configure(BuddyBinding.for_session(owner), True)
        await speech.refresh()
        await speech.queue.wait_idle()
        speech.request_consent()
        await pilot.pause()
        assert isinstance(ui.screen, AutoSpeakConsentModal)
        speech.configure(BuddyBinding.for_session(other), True)
        await pilot.pause()
        assert not isinstance(ui.screen, AutoSpeakConsentModal)
        assert speech._consents == set() and handler.spoken == []
        await speech.aclose()


@pytest.mark.asyncio
async def test_workspace_questions_precede_named_results_and_never_acknowledge(
    monkeypatch,
):
    from tldw_chatbook.Persona_Buddy.inbox import BuddyInboxEntry
    from tldw_chatbook.UI.Navigation.buddy_workspace import BuddyWorkspaceCoordinator

    app, store, owner, other, message, handler = setup()
    owner.workspace_id = other.workspace_id = "workspace"
    other.title = "Questions"
    for session in (owner, other):
        store.confirm_auto_speak_destination(session.id, DESTINATION)
    receipt = SimpleNamespace(activity_id="receipt", assistant_message_id=message.id)
    receipts = [receipt]
    app.console_runtime._activity_receipts = SimpleNamespace(
        unseen_snapshot=lambda: tuple(receipts)
    )
    host = app.console_runtime.chat_controller._interrupt_host
    event = threading.Event()
    host.registries["question"]["round"] = {"event": event}
    host.park_round_payload(
        "question",
        "round",
        {
            "round_id": "round",
            "session_id": other.id,
            "questions": [{"question": "Which source should I use?"}],
        },
    )
    rows = (
        BuddyInboxEntry(
            "result",
            owner.title,
            "results",
            "Done",
            BuddyBinding.for_session(owner),
            ("receipt",),
        ),
        BuddyInboxEntry(
            "question",
            other.title,
            "needs_you",
            "Question",
            BuddyBinding.for_session(other),
        ),
    )

    async def snapshot(_self):
        await asyncio.sleep(0)
        return "Workspace", rows

    monkeypatch.setattr(BuddyWorkspaceCoordinator, "snapshot", snapshot)
    speech = BuddySpeechCoordinator(app)
    speech.queue.pause()
    speech.configure(BuddyBinding("workspace", "workspace"), True)
    try:
        await speech.refresh()
        speech.queue.resume()
        await speech.queue.wait_idle()
        assert handler.spoken == [
            "Questions. Your response is needed. Which source should I use?",
            "Research. Owned response",
        ]
        assert receipts == [receipt] and not event.is_set()
        assert store.active_session_id == other.id
    finally:
        await speech.aclose()


async def arm_hook_review(app, session_id, generation=1):
    """Publish a real initial hook review; return the call that settles it."""
    runtime = app.console_runtime
    host = runtime.chat_controller._interrupt_host
    review = asyncio.create_task(
        runtime.request_initial_hook_review(
            session_id,
            "review",
            generation,
            runtime.ensure_hook_permissions().snapshot(),
        )
    )
    await wait_until(lambda: "review" in host.registries["hook_review"])

    async def settle():
        host.cancel_hook_reviews(session_id)
        await review

    return settle


def arm_round(kind, request, **arguments):
    """Arm a real blocking confirm by calling the controller's own method."""

    async def arm(app, session_id):
        controller = app.console_runtime.chat_controller
        controller.set_pending_decision = lambda _payload: None
        setattr(controller, f"set_pending_{kind}", lambda _payload: None)
        if kind == "chat_create":
            parked = controller._parked_chat_create_payloads
            rounds = controller._pending_chat_create_rounds
        else:
            host = controller._interrupt_host
            parked, rounds = host.payloads[kind], host.registries[kind]
        confirm = asyncio.create_task(
            asyncio.to_thread(
                getattr(controller, request), **arguments, session_id=session_id
            )
        )
        await wait_until(lambda: parked or confirm.done())
        assert not confirm.done(), "the round was refused before it was armed"

        async def settle():
            for state in list(rounds.values()):
                state["event"].set()
            await confirm

        return settle

    return arm


APPROVAL = "Decisions. Approval is needed. Open the Buddy or Console to review the request."
CONSOLE_ONLY = "Decisions. Approval is needed. Open Console to review the request."
ROUNDS = {
    "approval": (
        arm_round(
            "approval",
            "request_mcp_approvals",
            pending=[MCPPendingCall("mcp__x", "srv", "secret", "Srv", {}, "ask")],
        ),
        APPROVAL,
    ),
    "skill_install": (
        arm_round(
            "skill_install", "request_skill_install_confirm", url="https://secret"
        ),
        APPROVAL,
    ),
    "skill_script": (
        arm_round(
            "skill_script",
            "request_skill_script_confirm",
            payload={"skill_name": "secret"},
        ),
        APPROVAL,
    ),
    "worktree_merge": (
        arm_round(
            "worktree_merge",
            "request_worktree_merge_confirm",
            payload={"run_id": "secret"},
        ),
        APPROVAL,
    ),
    "question": (
        arm_round(
            "question",
            "request_user_questions",
            questions=[{"question": "Which one?", "options": []}],
        ),
        "Decisions. Your response is needed. Which one?",
    ),
    "chat_create": (
        arm_round(
            "chat_create",
            "request_chat_create_confirm",
            payload={"tool": "fork_chat", "title": "secret", "opening_prompt": "go"},
        ),
        CONSOLE_ONLY,
    ),
    "hook_review": (arm_hook_review, CONSOLE_ONLY),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ROUNDS)
async def test_every_decision_kind_is_announced_once_and_only_while_live(kind):
    arm, announcement = ROUNDS[kind]
    app, store, _, owner, _, handler = setup()
    owner.title = "Decisions"  # a conversation with no reply to speak
    app.call_from_thread = lambda callback, *args: callback(*args)
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    settle = await arm(app, owner.id)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        await speech.refresh()
        await speech.queue.wait_idle()
        await speech.refresh()
        await speech.queue.wait_idle()
        assert handler.spoken == [announcement]
        speech.queue.reset()
        speech.queue.pause()
        await speech.refresh()
        assert speech.queue.state.queued == 1
        await settle()
        speech.queue.resume()
        await speech.queue.wait_idle()
        assert len(handler.spoken) == 1, "a settled decision was announced"
    finally:
        await settle()
        await speech.aclose()


@pytest.mark.asyncio
async def test_a_second_review_of_the_same_turn_is_announced_again():
    app, store, _, owner, _, handler = setup()
    app.call_from_thread = lambda callback, *args: callback(*args)
    store.confirm_auto_speak_destination(owner.id, DESTINATION)
    speech = BuddySpeechCoordinator(app)
    speech.configure(BuddyBinding.for_session(owner), True)
    try:
        for generation in (1, 2):  # production reuses the turn id
            settle = await arm_hook_review(app, owner.id, generation)
            await speech.refresh()
            await speech.queue.wait_idle()
            await settle()
            assert len(handler.spoken) == generation
    finally:
        await speech.aclose()


@pytest.mark.asyncio
async def test_speech_status_poll_repaints_only_when_the_copy_changes():
    """TASK-35028: the 0.5 s self-poll rewrote unchanged status copy every
    tick; the gate compares the last-written copy instead."""
    from textual.widgets import Static

    from Tests.UI.consolidated_css import ConsolidatedCSSApp as App
    from tldw_chatbook.Widgets.Persona_Widgets.buddy_speech_controls import (
        BuddySpeechControls,
    )

    app, _, owner, _, _, _ = setup()
    speech = BuddySpeechCoordinator(app)
    speech.enabled = True
    ui = App()
    async with ui.run_test(size=(80, 24)) as pilot:
        controls = BuddySpeechControls(speech)
        await ui.screen.mount(controls)
        await pilot.pause()
        status = ui.query_one("#buddy-speech-status", Static)
        calls = []
        original_update = status.update

        def counting_update(*args, **kwargs):
            calls.append(args)
            return original_update(*args, **kwargs)

        status.update = counting_update
        controls.refresh_state()   # idle queue -> "Buddy speech enabled"
        painted_once = len(calls)
        controls.refresh_state()
        controls.refresh_state()
        assert len(calls) == painted_once, "unchanged queue state must not repaint"
        speech.queue.pause()
        controls.refresh_state()
        assert len(calls) == painted_once + 1
        assert "Speech paused" in str(status.renderable)
    await speech.aclose()
