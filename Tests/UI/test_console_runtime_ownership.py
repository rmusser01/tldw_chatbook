"""Ownership and LIFETIME pins for the app-owned Console runtime (task-15860).

`test_console_runtime_is_the_single_construction_site` pins the ownership
move: if a later change re-adds a `ConsoleChatStore(...)` or
`ConsoleChatController(...)` anywhere but `Chat/console_runtime.py`, the app
stops being the owner and Design A quietly loses its premise.

The rest pin the lifetime landing. `test_second_console_visit_reuses_the_
runtime` **replaces** Task 1's `test_second_console_visit_gets_a_new_
runtime`, which asserted the opposite and whose docstring said it must be
rewritten here rather than deleted -- that is the whole reason it existed.

`test_a_terminal_run_state_after_leaving_does_not_reach_the_dead_screen` is
this landing's defect red for the attach/detach seam. Before the seam
existed, every screen-owned hook slot stayed bound to the unmounted
`ChatScreen` (Task 0's P3 measured five of them still bound and none
raising), so a run settling after the navigation called straight into a
dead view.
"""

from __future__ import annotations

import ast
import asyncio
import copy
from dataclasses import fields
import gc
import inspect
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
from textual.events import Key

from Tests.app_module_patches import set_app_global
from Tests.conftest import _close_database_instance
from Tests.UI.app_factory import (
    _build_test_app,
    persist_seeded_config,
)
from Tests.UI.console_fixture_ownership import owned_console_apps  # noqa: F401
from Tests.UI.pump_probe import pump_runs
from Tests.UI.test_console_fleet_wake_wiring import _attach_real_dbs
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _wait_for_selector
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleProviderSelection,
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_runtime import (
    CONSOLE_RUNTIME_ATTR,
    CONSOLE_VIEW_HOOK_SLOTS,
    ConsoleRuntime,
)
from tldw_chatbook.Chat.console_turn_context import (
    ConsoleTurnConfigurationSnapshot,
    ConsoleTurnCustodyRequest,
)
from tldw_chatbook.Chat.console_scratch_space import ConsoleScratchSpaceManager
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Persona_Buddy.console_adapter import PersonaBuddyConsoleAdapter
from tldw_chatbook.Persona_Buddy.controller import PersonaBuddyController
from tldw_chatbook.UI.Console_Modules.fleet import (
    ConsoleFleetLifecycleController,
)
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console.console_composer_bar import (
    ConsoleComposerBar,
    classify_console_raw_draft,
)
from tldw_chatbook.Widgets.Console import ProjectInstructionSetupResult
from Tests.Chat.console_controller_factory import bind_runtime_app


@pytest.fixture(autouse=True)
def _register_runtime_database_owners(monkeypatch, owned_console_apps):  # noqa: F811 - pytest fixture dependency
    """Retire attached test databases after their captured runtime settles.

    Args:
        monkeypatch: Restore only this module's attachment binding.
        owned_console_apps: Register exact databases with the existing finalizer.

    Returns:
        The existing exact-owner registration callback for injected test rigs.
    """
    original = _attach_real_dbs

    def attach_owned_database(app, tmp_path):
        result = original(app, tmp_path)
        owned_console_apps(app.console_runtime, app.chachanotes_db)
        return result

    monkeypatch.setitem(globals(), "_attach_real_dbs", attach_owned_database)
    return owned_console_apps


#: Constructor calls that must exist in exactly one place: the runtime.
#: `ConsoleProviderGateway(` is deliberately NOT here -- the Personas
#: preview controller builds its own, unrelated to the Console runtime
#: (`UI/Persona_Modules/personas_preview_controller.py`).
_RUNTIME_OWNED_CONSTRUCTIONS = ("ConsoleChatStore", "ConsoleChatController")

_SANCTIONED_FOREIGN_SITES: dict[str, tuple[str, ...]] = {}

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "tldw_chatbook"
_RUNTIME_MODULE = "tldw_chatbook/Chat/console_runtime.py"

_VIEW_HOOK_OWNERSHIP = {
    "response_rules_changed": "view-projection",
    "prepare_view": "view-projection",
    "present_results": "view-projection",
    "present_confirmation": "view-projection",
    "is_answerable": "view-projection",
    "on_settled": "view-projection",
    "_chat_dictionary_applier": "app-owned-domain",
    "_world_info_applier": "app-owned-domain",
    "_rag_capture_provider": "runtime-custody",
    "_default_session_settings": "app-owned-domain",
    "_library_provider_factory": "app-owned-domain",
    "_global_user_display_name": "app-owned-domain",
    "_turn_context_provider": "frozen-request",
    "on_submission_accepted": "runtime-custody",
    "on_queued_submission_accepted": "app-owned-domain",
    "prompt_history": "app-owned-domain",
    "set_pending_approval": "view-projection",
    "set_pending_decision": "runtime-projection-router",
    "park_pending_approval": "view-projection",
    "notify_run_outcome": "view-projection",
    "notify_run_failure": "view-projection",
    "follow_watchlists_operations": "view-projection",
    "set_task_panel": "view-projection",
    "set_pending_question": "view-projection",
    "update_pending_approval_summary": "view-projection",
    "approval_feedback_changed": "view-projection",
    "set_pending_skill_install": "runtime-projection-router",
    "set_pending_skill_script": "runtime-projection-router",
    # TASK-32873: a real SLOT (CONSOLE_VIEW_HOOK_SLOTS since the
    # run-hooks PR), so it must classify view-projection like every other
    # slot; the router kinds name non-slot router seams.
    "set_pending_worktree_merge": "view-projection",
    "set_pending_chat_create": "view-projection",
    "complete_agent_chat_create": "view-projection",
    "wake_user_priority_probe": "view-projection",
    "wake_conversation_in_view": "view-projection",
    "on_scope_flushed": "view-projection",
    "delivery_ui_hook": "view-projection",
    "project_project_instruction_binding": "runtime-projection-router",
    "project_project_instruction_dispatch": "runtime-projection-router",
    "dismiss_project_instruction_decision": "runtime-projection-router",
    # TASK-33620.7: the runtime asks the attached view to redraw the active
    # chat's staged evidence after a release or a chat switch.
    "staged_evidence": "runtime-projection-router",
}


@pytest.mark.unit
def test_console_runtime_owns_one_screen_free_persona_buddy_sink():
    """The app-owned runtime, not a screen, retains the trusted sink."""
    app = type("App", (), {})()
    app.persona_buddy_controller = PersonaBuddyController()
    runtime = ConsoleRuntime(app)

    assert isinstance(runtime.persona_buddy_sink, PersonaBuddyConsoleAdapter)
    assert runtime.persona_buddy_sink is runtime.persona_buddy_sink
    assert "view" not in vars(runtime.persona_buddy_sink)


@pytest.mark.unit
def test_console_runtime_reuses_one_scratch_manager_across_console_visits():
    runtime = ConsoleRuntime(type("App", (), {})())
    first = runtime.scratch_spaces

    runtime.detach_view(None)

    assert runtime.scratch_spaces is first


@pytest.mark.unit
def test_runtime_owned_custody_tracks_only_lifetime_handles():
    """Custody is not a second controller run-state or queue store."""
    runtime = ConsoleRuntime(type("App", (), {})())

    request = ConsoleTurnCustodyRequest(
        turn_id="turn-ownership",
        session_id="session-ownership",
        draft="draft",
        configuration=ConsoleTurnConfigurationSnapshot.capture(
            session_id="session-ownership",
            provider_selection=ConsoleProviderSelection(provider="openai"),
        ),
    )
    record = runtime._register_custody(request)

    assert {field.name for field in fields(ConsoleTurnCustodyRequest)} == {
        "turn_id",
        "session_id",
        "draft",
        "configuration",
        "attachment_ids",
        "staged_evidence_launch",
        "input_origin",
        "command_id",
        "command_inputs",
        "one_shot_prefill",
        "one_shot_prefill_revision",
        "reasoning_prefill",
        "reasoning_prefill_target",
        "draft_revision",
        # The agent picked for this prompt, and that pick's revision (TASK-41282).
        "target_definition_id",
        "target_revision",
        # Exact input and attachment witnesses for the originating composer.
        "_pressed_inputs",
        "_pressed_stash",
        "_pressed_attachment_generation",
        "_recovery_user_origin",
    }
    assert request.input_origin == "composer"
    assert request.command_id is None
    private_witnesses = {
        "command_inputs",
        "_pressed_inputs",
        "_pressed_stash",
        "_pressed_attachment_generation",
        "_recovery_user_origin",
    }
    for request_field in fields(ConsoleTurnCustodyRequest):
        if request_field.name in private_witnesses:
            assert request_field.repr is False
            assert getattr(request, request_field.name) is None
    assert {field.name for field in fields(type(record))} == {
        "turn_id",
        "session_id",
        "request",
        "inputs",
        "task",
        # TASK-32873: the record carries the archive reservation handle.
        "archive_conversation_id",
        # Exact issuing handles for same-slot receipt promotion and cleanup.
        "store",
        "received_claim",
        "received_intent",
    }
    assert {field.name for field in fields(type(record.inputs))} == {
        "attachments",
        "attachments_transferred",
        "staged_evidence_revision",
        "durable_accepted",
    }
    assert not {
        "run_state",
        "queue_state",
        "terminal_state",
        "stream_state",
    } & set(vars(runtime))


def test_runtime_staged_evidence_release_is_exactly_revision_fenced() -> None:
    """A durable A cannot clear a newer launch B staged during capture."""
    runtime = ConsoleRuntime(type("App", (), {})())
    launch_a = ConsoleLiveWorkLaunch.from_values(
        source="A", title="A", payload={"source": "A"}
    )
    launch_b = ConsoleLiveWorkLaunch.from_values(
        source="B", title="B", payload={"source": "B"}
    )

    revision_a = runtime.stage_console_staged_evidence(launch_a)
    captured, captured_revision, _notice = runtime.snapshot_console_staged_evidence()
    assert captured is launch_a
    assert captured_revision == revision_a

    runtime.stage_console_staged_evidence(launch_b)
    released = runtime.release_console_staged_evidence(
        launch_a,
        revision=revision_a,
        result=SimpleNamespace(context="captured context"),
    )

    current, _revision, _notice = runtime.snapshot_console_staged_evidence()
    assert released is False
    assert current is launch_b


def test_runtime_restore_staged_evidence_never_overwrites_a_newer_launch() -> None:
    """A navigation payload restores only when its revision is still current."""
    runtime = ConsoleRuntime(type("App", (), {})())
    launch_a = ConsoleLiveWorkLaunch.from_values(
        source="A", title="A", payload={"source": "A"}
    )
    launch_b = ConsoleLiveWorkLaunch.from_values(
        source="B", title="B", payload={"source": "B"}
    )

    revision_a = runtime.stage_console_staged_evidence(launch_a)
    runtime.stage_console_staged_evidence(launch_b)

    assert (
        runtime.restore_console_staged_evidence(
            launch_a, revision=revision_a, sent_source_count=None
        )
        is False
    )
    assert runtime.snapshot_console_staged_evidence()[0] is launch_b


@pytest.mark.asyncio
async def test_viewless_manual_turn_keeps_session_flag_when_publisher_is_replaced(
    monkeypatch,
) -> None:
    """Terminal success stays visible when native persistence must refuse."""
    saved: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        "tldw_chatbook.config.save_setting_to_cli_config",
        lambda section, key, value: saved.append((section, key, value)) or True,
    )
    app = type("App", (), {"app_config": {}})()
    runtime = ConsoleRuntime(app)
    store = ConsoleChatStore()
    session = store.ensure_session()
    runtime.set_chat_store(store)

    class SuccessfulController:
        prompt_queue_coordinator = SimpleNamespace(
            bind_turn_request=lambda _request, *, origin: None
        )

        async def run_prompt_chain(self, *, session_id, initial_turn):
            assert session_id == session.id
            return await initial_turn()

        async def submit_draft(self, draft, **kwargs):
            assert draft == "first successful turn"
            kwargs["custody_acceptance_hook"]()
            return SimpleNamespace(accepted=True)

        def run_state_for(self, session_id):
            assert session_id == session.id
            return ConsoleRunState(ConsoleRunStatus.COMPLETED, "done")

    controller = SuccessfulController()
    controller.store = store
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    request = ConsoleTurnCustodyRequest(
        turn_id="turn-first-send",
        session_id=session.id,
        draft="first successful turn",
        configuration=ConsoleTurnConfigurationSnapshot.capture(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(provider="openai"),
        ),
    )

    turn_id = runtime.accept_turn(request)
    await runtime.wait_for_turn(turn_id)

    assert runtime.view is None
    assert app.app_config["console"]["onboarding"]["first_send_completed"] is True
    await asyncio.wait_for(asyncio.shield(runtime._first_send_task), 30)
    assert saved == []


@pytest.mark.asyncio
async def test_viewless_first_send_is_saved_through_a_wrapped_config_writer(
    monkeypatch,
) -> None:
    """TASK-40719: a delegating wrapper around the writer keeps the save."""
    import functools
    import tomllib

    from tldw_chatbook import config

    writer = config.apply_settings_mutation_to_cli_config
    calls: list[dict] = []

    @functools.wraps(writer)
    def wrapped(mutations, **kwargs):
        calls.append(mutations)
        return writer(mutations, **kwargs)

    monkeypatch.setattr(config, "apply_settings_mutation_to_cli_config", wrapped)
    app = type("App", (), {})()
    app.app_config = {}
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    store = ConsoleChatStore()
    session = store.ensure_session()
    runtime.set_chat_store(store)

    class SuccessfulController:
        prompt_queue_coordinator = SimpleNamespace(
            bind_turn_request=lambda _request, *, origin: None
        )

        async def run_prompt_chain(self, *, session_id, initial_turn):
            return await initial_turn()

        async def submit_draft(self, draft, **kwargs):
            kwargs["custody_acceptance_hook"]()
            return SimpleNamespace(accepted=True)

        def run_state_for(self, session_id):
            return ConsoleRunState(ConsoleRunStatus.COMPLETED, "done")

    controller = SuccessfulController()
    controller.store = store
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    request = ConsoleTurnCustodyRequest(
        turn_id="turn-first-send-wrapped-writer",
        session_id=session.id,
        draft="first successful turn",
        configuration=ConsoleTurnConfigurationSnapshot.capture(
            session_id=session.id,
            provider_selection=ConsoleProviderSelection(provider="openai"),
        ),
    )

    turn_id = runtime.accept_turn(request)
    await runtime.wait_for_turn(turn_id)
    await asyncio.wait_for(asyncio.shield(runtime._first_send_task), 30)

    assert calls == [{"console.onboarding": {"first_send_completed": True}}]
    saved = tomllib.loads(Path(config._get_effective_config_path()).read_text())
    assert saved["console"]["onboarding"]["first_send_completed"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "console_value", ["corrupt", {"onboarding": "corrupt"}], ids=["console", "onboarding"]
)
async def test_first_send_repairs_a_corrupt_onboarding_value_and_still_saves(
    console_value,
) -> None:
    """TASK-42015: a non-dict ``console`` or ``onboarding`` value is replaced,
    and the flag is still set and saved, not silently skipped. The deleted
    ``ChatScreen._record_console_first_send`` test pinned this on a path no
    production code called."""
    import tomllib

    from tldw_chatbook import config

    app = type("App", (), {})()
    # A copy: the repair edits it in place, and the parameter outlives a rerun.
    app.app_config = {"console": copy.deepcopy(console_value)}
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime

    await runtime._record_successful_first_send(
        (config.current_config_identity(), app.app_config, None, None)
    )

    assert runtime._first_send_task is not None, "the first-send save was skipped"
    await asyncio.wait_for(asyncio.shield(runtime._first_send_task), 30)
    assert app.app_config["console"]["onboarding"]["first_send_completed"] is True
    saved = tomllib.loads(Path(config._get_effective_config_path()).read_text())
    assert saved["console"]["onboarding"]["first_send_completed"] is True


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_send_pressed_during_the_first_send_save_waits_and_is_sent(
    monkeypatch,
) -> None:
    """TASK-41904: the first reply's one-time onboarding save fences new
    captures while it writes. A Send pressed then met that fence in its
    synchronous intake and read "Draft or chat changed; Send again."; the
    provider never saw it. It now waits for the save, as a queued dispatch
    does, and is sent. The save is held open so the Send lands inside it."""
    from textual.widgets import Button

    from Tests.UI.test_console_native_chat_flow import (
        CapturingGateway,
        _build_console_send_test_app,
        _select_llamacpp_console,
        _wait_for_reply,
    )
    from Tests.UI.test_console_send_admission_off_pump import _record_notices
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
    )
    from tldw_chatbook import config
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.message_metadata import terminal_receipt_id_for_message

    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    # The production app wires this; a send to a saved chat consults it.
    app.local_chat_conversation_service = ChatConversationService(app.chachanotes_db)
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    saving, release = threading.Event(), threading.Event()
    writer = config.apply_settings_mutation_to_cli_config

    def held(mutations, **kwargs):
        if "console.onboarding" in mutations:
            saving.set()
            assert release.wait(30), "the test never released the save"
        return writer(mutations, **kwargs)

    monkeypatch.setattr(config, "apply_settings_mutation_to_cli_config", held)
    host = ConsoleHarness(app)
    try:
        async with host.run_test(size=(160, 48)) as pilot:
            console = host.screen_stack[-1]
            notices = _record_notices(console)
            await _wait_for_selector(console, pilot, "#console-native-composer")
            await _select_llamacpp_console(console)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            send = console.query_one("#console-send-message", Button)
            runtime = console._console_runtime()
            acknowledge = runtime.acknowledge_rendered_terminal_receipts
            seen_receipts: set[tuple[str, str]] = set()

            def record_acknowledged_receipts(rendered, **kwargs):
                acknowledged = acknowledge(rendered, **kwargs)
                seen_receipts.update(
                    pair for pair in rendered if pair[1] in acknowledged
                )
                return acknowledged

            monkeypatch.setitem(
                vars(runtime),
                "acknowledge_rendered_terminal_receipts",
                record_acknowledged_receipts,
            )
            composer.load_draft("first message")
            send.press()
            await _wait_for_reply(console, pilot)
            for _ in range(200):
                if saving.is_set():
                    break
                await pilot.pause(0.05)
            assert saving.is_set() and runtime._first_send_publishing

            composer.load_draft("second message")
            send.press()
            # Hold the save open. A Send that does not wait is admitted into
            # custody within milliseconds (and reached the provider 2.0-2.5 s
            # after the press at load 20, with the save's fence opened).
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if runtime._turn_custody or len(gateway.sent_messages) > 1 or notices:
                    break
                await pilot.pause(0.05)
            assert notices == []
            assert not runtime._turn_custody, "the Send was admitted during the save"
            assert len(gateway.sent_messages) == 1, "the Send did not wait"
            release.set()
            store = console._ensure_console_chat_store()
            chat = next(s for s in store.sessions() if s.id == store.active_session_id)

            def replies():
                return [
                    m
                    for m in store.messages_for_session(chat.id)
                    if m.role.value == "assistant" and m.status == "complete"
                ]

            def replies_seen() -> bool:
                completed = replies()
                receipts = {terminal_receipt_id_for_message(m) for m in completed}
                return (
                    len(completed) == len(receipts) == 2
                    and "" not in receipts
                    and all(
                        (chat.persisted_conversation_id, receipt) in seen_receipts
                        for receipt in receipts
                    )
                )

            # The second turn starts after the real save. Keep the Console
            # mounted until both saved replies have been rendered and acknowledged.
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not replies_seen():
                await pilot.pause(0.05)
            saved = [m.content for m in replies()]
            both_replies_seen = replies_seen()
            # Every row, so a refusal written to the transcript shows here.
            rows = [
                (m.role.value, (m.content or "")[:80])
                for m in store.messages_for_session(store.active_session_id)
            ]
    finally:
        release.set()

    assert notices == []
    assert [m[-1]["content"] for m in gateway.sent_messages] == [
        "first message",
        "second message",
    ], rows
    assert saved == ["accepted", "accepted"], rows
    assert app.app_config["console"]["onboarding"]["first_send_completed"] is True
    assert both_replies_seen, rows


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_a_tab_opened_after_the_first_reply_shows_no_setup_guidance() -> None:
    """TASK-42141 (owner decision 2026-11-21): setup guidance leaves as soon
    as the first send completes, on tabs opened later in the same ChatScreen
    visit too. The screen kept its first read of the flag for its whole life,
    and the runtime sets the flag only after the reply, so a new empty tab
    still showed the Get started card."""
    from textual.widgets import Button

    from Tests.UI.test_console_native_chat_flow import (
        CapturingGateway,
        _build_console_send_test_app,
        _select_llamacpp_console,
        _wait_for_reply,
    )
    from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
        ConsoleHarness,
        _visible_text,
    )
    from tldw_chatbook.Chat.console_onboarding_state import (
        CONSOLE_QUIET_EMPTY_COPY,
        CONSOLE_SETUP_CARD_TITLE,
    )

    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # The screen reads the flag before the first send, as a fresh visit does.
        assert console._console_first_send_completed() is False
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("first message")
        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)
        onboarding = app.app_config["console"]["onboarding"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not onboarding.get(
            "first_send_completed"
        ):
            await pilot.pause(0.05)
        assert onboarding.get("first_send_completed") is True

        store = console._ensure_console_chat_store()
        first_tab = store.active_session_id
        console.query_one("#console-new-chat-tab", Button).press()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and store.active_session_id == first_tab:
            await pilot.pause(0.05)
        assert store.active_session_id != first_tab, "the new tab never opened"
        # Wait for the new tab's empty transcript to show either form of it.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            text = _visible_text(console)
            if CONSOLE_QUIET_EMPTY_COPY in text or CONSOLE_SETUP_CARD_TITLE in text:
                break
            await pilot.pause(0.05)
        text = _visible_text(console)
        mode = console._build_console_setup_card_state().mode

    assert mode == "quiet"
    assert CONSOLE_SETUP_CARD_TITLE not in text
    assert CONSOLE_QUIET_EMPTY_COPY in text


@pytest.mark.asyncio
async def test_runtime_injects_its_scratch_manager_into_chat_controller():
    runtime = ConsoleRuntime(type("App", (), {})())

    controller = runtime.ensure_chat_controller(
        store=ConsoleChatStore(),
        provider_gateway=object(),
    )

    assert controller._scratch_spaces is runtime.scratch_spaces
    assert controller._owns_scratch_spaces is False
    await runtime.dispose()


@pytest.mark.asyncio
async def test_runtime_owns_one_receipt_service_and_coalesces_hydration(
    tmp_path, monkeypatch
):
    app = SimpleNamespace(
        chachanotes_db=SimpleNamespace(db_path=tmp_path / "chat.db"),
        conversation_local_marks_service=None,
    )
    runtime = ConsoleRuntime(app)
    bridge = runtime.ensure_agent_bridge(
        store_factory=ConsoleChatStore,
        provider_gateway_factory=object,
    )
    runs_db = runtime._agent_runs_db
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}
    try:
        assert bridge is not None
        assert runtime.activity_receipts is not None
        assert bridge._model_workers is not None and bridge._tool_workers is not None
        assert bridge.runs_db is runtime._agent_runs_db
        assert runtime.profile_authority == str((tmp_path / "chat.db").resolve())
        assert runtime.authority_token

        def blocked_hydration():
            calls["count"] += 1
            entered.set()
            assert release.wait(30)
            return 0

        monkeypatch.setattr(
            runtime.activity_receipts, "hydrate_from_storage", blocked_hydration
        )
        first = runtime.ensure_activity_hydration()
        second = runtime.ensure_activity_hydration()

        assert first is second
        assert await asyncio.to_thread(entered.wait, 30)
        release.set()
        assert await first == 0
        assert calls["count"] == 1
    finally:
        release.set()
        await runtime.dispose()
        _close_database_instance(runs_db)


@pytest.mark.asyncio
async def test_future_session_defaults_read_fresh_app_owned_provider_and_model():
    app = SimpleNamespace(
        app_config={
            "chat_defaults": {"provider": "anthropic", "model": "old-model"},
            "api_settings": {"anthropic": {}},
        }
    )
    runtime = ConsoleRuntime(app)
    controller = runtime.ensure_chat_controller(
        store=ConsoleChatStore(),
        provider_gateway=object(),
        provider="anthropic",
        model="old-model",
    )

    app.app_config = {
        "chat_defaults": {"provider": "openai", "model": "new-model"},
        "api_settings": {"openai": {}},
    }

    defaults = controller._default_session_settings()
    assert (defaults.provider, defaults.model) == ("openai", "new-model")
    await runtime.dispose()


@pytest.mark.asyncio
async def test_runtime_disposal_invalidates_inflight_receipt_hydration(
    tmp_path, monkeypatch
):
    app = SimpleNamespace(
        chachanotes_db=SimpleNamespace(db_path=tmp_path / "chat.db"),
        conversation_local_marks_service=None,
    )
    runtime = ConsoleRuntime(app)
    runtime.ensure_agent_bridge(
        store_factory=ConsoleChatStore,
        provider_gateway_factory=object,
    )
    runs_db = runtime._agent_runs_db
    entered = threading.Event()
    release = threading.Event()
    try:

        def blocked_hydration():
            entered.set()
            assert release.wait(30)
            return 4

        monkeypatch.setattr(
            runtime.activity_receipts, "hydrate_from_storage", blocked_hydration
        )
        task = runtime.ensure_activity_hydration()
        assert await asyncio.to_thread(entered.wait, 30)

        dispose = asyncio.create_task(runtime.dispose())
        release.set()
        await dispose

        assert task.cancelled() or await task == 0
        assert runtime.ensure_activity_hydration() is None
    finally:
        release.set()
        await runtime.dispose()
        _close_database_instance(runs_db)


@pytest.mark.asyncio
async def test_leaving_console_preserves_live_session_scratch(tmp_path):
    runtime = ConsoleRuntime(type("App", (), {})())
    runtime._scratch_spaces = ConsoleScratchSpaceManager(temp_parent=tmp_path)
    snapshot = runtime.scratch_spaces.snapshot("session-a")

    assert await runtime.leave_console() is True

    assert runtime.scratch_spaces.is_live(snapshot)
    assert snapshot.root.is_dir()
    await runtime.dispose()
    assert not snapshot.root.exists()


@pytest.mark.asyncio
async def test_a_disposed_runtime_still_removes_its_scratch_under_the_suite_default(
    tmp_path_factory,
):
    # TASK-42112: Tests/conftest.py parks an argument-less scratch manager in
    # basetemp so a leaked directory never reaches TMPDIR. The runtime must
    # still remove its own; the redirect must not hide a product-side leak.
    runtime = ConsoleRuntime(type("App", (), {})())
    snapshot = runtime.scratch_spaces.snapshot("session-a")
    assert tmp_path_factory.getbasetemp().resolve() in snapshot.root.parents

    await runtime.dispose()

    assert not snapshot.root.exists()


def test_an_explicit_scratch_parent_still_wins_over_the_suite_default(tmp_path):
    manager = ConsoleScratchSpaceManager(temp_parent=tmp_path)
    snapshot = manager.snapshot("session-a")

    assert snapshot.root.parent == tmp_path.resolve()
    assert manager.dispose() is True
    assert not snapshot.root.exists()


@pytest.mark.asyncio
async def test_raw_cli_refusal_bank_survives_leave_and_clears_on_dispose():
    runtime = ConsoleRuntime(type("App", (), {})())
    stash = object()
    bank = runtime.raw_cli_refusal_stash_bank
    bank["session-a"] = [stash]

    assert runtime.accepts_raw_cli_refusal_callbacks is True
    assert await runtime.leave_console() is True
    assert runtime.accepts_raw_cli_refusal_callbacks is True
    assert runtime.raw_cli_refusal_stash_bank is bank
    assert bank == {"session-a": [stash]}

    await runtime.dispose()
    assert runtime.accepts_raw_cli_refusal_callbacks is False
    assert bank == {}


@pytest.mark.asyncio
async def test_runtime_tombstones_before_shutdown_and_disposes_via_to_thread(
    monkeypatch,
):
    events: list[str] = []

    class ScratchSpaces:
        def tombstone_all(self) -> None:
            events.append("scratch-tombstone")

        def dispose(self) -> bool:
            events.append("scratch-dispose")
            return True

    class Controller:
        async def shutdown(self) -> None:
            events.append("controller-shutdown")

    class Gateway:
        async def aclose(self) -> None:
            events.append("gateway-close")

    async def fake_to_thread(function, *args, **kwargs):
        events.append("to-thread")
        return function(*args, **kwargs)

    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_runtime.asyncio.to_thread",
        fake_to_thread,
    )
    runtime = ConsoleRuntime(type("App", (), {})())
    runtime._scratch_spaces = ScratchSpaces()
    runtime._chat_controller = Controller()
    runtime._provider_gateway = Gateway()

    await runtime.dispose()

    # TASK-32873: production dispose gained an unrelated internal
    # to_thread call ahead of shutdown, so a strict list over-constrains.
    # The CONTRACT: tombstone first; shutdown before the scratch dispose;
    # the scratch dispose itself goes THROUGH to_thread; gateway closes.
    assert events[0] == "scratch-tombstone"
    assert events.index("controller-shutdown") < events.index("scratch-dispose")
    assert events[events.index("scratch-dispose") - 1] == "to-thread"
    assert events[-1] == "gateway-close"
    assert events.count("scratch-dispose") == 1


@pytest.mark.asyncio
async def test_persona_buddy_release_follows_controller_wake_disposal():
    """Runtime shutdown terminally fences wake producers before sink release."""
    events: list[str] = []

    class Sink:
        def dispose(self) -> None:
            events.append("sink-release")

    class Controller:
        async def shutdown(self) -> None:
            events.append("wake-dispose")

    runtime = ConsoleRuntime(type("App", (), {})())
    runtime._persona_buddy_sink = Sink()
    runtime._chat_controller = Controller()
    runtime._provider_gateway = None

    await runtime.dispose()

    assert events == ["wake-dispose", "sink-release"]


def _construction_sites(class_name: str) -> list[str]:
    """Every `<path>:<line>` in the shipped package CALLING `class_name(...)`.

    AST-based on purpose (PR #1648 follow-up): a raw substring scan counts
    innocuous mentions in comments, docstrings, and string literals as
    construction sites and false-fails the pin. Only actual call nodes
    count here.
    """
    sites: list[str] = []
    for path in sorted(_PACKAGE_ROOT.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, UnicodeDecodeError, SyntaxError):  # pragma: no cover
            continue
        rel = path.relative_to(_PACKAGE_ROOT.parent).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            called = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if called == class_name:
                line = source.splitlines()[node.lineno - 1].strip()
                sites.append(f"{rel}:{node.lineno}: {line}")
    return sites


@pytest.mark.unit
def test_console_runtime_is_the_single_construction_site():
    """PIN (characterization): only the runtime builds the store/controller.

    ADR-244 retires the former mobile parent engine. No foreign production
    construction site is sanctioned; mobile routes use the native runtime.
    """
    for token in _RUNTIME_OWNED_CONSTRUCTIONS:
        sites = _construction_sites(token)
        assert sites, f"{token} vanished entirely -- the pin is stale."
        sanctioned = _SANCTIONED_FOREIGN_SITES.get(token, ())
        foreign = [
            site
            for site in sites
            if not site.startswith(_RUNTIME_MODULE)
            and not site.startswith(sanctioned)
        ]
        assert not foreign, (
            f"{token} is constructed outside {_RUNTIME_MODULE}; the app is no "
            "longer the Console runtime's owner:\n  " + "\n  ".join(foreign)
        )


@pytest.mark.unit
def test_attach_and_detach_cover_exactly_the_same_slot_set():
    """The ONE enumerated list runs in both directions.

    `ChatScreen.console_view_hooks()` is what `attach_view` sets and
    `CONSOLE_VIEW_HOOK_SLOTS` is what `detach_view` clears. A slot present
    in one and not the other is either bound and never cleared (a dead
    screen kept alive, answering questions about a view that is gone) or
    cleared and never bound (a live Console with a silently dead hook).
    """
    screen = ChatScreen.__new__(ChatScreen)

    def no_op(*_args, **_kwargs):
        return None

    screen._fleet = ConsoleFleetLifecycleController(
        **{
            name: no_op
            for name in inspect.signature(ConsoleFleetLifecycleController).parameters
        }
    )
    screen._library_activity = SimpleNamespace(build_provider=no_op)
    screen._session = SimpleNamespace(
        _project_project_instruction_binding=no_op,
        _project_project_instruction_dispatch=no_op,
        _dismiss_project_instruction_decision_projection=no_op,
    )
    declared = {slot.name for slot in CONSOLE_VIEW_HOOK_SLOTS}
    provided = set(ChatScreen.console_view_hooks(screen))

    runtime_routed = {
        name
        for name, ownership in _VIEW_HOOK_OWNERSHIP.items()
        if ownership == "runtime-projection-router"
    }
    assert provided == declared | runtime_routed, (
        "view projections must be either directly detachable or reached "
        "through a stable runtime router: "
        f"only in the view: {sorted(provided - declared - runtime_routed)}; "
        f"missing from the view: {sorted((declared | runtime_routed) - provided)}"
    )
    assert len(CONSOLE_VIEW_HOOK_SLOTS) == len(declared), "duplicate slot name"


def test_view_hook_inventory_contains_only_disposable_projections():
    """Every former hook is classified before navigation becomes detach-only."""
    declared = {slot.name for slot in CONSOLE_VIEW_HOOK_SLOTS}
    expected = {
        name
        for name, ownership in _VIEW_HOOK_OWNERSHIP.items()
        if ownership == "view-projection"
    }

    assert set(_VIEW_HOOK_OWNERSHIP) == {
        "response_rules_changed",
        "prepare_view", "present_results", "present_confirmation", "is_answerable", "on_settled",
        "_chat_dictionary_applier",
        "_world_info_applier",
        "_rag_capture_provider",
        "_default_session_settings",
        "_library_provider_factory",
        "_global_user_display_name",
        "_turn_context_provider",
        "on_submission_accepted",
        "on_queued_submission_accepted",
        "prompt_history",
        "set_pending_approval",
        "set_pending_decision",
        "park_pending_approval",
        "notify_run_outcome",
        "notify_run_failure",
        "follow_watchlists_operations",
        "set_task_panel",
        "set_pending_question",
        "update_pending_approval_summary",
        "approval_feedback_changed",
        "set_pending_skill_install",
        "set_pending_skill_script",
        "set_pending_worktree_merge",
        "set_pending_chat_create",
        "complete_agent_chat_create",
        "wake_user_priority_probe",
        "wake_conversation_in_view",
        "on_scope_flushed",
        "delivery_ui_hook",
        "project_project_instruction_binding",
        "project_project_instruction_dispatch",
        "dismiss_project_instruction_decision",
        "staged_evidence",
    }
    assert declared == expected


def test_runtime_first_send_completion_has_no_direct_view_reachback():
    """First-send persistence is domain work; a later view reconciles it."""
    source = inspect.getsource(ConsoleRuntime._record_successful_first_send)

    assert "self.view" not in source
    assert "_sync_console_transcript_guidance" not in source


@pytest.mark.asyncio
async def test_unmount_detaches_before_later_view_cleanup_can_fail():
    """A broken view cleanup cannot leave its runtime projections attached."""
    runtime = ConsoleRuntime(None)
    screen = ChatScreen.__new__(ChatScreen)
    generation = 41
    runtime.view = screen
    runtime._attached_generation = generation
    screen._console_runtime = lambda: runtime
    screen._console_runtime_attachment_generation = generation
    screen._hooks = SimpleNamespace(cancel_pending=lambda: None)
    screen._release_claimed_conversation_settings_return = lambda: None

    async def fail_cleanup() -> None:
        raise RuntimeError("injected view cleanup failure")

    screen._flush_sidebar_state_now = fail_cleanup

    with pytest.raises(RuntimeError, match="injected view cleanup failure"):
        await ChatScreen.on_unmount(screen)

    assert runtime.view is None
    assert runtime._attached_generation is None
    assert screen._console_runtime_attachment_generation == generation
    assert screen._console_runtime_attachment_retired is True


def test_detach_requires_the_exact_monotonic_attachment_generation():
    runtime = ConsoleRuntime(type("App", (), {})())
    first_view = SimpleNamespace(console_view_hooks=lambda: {})
    successor = SimpleNamespace(console_view_hooks=lambda: {})

    first_generation = runtime.attach_view(first_view)
    successor_generation = runtime.attach_view(successor)
    refreshed_generation = runtime.attach_view(
        successor, prior_generation=successor_generation
    )

    assert first_generation < successor_generation
    assert refreshed_generation == successor_generation
    assert runtime.detach_view(first_view, first_generation) is False
    assert runtime.detach_view(successor, successor_generation) is True


@pytest.mark.asyncio
async def test_late_outgoing_ensure_cannot_reclaim_a_successor_attachment():
    """A refused stale claim cannot run any outgoing screen-derived wiring."""
    runtime = ConsoleRuntime(SimpleNamespace())
    wire_calls: list[object] = []
    wake = SimpleNamespace(wire=lambda **kwargs: wire_calls.append(kwargs["app"]))
    runtime._chat_controller = SimpleNamespace(
        fleet_wake=wake,
        provider="successor-provider",
    )
    outgoing = ChatScreen.__new__(ChatScreen)
    successor = ChatScreen.__new__(ChatScreen)
    for screen in (outgoing, successor):
        screen._hooks = SimpleNamespace(cancel_pending=lambda: None)
        screen._release_claimed_conversation_settings_return = lambda: None
        screen._console_runtime_ref = runtime
        screen.console_view_hooks = lambda: {}
        screen.app_instance = SimpleNamespace()
        screen._sync_console_chat_core_state = lambda: setattr(
            runtime._chat_controller, "provider", "outgoing-provider"
        )

    outgoing_generation = runtime.attach_view(outgoing)
    successor_generation = runtime.attach_view(successor)
    assert runtime.view is successor

    # A late callback on the outgoing screen reaches this ordinary wiring
    # seam after the successor has already claimed the runtime.
    assert outgoing._ensure_console_chat_controller() is runtime.chat_controller
    assert outgoing._console_runtime_attachment_generation == outgoing_generation
    assert runtime.view is successor
    assert runtime.chat_controller.provider == "successor-provider"
    assert wire_calls == []

    async def fail_cleanup() -> None:
        raise RuntimeError("stop after detach")

    outgoing._flush_sidebar_state_now = fail_cleanup
    with pytest.raises(RuntimeError, match="stop after detach"):
        await ChatScreen.on_unmount(outgoing)

    assert outgoing._console_runtime_attachment_generation == outgoing_generation
    assert outgoing._console_runtime_attachment_retired is True
    assert runtime.view is successor
    assert runtime._attached_generation == successor_generation

    # A callback after the outgoing view's token was retired is not a fresh
    # claim and still cannot run any screen-derived mutation.
    assert outgoing._ensure_console_chat_controller() is runtime.chat_controller
    assert runtime.view is successor
    assert runtime.chat_controller.provider == "successor-provider"
    assert wire_calls == []


@pytest.mark.asyncio
async def test_unmount_releases_settings_claim_before_blocked_sidebar_flush():
    released = []
    flushing = asyncio.Event()
    release_flush = asyncio.Event()

    async def flush():
        flushing.set()
        await release_flush.wait()
        raise RuntimeError("stop after flush")

    screen = SimpleNamespace(
        _hooks=SimpleNamespace(cancel_pending=lambda: None),
        _release_claimed_conversation_settings_return=lambda: released.append("claim"),
        _console_runtime=lambda: SimpleNamespace(detach_view=lambda *_: None),
        _flush_sidebar_state_now=flush,
    )
    task = asyncio.create_task(ChatScreen.on_unmount(screen))
    try:
        await asyncio.wait_for(flushing.wait(), 30)
        assert released == ["claim"]
    finally:
        release_flush.set()
        with pytest.raises(RuntimeError, match="stop after flush"):
            await task


def _project_selection(binding_id: str = "binding-a") -> tuple[SimpleNamespace, ...]:
    return (
        SimpleNamespace(
            binding=SimpleNamespace(
                binding_id=binding_id,
                display_name=f"Workspace {binding_id}",
            )
        ),
    )


class _WeakView:
    def __init__(self, hooks=None):
        self._hooks = hooks or {}

    def console_view_hooks(self):
        return self._hooks


@pytest.mark.asyncio
async def test_project_binding_selection_waits_runtime_owned_until_console_attaches():
    presented = asyncio.Event()
    decisions: list[tuple[str, tuple]] = []
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
    )
    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.sleep(0)
    assert not task.done(), "a detached Console must retain the decision"

    def project(decision_id, options):
        decisions.append((decision_id, options))
        presented.set()
        return True

    view = _WeakView({"project_project_instruction_binding": project})
    generation = runtime.attach_view(view)
    assert decisions == [], "decision projection must wait for full reconciliation"
    assert runtime.finish_view_reconciliation(view, generation)
    await asyncio.wait_for(presented.wait(), 30)
    decision_id, options = decisions[0]
    assert options[0].binding_id == "binding-a"
    assert runtime.resolve_project_instruction_binding(
        decision_id, "select", "binding-a"
    )

    assert await asyncio.wait_for(task, 30) == ("select", "binding-a")


@pytest.mark.asyncio
async def test_project_binding_selection_remounts_after_detach_without_retaining_view():
    first_presented = asyncio.Event()
    second_presented = asyncio.Event()
    decision_ids: list[str] = []
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
    )
    view = _WeakView(
        {
            "project_project_instruction_binding": lambda decision_id, _options: (
                decision_ids.append(decision_id),
                first_presented.set(),
            )
            and True
        }
    )
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    dead_view = weakref.ref(view)

    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.wait_for(first_presented.wait(), 30)
    assert runtime.detach_view(view, generation)
    del view
    gc.collect()
    assert dead_view() is None

    successor = _WeakView(
        {
            "project_project_instruction_binding": lambda decision_id, _options: (
                decision_ids.append(decision_id),
                second_presented.set(),
            )
            and True
        }
    )
    successor_generation = runtime.attach_view(successor)
    assert runtime.finish_view_reconciliation(successor, successor_generation)
    await asyncio.wait_for(second_presented.wait(), 30)
    assert decision_ids[0] == decision_ids[1]
    assert runtime.resolve_project_instruction_binding(
        decision_ids[1], "select", "binding-a"
    )
    assert await asyncio.wait_for(task, 30) == ("select", "binding-a")


@pytest.mark.asyncio
async def test_project_binding_selection_closes_when_owning_session_closes(
):
    sessions = [SimpleNamespace(id="session-a")]
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a", sessions=lambda: sessions
    )

    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.sleep(0)
    sessions.clear()

    assert await asyncio.wait_for(task, 30) == ("cancel", None)


@pytest.mark.asyncio
async def test_project_binding_selection_fails_closed_on_app_dispose():
    closed = []

    async def close_saved_session_operations():
        closed.append(True)

    runtime = ConsoleRuntime(SimpleNamespace())
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
        close_saved_session_operations=close_saved_session_operations,
    )
    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.sleep(0)
    await runtime.dispose()
    assert await asyncio.wait_for(task, 30) == ("cancel", None)
    assert closed == [True]


def _project_notice_runtime() -> ConsoleRuntime:
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
    )
    runtime._chat_controller = SimpleNamespace(_active_cancel_events={})
    return runtime


def test_project_dispatch_confirmation_waits_app_owned_when_detached_before_request():
    runtime = _project_notice_runtime()
    projected = threading.Event()
    decision_ids: list[str] = []
    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(
            runtime._confirm_project_instruction_dispatch(
                SimpleNamespace(session_id="session-a")
            )
        ),
        daemon=True,
    )
    worker.start()
    assert not projected.wait(0.05), "Library/Settings must not receive a Console modal"

    def project(decision_id, _notice):
        decision_ids.append(decision_id)
        projected.set()
        return True

    view = _WeakView({"project_project_instruction_dispatch": project})
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    assert projected.wait(30)
    assert runtime.resolve_project_instruction_dispatch(decision_ids[0], "proceed")
    worker.join(30)

    assert not worker.is_alive()
    assert result == ["proceed"]


@pytest.mark.parametrize("projection", ("detached", "refused", "mounted"))
def test_project_dispatch_unanswered_confirmation_cancels_without_disabling(projection):
    runtime = _project_notice_runtime()
    runtime._project_instruction_notice_timeout_seconds = 0.01
    view = None
    if projection != "detached":
        view = _WeakView(
            {
                "project_project_instruction_dispatch": lambda *_args: projection
                == "mounted"
            }
        )
        generation = runtime.attach_view(view)
        assert runtime.finish_view_reconciliation(view, generation)
    result = []
    worker = threading.Thread(
        target=lambda: result.append(
            runtime._confirm_project_instruction_dispatch(
                SimpleNamespace(session_id="session-a")
            )
        ),
        daemon=True,
    )
    worker.start()
    try:
        worker.join(0.5)
        assert not worker.is_alive(), "an invisible dispatch decision must expire"
        assert result == [
            "cancel"
        ], "expiry must preserve project-instruction preferences"
        assert runtime._project_dispatch_decisions == {}
    finally:
        for decision_id in tuple(runtime._project_dispatch_decisions):
            runtime.resolve_project_instruction_dispatch(decision_id, "cancel")
        worker.join(30)


def test_project_dispatch_confirmation_does_not_retain_view_detached_during_wait():
    runtime = _project_notice_runtime()
    first_projected = threading.Event()
    second_projected = threading.Event()
    decision_ids: list[str] = []
    view = _WeakView(
        {
            "project_project_instruction_dispatch": lambda decision_id, _notice: (
                decision_ids.append(decision_id),
                first_projected.set(),
            )
            and True
        }
    )
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    dead_view = weakref.ref(view)
    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(
            runtime._confirm_project_instruction_dispatch(
                SimpleNamespace(session_id="session-a")
            )
        ),
        daemon=True,
    )
    worker.start()
    assert first_projected.wait(30)

    assert runtime.detach_view(view, generation)
    del view
    gc.collect()
    assert dead_view() is None

    successor = _WeakView(
        {
            "project_project_instruction_dispatch": lambda decision_id, _notice: (
                decision_ids.append(decision_id),
                second_projected.set(),
            )
            and True
        }
    )
    successor_generation = runtime.attach_view(successor)
    assert runtime.finish_view_reconciliation(successor, successor_generation)
    assert second_projected.wait(30)
    assert decision_ids[0] == decision_ids[1]
    assert runtime.resolve_project_instruction_dispatch(decision_ids[1], "proceed")
    worker.join(30)
    assert not worker.is_alive()
    assert result == ["proceed"]


def test_project_dispatch_timeout_counts_only_successfully_projected_time():
    runtime = _project_notice_runtime()
    runtime._project_instruction_notice_timeout_seconds = 0.04
    first_projected = threading.Event()
    second_projected = threading.Event()
    decision_ids: list[str] = []

    def first_project(decision_id, _notice):
        decision_ids.append(decision_id)
        first_projected.set()
        return True

    first = _WeakView({"project_project_instruction_dispatch": first_project})
    first_generation = runtime.attach_view(first)
    assert runtime.finish_view_reconciliation(first, first_generation)
    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(
            runtime._confirm_project_instruction_dispatch(
                SimpleNamespace(session_id="session-a")
            )
        ),
        daemon=True,
    )
    worker.start()
    assert first_projected.wait(30)

    assert runtime.detach_view(first, first_generation)
    time.sleep(0.08)
    assert worker.is_alive(), "detached time consumed the answerable-time budget"

    def second_project(decision_id, _notice):
        decision_ids.append(decision_id)
        second_projected.set()
        return True

    second = _WeakView({"project_project_instruction_dispatch": second_project})
    second_generation = runtime.attach_view(second)
    assert runtime.finish_view_reconciliation(second, second_generation)
    assert second_projected.wait(30)
    assert decision_ids == [decision_ids[0], decision_ids[0]]
    assert runtime.resolve_project_instruction_dispatch(decision_ids[0], "proceed")
    worker.join(30)

    assert not worker.is_alive()
    assert result == ["proceed"]


@pytest.mark.asyncio
async def test_project_decisions_project_one_ordered_head_for_the_active_session():
    sessions = [SimpleNamespace(id="session-a"), SimpleNamespace(id="session-b")]
    store = SimpleNamespace(
        active_session_id="session-b",
        sessions=lambda: sessions,
        on_active_session_changed=None,
    )
    controller = SimpleNamespace(_active_cancel_events={})
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)

    binding_a = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection("binding-a"), "unavailable-a"
        )
    )
    await asyncio.sleep(0)
    dispatch_result: list[str] = []
    dispatch_b = threading.Thread(
        target=lambda: dispatch_result.append(
            runtime._confirm_project_instruction_dispatch(
                SimpleNamespace(session_id="session-b")
            )
        ),
        daemon=True,
    )
    dispatch_b.start()
    await asyncio.sleep(0)
    binding_b = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-b", _project_selection("binding-b"), "unavailable-b"
        )
    )
    await asyncio.sleep(0)

    projected = threading.Event()
    projections: list[tuple[str, str, str]] = []
    dismissed: list[str] = []

    def project_binding(decision_id, options):
        projections.append(("binding", decision_id, options[0].binding_id))
        projected.set()
        return True

    def project_dispatch(decision_id, notice):
        projections.append(("dispatch", decision_id, notice.session_id))
        projected.set()
        return True

    view = _WeakView(
        {
            "project_project_instruction_binding": project_binding,
            "project_project_instruction_dispatch": project_dispatch,
            "dismiss_project_instruction_decision": (
                lambda decision_id: dismissed.append(decision_id) or True
            ),
        }
    )
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    assert projected.wait(30)
    assert [item[0] for item in projections] == ["dispatch"]
    dispatch_id = projections[0][1]
    projected.clear()
    assert runtime.resolve_project_instruction_dispatch(dispatch_id, "proceed")
    dispatch_b.join(30)
    assert dispatch_result == ["proceed"]

    assert await asyncio.to_thread(projected.wait, 1)
    assert [item[0] for item in projections] == ["dispatch", "binding"]
    assert projections[1][2] == "binding-b"
    binding_b_id = projections[1][1]

    projected.clear()
    store.active_session_id = "session-a"
    store.on_active_session_changed()
    assert await asyncio.to_thread(projected.wait, 1)
    assert projections[-1][0::2] == ("binding", "binding-a")
    assert dismissed == [binding_b_id]
    binding_a_id = projections[-1][1]
    assert runtime.resolve_project_instruction_binding(
        binding_a_id, "select", "binding-a"
    )
    assert await asyncio.wait_for(binding_a, 30) == ("select", "binding-a")

    projected.clear()
    store.active_session_id = "session-b"
    store.on_active_session_changed()
    assert await asyncio.to_thread(projected.wait, 1)
    assert projections[-1] == ("binding", binding_b_id, "binding-b")
    assert runtime.resolve_project_instruction_binding(
        binding_b_id, "select", "binding-b"
    )
    assert await asyncio.wait_for(binding_b, 30) == ("select", "binding-b")


@pytest.mark.asyncio
async def test_new_session_activation_dismisses_the_previous_project_decision():
    store = ConsoleChatStore()
    first = store.create_session(session_id="session-a")
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(store)
    runtime.set_chat_controller(SimpleNamespace(_active_cancel_events={}))
    projected = threading.Event()
    decision_ids: list[str] = []
    dismissed: list[str] = []

    view = _WeakView(
        {
            "project_project_instruction_binding": lambda decision_id, _options: (
                decision_ids.append(decision_id),
                projected.set(),
            )
            and True,
            "dismiss_project_instruction_decision": (
                lambda decision_id: dismissed.append(decision_id) or True
            ),
        }
    )
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    pending = asyncio.create_task(
        runtime._select_project_instruction_binding(
            first.id, _project_selection(), "binding_unavailable"
        )
    )
    assert await asyncio.to_thread(projected.wait, 1)
    decision_id = decision_ids[0]

    store.create_session(session_id="session-new")

    assert dismissed == [decision_id]
    assert runtime._project_binding_decisions[decision_id].projected_generation is None
    assert runtime.resolve_project_instruction_binding(
        decision_id, "select", "binding-a"
    )
    assert await asyncio.wait_for(pending, 30) == ("select", "binding-a")


@pytest.mark.asyncio
async def test_direct_workspace_session_activation_rederives_the_ordered_head():
    store = ConsoleChatStore()
    first = store.create_session(session_id="session-a", workspace_id="workspace-a")
    second = store.create_session(
        session_id="session-b", workspace_id="workspace-b", activate=False
    )
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(store)
    runtime.set_chat_controller(SimpleNamespace(_active_cancel_events={}))
    projected = threading.Event()
    projections: list[tuple[str, str]] = []
    dismissed: list[str] = []

    view = _WeakView(
        {
            "project_project_instruction_binding": lambda decision_id, options: (
                projections.append((decision_id, options[0].binding_id)),
                projected.set(),
            )
            and True,
            "dismiss_project_instruction_decision": (
                lambda decision_id: dismissed.append(decision_id) or True
            ),
        }
    )
    generation = runtime.attach_view(view)
    assert runtime.finish_view_reconciliation(view, generation)
    first_pending = asyncio.create_task(
        runtime._select_project_instruction_binding(
            first.id, _project_selection("binding-a"), "unavailable-a"
        )
    )
    assert await asyncio.to_thread(projected.wait, 1)
    first_decision_id = projections[0][0]
    second_pending = asyncio.create_task(
        runtime._select_project_instruction_binding(
            second.id, _project_selection("binding-b"), "unavailable-b"
        )
    )
    await asyncio.sleep(0)
    projected.clear()

    # Workspace and hydration controllers intentionally activate through the
    # store directly rather than calling ConsoleChatController.switch_session.
    store.switch_session(second.id)

    assert await asyncio.to_thread(projected.wait, 1)
    assert dismissed == [first_decision_id]
    assert projections[-1][1] == "binding-b"
    second_decision_id = projections[-1][0]
    assert runtime.resolve_project_instruction_binding(
        second_decision_id, "select", "binding-b"
    )
    assert await asyncio.wait_for(second_pending, 30) == (
        "select",
        "binding-b",
    )
    assert runtime.resolve_project_instruction_binding(
        first_decision_id, "select", "binding-a"
    )
    assert await asyncio.wait_for(first_pending, 30) == (
        "select",
        "binding-a",
    )


@pytest.mark.asyncio
async def test_failed_modal_mount_retries_same_decision_after_consecutive_failures():
    scheduled: list[tuple[float, object]] = []
    mounted_callbacks: list[object] = []

    class App:
        attempts = 0

        def set_timer(self, delay, callback):
            scheduled.append((delay, callback))

        def call_later(self, callback):
            scheduled.append((0.0, callback))

        def push_screen(self, _modal, callback):
            self.attempts += 1
            if self.attempts < 3:
                raise RuntimeError("mount failed")
            mounted_callbacks.append(callback)

    class Screen:
        _console_runtime_attachment_retired = False

        def console_view_hooks(self):
            return {
                "project_project_instruction_binding": (
                    session_controller._project_project_instruction_binding
                )
            }

        def _console_runtime(self):
            return runtime

    app = App()
    runtime = ConsoleRuntime(app)
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
    )
    screen = Screen()
    screen.app = app
    session_controller = ConsoleSessionController.__new__(ConsoleSessionController)
    session_controller._screen = screen
    session_controller._project_instruction_decision_modals = {}
    generation = runtime.attach_view(screen)
    screen._console_runtime_attachment_generation = generation
    assert runtime.finish_view_reconciliation(screen, generation)

    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            "session-a", _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.sleep(0)
    decision_id = next(iter(runtime._project_binding_decisions))
    assert app.attempts == 1
    assert len(scheduled) == 1
    assert session_controller._project_instruction_decision_modals == {}

    delay, retry = scheduled.pop()
    assert delay == 0.05
    retry()
    assert app.attempts == 2
    assert len(scheduled) == 1
    assert session_controller._project_instruction_decision_modals == {}

    delay, retry = scheduled.pop()
    assert delay == 0.1
    retry()
    assert app.attempts == 3
    assert list(session_controller._project_instruction_decision_modals) == [
        decision_id
    ]
    mounted_callbacks[0](ProjectInstructionSetupResult("select", "binding-a"))

    assert await asyncio.wait_for(task, 30) == ("select", "binding-a")


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden", [False, True])
async def test_a_project_decision_settled_elsewhere_closes_its_own_modal(hidden):
    """Its modal covers the Console, so the normal stale cleanup never ran."""
    from textual.app import App
    from textual.screen import ModalScreen, Screen

    class View(Screen):
        _console_runtime_attachment_retired = False

        def console_view_hooks(self):
            return {
                "project_project_instruction_binding": (
                    session_controller._project_project_instruction_binding
                ),
                "dismiss_project_instruction_decision": (
                    session_controller._dismiss_project_instruction_decision_projection
                ),
            }

        def _console_runtime(self):
            return runtime

    app = App()
    runtime = ConsoleRuntime(app)
    runtime._chat_store = SimpleNamespace(
        active_session_id="session-a",
        sessions=lambda: [SimpleNamespace(id="session-a")],
    )
    view = View()
    session_controller = ConsoleSessionController.__new__(ConsoleSessionController)
    session_controller._screen = view
    session_controller._project_instruction_decision_modals = {}

    def ask():
        return asyncio.create_task(
            runtime._select_project_instruction_binding(
                "session-a", _project_selection(), "binding_unavailable"
            )
        )

    async with app.run_test() as pilot:
        await app.push_screen(view)
        generation = runtime.attach_view(view)
        view._console_runtime_attachment_generation = generation
        assert runtime.finish_view_reconciliation(view, generation)
        pending = ask()
        await pilot.pause()
        [(decision_id, modal)] = (
            session_controller._project_instruction_decision_modals.items()
        )
        assert app.screen is modal

        app.presentation_hidden = hidden
        assert runtime.resolve_project_instruction_binding(decision_id, "cancel", None)
        assert await asyncio.wait_for(pending, 30) == ("cancel", None)
        await pilot.pause()
        app.presentation_hidden = False
        assert app.screen is view
        assert session_controller._project_instruction_decision_modals == {}

        # Another screen on top is not this decision's to close. The modal
        # under it goes as soon as that screen does.
        pending = ask()
        await pilot.pause()
        [decision_id] = session_controller._project_instruction_decision_modals
        above = ModalScreen()
        await app.push_screen(above)
        assert runtime.resolve_project_instruction_binding(decision_id, "cancel", None)
        await asyncio.wait_for(pending, 30)
        await pilot.pause()
        assert app.screen is above
        above.dismiss()
        await pilot.pause()
        await pilot.pause()
        assert app.screen is view


@pytest.mark.asyncio
async def test_persistent_modal_mount_failure_exhausts_until_session_rederivation():
    scheduled: list[tuple[float, object]] = []
    mounted_callbacks: list[object] = []

    class App:
        attempts = 0
        failing = True

        def set_timer(self, delay, callback):
            scheduled.append((delay, callback))

        def call_later(self, callback):
            scheduled.append((0.0, callback))

        def push_screen(self, _modal, callback):
            self.attempts += 1
            if self.failing:
                raise RuntimeError("persistent mount failure")
            mounted_callbacks.append(callback)

    class Screen:
        _console_runtime_attachment_retired = False

        def console_view_hooks(self):
            return {
                "project_project_instruction_binding": (
                    session_controller._project_project_instruction_binding
                )
            }

        def _console_runtime(self):
            return runtime

    app = App()
    store = ConsoleChatStore()
    session = store.create_session(session_id="session-a")
    other_session = store.create_session(session_id="session-b")
    store.switch_session(session.id)
    runtime = ConsoleRuntime(app)
    runtime.set_chat_store(store)
    screen = Screen()
    screen.app = app
    session_controller = ConsoleSessionController.__new__(ConsoleSessionController)
    session_controller._screen = screen
    session_controller._project_instruction_decision_modals = {}
    generation = runtime.attach_view(screen)
    screen._console_runtime_attachment_generation = generation
    assert runtime.finish_view_reconciliation(screen, generation)

    task = asyncio.create_task(
        runtime._select_project_instruction_binding(
            session.id, _project_selection(), "binding_unavailable"
        )
    )
    await asyncio.sleep(0)
    decision_id = next(iter(runtime._project_binding_decisions))
    try:
        delays: list[float] = []
        for _ in range(3):
            assert len(scheduled) == 1
            delay, retry = scheduled.pop()
            delays.append(delay)
            retry()

        assert delays == [0.05, 0.1, 0.2]
        assert scheduled == []
        assert app.attempts == 4
        assert not task.done()
        assert decision_id in runtime._project_binding_decisions

        app.failing = False
        store.switch_session(other_session.id)
        assert app.attempts == 4
        assert scheduled == []
        store.switch_session(session.id)

        assert app.attempts == 5
        assert list(session_controller._project_instruction_decision_modals) == [
            decision_id
        ]
        mounted_callbacks[0](ProjectInstructionSetupResult("select", "binding-a"))
        assert await asyncio.wait_for(task, 30) == ("select", "binding-a")
    finally:
        if not task.done():
            runtime.resolve_project_instruction_binding(decision_id, "cancel", None)
            await task


def _attach_reconciliation_screen(sync, *, start=None, resume_pending=False):
    from contextlib import nullcontext

    scheduled: list[tuple[float, object]] = []
    # TASK-32873: reconciliation now also reaches the runtime's
    # chat_controller (screen._console_chat_controller property); give the
    # fake a benign None so the sync-failure path under test stays isolated.
    runtime = SimpleNamespace(
        finish_view_reconciliation=lambda *_args: True,
        chat_controller=None,
        # TASK-32873: the sync worker reads staged-evidence snapshots
        # through the runtime seam.
        snapshot_console_staged_evidence=lambda: (None, None),
        stage_console_staged_evidence=lambda *_a, **_k: None,
        set_console_staged_evidence_notice=lambda *_a, **_k: None,
    )
    screen = ChatScreen.__new__(ChatScreen)
    screen._closing = False
    screen._closed = False
    screen._console_attach_reconciled = False
    screen._console_attach_reconcile_running = False
    screen._console_resume_after_reconcile = resume_pending
    screen._console_runtime_attachment_generation = 1
    runtime.view = screen
    runtime._attached_generation = 1
    screen._is_active_console_screen = lambda: True
    screen._sync_native_console_chat_ui = sync
    screen._console_runtime = lambda: runtime
    screen._start_console_view_after_reconciliation = start or (lambda: None)
    screen._workspace = SimpleNamespace(
        prepare_console_workspace_reconciliation=nullcontext,
    )
    # These isolated phase/retry tests await the body directly. Mounted tests
    # cover the real synchronous launcher and its managed worker custody.
    screen._start_console_attach_reconciliation = screen._reconcile_console_after_attach
    screen.set_timer = lambda delay, callback: scheduled.append((delay, callback))
    return screen, runtime, scheduled


@pytest.mark.asyncio
async def test_persistent_attach_sync_failure_has_bounded_backoff_and_resume_retry():
    sync_calls = 0

    async def fail_sync():
        nonlocal sync_calls
        sync_calls += 1
        raise RuntimeError("persistent sync failure")

    screen, _runtime, scheduled = _attach_reconciliation_screen(fail_sync)

    await screen._reconcile_console_after_attach()
    delays: list[float] = []
    for _ in range(3):
        assert len(scheduled) == 1
        delay, retry = scheduled.pop()
        delays.append(delay)
        await retry()

    assert delays == [0.05, 0.1, 0.2]
    assert scheduled == []
    assert sync_calls == 4
    assert screen._console_attach_reconciled is False

    screen.call_after_refresh = lambda callback: scheduled.append((0.0, callback))
    screen.on_screen_resume()
    retries = [
        callback
        for _delay, callback in scheduled
        if callback == screen._reconcile_console_after_attach
    ]
    assert len(retries) == 1
    await retries[0]()
    assert sync_calls == 5


@pytest.mark.asyncio
async def test_attach_view_start_failure_retries_without_repeating_core_reconciliation():
    sync_calls = 0
    finish_calls = 0
    start_calls = 0

    async def sync():
        nonlocal sync_calls
        sync_calls += 1

    def start():
        nonlocal start_calls
        start_calls += 1
        if start_calls == 1:
            raise RuntimeError("first view start failed")

    screen, runtime, scheduled = _attach_reconciliation_screen(sync, start=start)

    def finish(*_args):
        nonlocal finish_calls
        finish_calls += 1
        return True

    runtime.finish_view_reconciliation = finish

    await screen._reconcile_console_after_attach()
    assert screen._console_attach_reconciled is False
    assert len(scheduled) == 1

    _delay, retry = scheduled.pop()
    await retry()
    assert (sync_calls, finish_calls, start_calls) == (1, 1, 2)
    assert screen._console_attach_reconciled is True


@pytest.mark.asyncio
async def test_attach_deferred_resume_failure_retries_after_view_start_once():
    sync_calls = 0
    start_calls = 0
    resume_calls = 0

    async def sync():
        nonlocal sync_calls
        sync_calls += 1

    def start():
        nonlocal start_calls
        start_calls += 1

    screen, _runtime, scheduled = _attach_reconciliation_screen(
        sync, start=start, resume_pending=True
    )

    def resume():
        nonlocal resume_calls
        resume_calls += 1
        if resume_calls == 1:
            raise RuntimeError("first deferred resume failed")

    screen.on_screen_resume = resume

    await screen._reconcile_console_after_attach()
    assert screen._console_attach_reconciled is False
    assert screen._console_resume_after_reconcile is True
    assert len(scheduled) == 1

    _delay, retry = scheduled.pop()
    await retry()
    assert (sync_calls, start_calls, resume_calls) == (1, 1, 2)
    assert screen._console_resume_after_reconcile is False
    assert screen._console_attach_reconciled is True


def _post_reconciliation_admission_screen(monkeypatch, live_reason=None):
    from contextlib import nullcontext
    from tldw_chatbook.UI.Screens import chat_screen

    def no_op(*_args, **_kwargs):
        return None

    async def async_no_op(*_args, **_kwargs):
        return None

    screen, runtime, _scheduled = _attach_reconciliation_screen(async_no_op)
    screen._start_console_view_after_reconciliation = (
        ChatScreen._start_console_view_after_reconciliation.__get__(screen)
    )
    screen._sync_native_console_chat_ui = (
        ChatScreen._sync_native_console_chat_ui.__get__(screen)
    )
    screen._console_sync_in_progress = False
    screen._console_sync_requested = False
    screen._console_transcript_sync_timer = None
    runtime.chat_store = None
    runtime.chat_controller = SimpleNamespace(
        run_state=SimpleNamespace(
            status=(
                ConsoleRunStatus.STREAMING
                if live_reason == "viewed"
                else ConsoleRunStatus.IDLE
            )
        ),
        in_flight_run_count=lambda: int(live_reason == "other"),
        fleet_wake=SimpleNamespace(
            # TASK-32873: renamed to the plural collection on the
            # coordinator; the stale singular made the wake leg of this
            # parametrization silently arm no poll.
            delivering_conversation_ids=lambda: (
                ("wake-owner",) if live_reason == "wake" else ()
            )
        ),
    )
    runtime.change_review_coordinator = SimpleNamespace(
        publication_signal=SimpleNamespace(
            snapshot=lambda: SimpleNamespace(pending=int(live_reason == "review"))
        )
    )
    runtime.has_custodied_turns = lambda: live_reason == "custody"
    screen._task_resume_state = SimpleNamespace(followed_watchlists_operations=())
    screen._resume_navigation_startup_in_progress = False
    screen._pending_character_return_focus_id = None
    screen._fleet = SimpleNamespace(
        consume_pending_console_fleet_completion=no_op,
        _maybe_start_console_fleet_survivor_tick=no_op,
    )
    screen._image = SimpleNamespace(_reconcile_h3_image_edit_completions=no_op)
    screen._library_activity = SimpleNamespace(
        build_provider=lambda *_a, **_k: None,
        view=None,
        sync_projection=lambda *_a, **_k: None,
    )
    screen._skill = SimpleNamespace(_refresh_console_skill_candidates=async_no_op)
    screen._message = SimpleNamespace(
        reconcile_console_speech_context=no_op,
        # TASK-32873: the sync worker now reads the pending-delete marker
        # through this owner (compat property proxy on the screen).
        _pending_console_delete_message_id=None,
    )
    screen._session = SimpleNamespace(
        consume_pending_vllm_console_intent=no_op,
        consume_pending_llamacpp_console_intent=no_op,
        _sync_console_session_draft=no_op,
        _ensure_active_console_session_settings=lambda *_a, **_k: None,
    )
    screen._retrieval = SimpleNamespace(
        _warm_console_effective_scope_cache_if_stale=async_no_op,
        _refresh_active_dictionaries_summary_if_scope_changed=async_no_op,
        _refresh_active_world_books_summary_if_scope_changed=async_no_op,
    )
    screen._character = SimpleNamespace(
        _refresh_active_character_avatar_if_scope_changed=async_no_op
    )
    screen._character_context = SimpleNamespace(refresh_if_scope_changed=async_no_op)
    screen._workspace = SimpleNamespace(
        tick_workspace_build_scope=nullcontext,
        _invalidate_console_persisted_rows_cache=no_op,
    )
    for name in (
        "_record_ui_timer_created",
        "_record_ui_timer_stopped",
        "_record_ui_worker_started",
        "_record_ui_worker_finished",
        "_sync_console_chat_core_state",
        "_current_console_rail_state",
        "_sync_console_settings_summary",
        "_sync_console_control_bar",
        "_sync_console_settings_recovery_surfaces",
        "_sync_console_live_work_readiness_rows",
        "_sync_console_mode_bar",
        "_dispatch_active_console_roleplay_refresh",
        "_sync_console_workspace_context",
        "_sync_console_rail_visibility_if_changed",
        "_dispatch_console_rail_preference_prune",
    ):
        setattr(screen, name, no_op)
    screen._sync_console_native_session_tabs = async_no_op
    screen._sync_native_console_transcript = async_no_op
    monkeypatch.setattr(
        chat_screen.project_instruction_ui,
        "sync_project_instruction_status_for_screen",
        no_op,
    )
    intervals, refreshed, workers = [], [], []

    def interval(seconds, callback):
        intervals.append((seconds, callback))
        return SimpleNamespace(stop=no_op)

    def run_worker(coroutine, **kwargs):
        workers.append((coroutine.cr_code.co_name, kwargs.get("group")))
        coroutine.close()

    def after_refresh(callback, *args, **kwargs):
        refreshed.append((callback, args, kwargs))

    screen.set_interval = interval
    screen.call_after_refresh = after_refresh
    screen.run_worker = run_worker
    return screen, intervals, refreshed, workers


def test_idle_reconciled_view_does_not_admit_transcript_poll(monkeypatch):
    screen, intervals, _refreshed, _workers = _post_reconciliation_admission_screen(
        monkeypatch
    )
    screen._start_console_view_after_reconciliation()
    assert not [
        callback for _, callback in intervals if callback.__name__ == "_poll_transcript"
    ]


@pytest.mark.parametrize(
    "live_reason", ("viewed", "other", "wake", "review", "custody")
)
def test_reconciled_view_keeps_each_live_poll_reason_and_one_timer(
    monkeypatch, live_reason
):
    screen, intervals, _refreshed, _workers = _post_reconciliation_admission_screen(
        monkeypatch, live_reason
    )
    screen._start_console_view_after_reconciliation()
    initial_intervals = tuple(intervals)
    assert (
        len(
            [
                callback
                for _, callback in intervals
                if callback.__name__ == "_poll_transcript"
            ]
        )
        == 1
    )
    screen._start_console_transcript_sync_timer()
    assert tuple(intervals) == initial_intervals


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.xfail(
    reason="TASK-32873: the real sync worker now reads whole-screen owner "
    "state (library projection, staged evidence, active settings, Textual "
    "message-pump context) that a bare __new__ ChatScreen mount cannot "
    "satisfy; needs the app_factory real-mount rewrite. Tracked in the "
    "task notes.",
    strict=True,
)
async def test_captured_attach_timer_overlap_rearms_real_sync_worker(monkeypatch):
    screen, intervals, refreshed, workers = _post_reconciliation_admission_screen(
        monkeypatch, "other"
    )
    screen._start_console_view_after_reconciliation()
    poll = next(
        callback for _, callback in intervals if callback.__name__ == "_poll_transcript"
    )
    after_refresh = next(
        args[0]
        for callback, args, kwargs in refreshed
        if callback is screen.run_worker and kwargs.get("group") == "console-sync"
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold_scope_warmup():
        entered.set()
        await release.wait()

    screen._retrieval._warm_console_effective_scope_cache_if_stale = hold_scope_warmup

    first = asyncio.create_task(after_refresh())
    try:
        await asyncio.wait_for(entered.wait(), 30)
        assert screen._console_sync_requested is False
        await poll()
        assert screen._console_sync_requested is True
    finally:
        release.set()
        await asyncio.wait_for(first, 30)
    assert ("_sync_native_console_chat_ui", "console-sync") in workers


@pytest.mark.asyncio
@pytest.mark.parametrize("before_sibling", (False, True))
async def test_legacy_alias_skips_queryable_but_detached_tray(before_sibling):
    from textual.widget import Widget

    screen = ChatScreen.__new__(ChatScreen)
    screen._closing = screen._closed = False
    tray = SimpleNamespace(
        is_attached=False,
        is_mounted=True,
        is_running=True,
        _closing=False,
        _closed=False,
        _pruning=False,
    )
    mounts, allocations = [], []

    def mount(*children, **kwargs):
        mounts.append(children)
        return Widget.mount(tray, *children, **kwargs)

    tray.mount = mount
    screen.query_one = lambda *_args: tray
    screen.query = lambda selector: (
        [object()]
        if before_sibling and selector == "#console-workspace-conversations"
        else []
    )
    screen._workspace = SimpleNamespace(
        _build_console_workspace_context_state=lambda: SimpleNamespace(
            new_conversation_enabled=True
        )
    )
    screen._request_console_context_allocation_reconcile = lambda: allocations.append(
        True
    )
    await screen._sync_console_legacy_workspace_context_aliases()
    assert mounts == allocations == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transition", ("detach", "replace", "close", "live_error", "success")
)
async def test_legacy_alias_allocation_requires_current_live_tray(transition):
    from textual.widget import MountError

    screen = ChatScreen.__new__(ChatScreen)
    screen._closing = screen._closed = False
    tray = SimpleNamespace(
        is_attached=True, state=SimpleNamespace(new_conversation_enabled=True)
    )
    current = [tray]
    allocations, children = [], []
    entered, release = asyncio.Event(), asyncio.Event()

    async def mount(child, **_kwargs):
        if transition == "live_error":
            raise MountError("sentinel attached-tray failure")
        children.append(child)
        entered.set()
        await release.wait()

    tray.mount = mount
    screen.query_one = lambda *_args: current[0]
    screen.query = lambda _selector: []
    screen._request_console_context_allocation_reconcile = lambda: allocations.append(
        True
    )
    if transition == "live_error":
        with pytest.raises(MountError, match="sentinel attached-tray failure"):
            await screen._sync_console_legacy_workspace_context_aliases()
        assert allocations == []
        return
    pending = asyncio.create_task(
        screen._sync_console_legacy_workspace_context_aliases()
    )
    try:
        await asyncio.wait_for(entered.wait(), 30)
        if transition == "detach":
            tray.is_attached = False
        elif transition == "replace":
            current[0] = SimpleNamespace(is_attached=True)
        elif transition == "close":
            screen._closing = True
    finally:
        release.set()
        await asyncio.wait_for(pending, 30)
    assert len(children) == 1
    assert children[0].id == "console-new-workspace-conversation"
    assert allocations == ([True] if transition == "success" else [])


def test_runtime_project_decision_owner_never_constructs_textual_widgets():
    source = (_PACKAGE_ROOT.parent / _RUNTIME_MODULE).read_text(encoding="utf-8")
    assert "ProjectInstructionSetupModal" not in source
    assert "ProjectInstructionNoticeModal" not in source


def test_detach_releases_the_old_chat_screen_from_every_runtime_hook():
    runtime = ConsoleRuntime(None)
    screen = ChatScreen.__new__(ChatScreen)

    def no_op(*_args, **_kwargs):
        return None

    screen._fleet = ConsoleFleetLifecycleController(
        **{
            name: no_op
            for name in inspect.signature(ConsoleFleetLifecycleController).parameters
        }
    )
    screen._session = SimpleNamespace(
        _project_project_instruction_binding=no_op,
        _project_project_instruction_dispatch=no_op,
        _dismiss_project_instruction_decision_projection=no_op,
    )
    wake = SimpleNamespace(delivering_session_ids=lambda: ())
    controller = SimpleNamespace(
        fleet_wake=wake,
        prompt_queue_coordinator=SimpleNamespace(),
    )
    store = SimpleNamespace()
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    runtime.set_chat_store(store)

    generation = runtime.attach_view(screen)
    assert any(
        inspect.ismethod(getattr(runtime._hook_target(slot.target), slot.name))
        for slot in CONSOLE_VIEW_HOOK_SLOTS
        if runtime._hook_target(slot.target) is not None
    )

    dead_screen = weakref.ref(screen)
    assert runtime.detach_view(screen, generation)
    del screen
    gc.collect()

    assert dead_screen() is None


@pytest.mark.asyncio
async def test_active_runtime_custody_does_not_retain_the_detached_chat_screen():
    """The surviving task owns inputs and services, never its old projection."""
    runtime = ConsoleRuntime(None)
    store = ConsoleChatStore()
    session = store.create_session(ephemeral=True)
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingController:
        def __init__(self):
            self.store = store

        fleet_wake = SimpleNamespace(delivering_session_ids=lambda: ())
        prompt_queue_coordinator = SimpleNamespace(
            bind_turn_request=lambda _request, *, origin: None
        )

        async def run_prompt_chain(self, *, session_id, initial_turn):
            return await initial_turn()

        async def submit_draft(self, _draft, **kwargs):
            started.set()
            await release.wait()
            kwargs["custody_acceptance_hook"]()
            return SimpleNamespace(accepted=True)

    runtime.set_chat_store(store)
    runtime.set_chat_controller(BlockingController())
    screen = ChatScreen.__new__(ChatScreen)

    def no_op(*_args, **_kwargs):
        return None

    screen._fleet = ConsoleFleetLifecycleController(
        **{
            name: no_op
            for name in inspect.signature(ConsoleFleetLifecycleController).parameters
        }
    )
    screen._session = SimpleNamespace(
        _project_project_instruction_binding=no_op,
        _project_project_instruction_dispatch=no_op,
        _dismiss_project_instruction_decision_projection=no_op,
    )
    generation = runtime.attach_view(screen)
    turn_id = runtime.accept_turn(
        ConsoleTurnCustodyRequest(
            turn_id="screen-free-custody",
            session_id=session.id,
            draft="private draft",
            configuration=ConsoleTurnConfigurationSnapshot.capture(
                session_id=session.id,
                provider_selection=ConsoleProviderSelection(provider="openai"),
            ),
        )
    )
    await asyncio.wait_for(started.wait(), 30)
    dead_screen = weakref.ref(screen)

    assert runtime.detach_view(screen, generation)
    del screen
    gc.collect()

    assert dead_screen() is None
    assert tuple(runtime._turn_custody) == (turn_id,)
    release.set()
    result = await runtime.wait_for_turn(turn_id)
    assert result.accepted is True


def _build_manually_mounted_console_app(**kwargs):
    """Build the app for a test that supplies its own initial content screen."""
    # This fixture supplies the content screen itself. Claim startup before
    # run_test schedules the deferred initial-screen task, not after push_screen.
    app = _build_test_app(**kwargs)
    app._initial_screen_pushed = True
    return app


@pytest.mark.asyncio
async def test_manual_console_fixture_owns_startup_before_any_mount(tmp_path):
    """A deferred startup callback cannot add a competing retained Console."""
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    async with app.run_test(size=(160, 48)) as pilot:
        # Force startup to settle before the harness supplies its screen.
        # Without early ownership this installs the competing retained Console.
        await app._initial_screen_setup_task
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await _wait_for_selector(chat, pilot, "#console-native-composer")
        generation = chat._console_runtime_attachment_generation
        # Pin a late startup invocation explicitly, rather than relying on speed.
        await app._push_initial_screen()
        await pilot.pause()
        assert app.screen_stack == [app.screen_stack[0], chat]
        assert app.screen is chat
        assert app.console_runtime.view is chat
        assert app.console_runtime._attached_generation == generation
        assert "chat" not in getattr(app, "_reusable_screen_instances", {})


@pytest.mark.asyncio
async def test_public_startup_console_keeps_its_claim_across_navigation(tmp_path):
    """The shipping single retained Console reconciles and resumes delivery."""
    app = _build_test_app(config_overrides={"splash_screen": {"enabled": False}})
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    async with app.run_test(size=(160, 48)) as pilot:
        await app._initial_screen_setup_task
        chat = app.screen
        assert isinstance(chat, ChatScreen)
        await _wait_for_selector(chat, pilot, "#console-native-composer")
        for _ in range(50):
            if chat._console_attach_reconciled:
                break
            await pilot.pause(0.1)
        assert chat._console_attach_reconciled
        assert app.screen_stack == [app.screen_stack[0], chat]

        async def wait_for_reconcile_end():
            # TASK-35833: the retained Console's reconcile skips the view
            # start and arms the poll through the wake hook's `call_later`,
            # so wait for the reconcile to END, then for one screen message.
            def ended():
                return (
                    chat._console_attach_reconciled
                    and not chat._console_attach_reconcile_running
                )

            for _ in range(50):
                if ended():
                    break
                await pilot.pause(0.1)
            assert app.screen is chat and ended(), (
                "Console attach reconcile never ended before the poll check "
                "(_console_attach_reconciled and not "
                "_console_attach_reconcile_running): "
                f"reconciled={chat._console_attach_reconciled}, "
                f"running={chat._console_attach_reconcile_running}"
            )
            assert await pump_runs(chat, 30.0), (
                "the Console never ran a callback posted after its attach "
                "reconcile ended, so a deferred poll arm could not have run"
            )

        runtime = app.console_runtime
        controller = chat._ensure_console_chat_controller()
        store, bridge = runtime.chat_store, runtime.agent_bridge
        generation = chat._console_runtime_attachment_generation
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        assert chat not in app.screen_stack
        assert chat.is_mounted  # Installed startup screens suspend under current dev.
        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await _wait_for_selector(chat, pilot, "#console-native-composer")
        await wait_for_reconcile_end()
        assert app.console_runtime is runtime
        assert (runtime.chat_controller, runtime.chat_store, runtime.agent_bridge) == (
            controller,
            store,
            bridge,
        )
        assert runtime.view is chat
        assert runtime._attached_generation == generation
        assert controller.notify_run_outcome.__self__ is chat
        assert chat._console_transcript_sync_timer is None

        from tldw_chatbook.Chat.console_fleet_wake import _WakeDelivery

        session_id = store.active_session_id
        conversation_id = controller._agent_conversation_id(session_id)
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        controller.fleet_wake._active[conversation_id] = _WakeDelivery(session_id)
        try:
            await app.handle_screen_navigation(NavigateToScreen("chat"))
            await _wait_for_selector(chat, pilot, "#console-native-composer")
            await wait_for_reconcile_end()
            assert runtime.view is chat
            assert runtime._attached_generation == generation
            assert chat._console_transcript_sync_timer is not None
        finally:
            controller.fleet_wake._active.pop(conversation_id, None)


@pytest.mark.asyncio
async def test_second_console_visit_reuses_the_runtime(tmp_path):
    """The runtime SURVIVES leaving Console -- this landing's central change.

    Replaces Task 1's `test_second_console_visit_gets_a_new_runtime`, which
    pinned the opposite (dispose-at-unmount) and said in its own docstring
    that it must be rewritten here.
    """
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    terminal_manager = app.terminal_session_manager

    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await pilot.pause()
        await _wait_for_selector(chat, pilot, "#console-native-composer")

        controller_one = chat._ensure_console_chat_controller()
        runtime_one = getattr(app, CONSOLE_RUNTIME_ATTR, None)
        assert isinstance(runtime_one, ConsoleRuntime), type(runtime_one).__name__
        # The app -- not the screen -- is what built these.
        assert runtime_one.chat_controller is controller_one
        assert runtime_one.chat_store is chat._console_chat_store
        assert runtime_one.provider_gateway is chat._console_provider_gateway
        bridge_one = runtime_one.agent_bridge
        assert bridge_one is not None, (
            "the real-on-disk-DB rig must actually build an agent bridge, "
            "or this test cannot say anything about bridge identity"
        )
        assert bridge_one is chat._console_agent_bridge
        store_one = runtime_one.chat_store
        visit_one_event = controller_one._shutdown_requested
        assert runtime_one.generation == 0
        retained_domain_callbacks = (
            runtime_one.provider_gateway._config_provider,
            controller_one._provider_config,
            controller_one._select_project_instruction_binding,
            controller_one._confirm_project_instruction_dispatch,
            bridge_one._native_tools_enabled,
        )
        for callback in retained_domain_callbacks:
            assert getattr(callback, "__self__", None) is not chat
            assert chat not in getattr(callback, "args", ()), (
                "a provider/project/native-tools callback retained ChatScreen"
            )

        # ---- leave Console through the real navigation API ---------------
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        assert chat not in app.screen_stack, "Console must actually unmount"
        # Navigation is a view-only detach; domain cancellation is unchanged.
        assert controller_one._shutdown_requested is visit_one_event
        assert not visit_one_event.is_set()
        # ...every screen-owned slot is back at its viewless default...
        assert controller_one.notify_run_outcome is None
        assert controller_one.fleet_wake.delivery_ui_hook is None
        # task-15860 Task 4: the view probe's viewless default is NOT None
        # (its read site reads an unwired probe as IN VIEW). Asserted here
        # through the DECISION the production path makes, after a real
        # navigation -- an unwatched delivery must not be able to report
        # itself as watched and clear the ◈ mark.
        assert (
            controller_one.fleet_wake._conversation_in_view(
                "conv-anything", "sess-anything"
            )
            is False
        ), (
            "with Console genuinely unmounted the runtime still reported the "
            "conversation as being watched"
        )
        assert runtime_one.view is None
        # ...and the runtime itself is untouched and still the app's.
        assert runtime_one.generation == 0, "leaving Console must NOT dispose"
        assert getattr(app, CONSOLE_RUNTIME_ATTR, None) is runtime_one
        assert runtime_one.chat_controller is controller_one
        assert runtime_one.provider_gateway is not None, (
            "the gateway is app-owned now and must not be closed/dropped "
            "on a navigation"
        )

        # ---- return to Console -------------------------------------------
        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await pilot.pause()
        chat_two = app.screen
        assert isinstance(chat_two, ChatScreen), type(chat_two).__name__
        assert chat_two is not chat, "screens are never cached"
        await _wait_for_selector(chat_two, pilot, "#console-native-composer")

        controller_two = chat_two._ensure_console_chat_controller()
        runtime_two = getattr(app, CONSOLE_RUNTIME_ATTR, None)
        assert runtime_two is runtime_one, "the SAME runtime serves visit two"
        assert app.terminal_session_manager is terminal_manager
        assert controller_two is controller_one
        assert runtime_two.chat_store is store_one
        assert runtime_two.agent_bridge is bridge_one
        # Reattaching does not replace or signal the domain cancellation gate.
        assert controller_two._shutdown_requested is visit_one_event
        assert not visit_one_event.is_set()
        # The hooks now answer for the LIVE screen, not the dead one.
        assert controller_two.notify_run_outcome is not None
        assert controller_two.notify_run_outcome.__self__ is chat_two, (
            "a hook is still bound to the previous, unmounted screen"
        )


@pytest.mark.asyncio
async def test_post_unmount_raw_refusal_restores_on_second_console_visit(tmp_path):
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)

    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await pilot.pause()
        await _wait_for_selector(chat, pilot, "#console-native-composer")

        store = chat._ensure_console_chat_store()
        origin_session_id = store.active_session_id
        assert origin_session_id is not None
        runtime = chat._console_runtime()
        controller_a = chat._raw_cli

        source = ConsoleComposerBar()
        assert source.handle_console_key(Key("exclamation_mark", "!")) is True
        assert source.handle_console_key(Key("space", " ")) is True
        source.insert_pasted_text("pwd")
        stash = source.stash_draft_for_send()
        assert stash is not None

        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        assert chat not in app.screen_stack

        controller_a._append_local_error = lambda _session_id, _text: None
        controller_a._refuse(origin_session_id, stash, "test refusal")
        assert runtime.raw_cli_refusal_stash_bank[origin_session_id][0] is stash

        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await pilot.pause()
        chat_two = app.screen
        assert isinstance(chat_two, ChatScreen)
        await _wait_for_selector(chat_two, pilot, "#console-native-composer")

        assert chat_two._console_runtime() is runtime
        assert chat_two._raw_cli is not controller_a
        composer = chat_two.query_one("#console-native-composer", ConsoleComposerBar)
        restored = composer.stash_draft_for_send()
        assert restored is not None
        assert restored.segments == stash.segments
        assert restored.raw_cli_prefix_typed is True
        assert restored.has_paste is True
        classified = classify_console_raw_draft(restored)
        assert classified.kind == "raw"
        assert classified.text == "pwd"
        assert runtime.raw_cli_refusal_stash_bank == {}


@pytest.mark.asyncio
async def test_a_terminal_run_state_after_leaving_does_not_reach_the_dead_screen(
    tmp_path,
):
    """RED (defect): a run settling post-unmount called into a dead view.

    Drives the production path -- `_set_run_state` into a terminal status
    for a NON-active session -- on the controller that SURVIVES the
    navigation, and asserts the unmounted screen's toast never fires.
    Without `detach_view` the slot is still bound to that screen and it
    does.
    """
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)

    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await pilot.pause()
        await _wait_for_selector(chat, pilot, "#console-native-composer")

        controller = chat._ensure_console_chat_controller()
        store = chat._ensure_console_chat_store()
        background = store.create_session(title="background")
        # `create_session` activates what it creates, so this second one
        # leaves a DIFFERENT session viewed -- which is what makes the
        # terminal transition below take the non-active branch that owns
        # `notify_run_outcome`.
        store.create_session(title="viewed")
        assert store.active_session_id != background.id

        reached: list[tuple[str, ConsoleRunStatus]] = []
        original = chat._notify_console_run_outcome
        def broken_dead_view_notification(session_id, status):
            reached.append((session_id, status))
            raise RuntimeError("injected dead-view notification failure")

        chat._notify_console_run_outcome = broken_dead_view_notification
        # Re-bind so the recorder is what the runtime holds for THIS visit.
        chat._console_runtime().attach_view(chat)
        assert controller.notify_run_outcome is not None

        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        assert chat not in app.screen_stack, "Console must actually unmount"

        controller._set_run_state(
            ConsoleRunState(status=ConsoleRunStatus.COMPLETED),
            session_id=background.id,
        )
        await pilot.pause()

        assert reached == [], (
            "a run that settled after the navigation reached the UNMOUNTED "
            f"screen's toast: {reached}"
        )
        chat._notify_console_run_outcome = original


@pytest.mark.asyncio
async def test_a_superseded_screen_never_detaches_the_successors_runtime(tmp_path):
    """The restore-before-unmount order, made explicit.

    `_complete_screen_navigation` constructs the incoming screen and calls
    `restore_state` (which reaches `ensure_chat_store`) BEFORE
    `switch_screen` unmounts the outgoing one, so on a SAME-TARGET
    navigation -- reachable through the `coding` route, which aliases to
    Chat -- the incoming screen attaches FIRST and the outgoing screen
    detaches SECOND. The successor's claim must win: its hooks stay bound
    and its visit Event stays unset.
    """
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)

    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await pilot.pause()
        await _wait_for_selector(chat, pilot, "#console-native-composer")

        controller = chat._ensure_console_chat_controller()
        runtime = getattr(app, CONSOLE_RUNTIME_ATTR, None)
        assert runtime.view is chat

        await app.handle_screen_navigation(NavigateToScreen("coding"))
        await pilot.pause()
        chat_two = app.screen
        assert isinstance(chat_two, ChatScreen), type(chat_two).__name__
        assert chat_two is not chat
        await _wait_for_selector(chat_two, pilot, "#console-native-composer")

        assert runtime.view is chat_two, (
            "the outgoing screen's detach ran anyway and dropped the claim "
            "its successor had already made"
        )
        assert controller.notify_run_outcome is not None, (
            "the outgoing screen cleared a hook its successor had bound"
        )
        assert not controller._shutdown_requested.is_set(), (
            "the outgoing screen's leave_console poisoned the incoming "
            "visit -- a dead Console after a same-target navigation"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_opening_console_during_a_headless_delivery_arms_the_poll(tmp_path):
    """task-15860 Task 4: the mid-delivery freeze, at the REAL mount.

    `delivery_ui_hook` fires exactly once, in `_attempt`, at delivery
    start -- and it is the only thing that arms the 0.2s transcript poll
    for a wake turn (a wake bypasses the user-send worker that normally
    arms it). With the runtime outliving the screen, "delivery start" and
    "view attach" are independent events, so a Console opened DURING a
    delivery that began with no view must be re-armed by the attach
    itself. PR 3a-2 Task 7 measured the cost of not doing it live: a 4+
    minute frozen transcript.

    Driven through the production navigation API, with a control leg
    (return with nothing delivering -> no poll) so the assertion cannot
    pass for the wrong reason.
    """
    app = _build_manually_mounted_console_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)

    async with app.run_test(size=(160, 48)) as pilot:

        async def wait_for_attachment(screen):
            await _wait_for_selector(screen, pilot, "#console-native-composer")
            # TASK-35710: the composer mounts before a deferred full sync
            # finishes. A message-pump pause is not attachment completion.
            # TASK-35833: wait for the reconcile to END, then for one screen
            # message. The cached Console's reconcile skips the view start
            # and arms the poll through the wake hook's `call_later`, so the
            # timer is still unset when `_console_attach_reconciled` flips.
            def reconcile_ended():
                return (
                    screen._console_attach_reconciled
                    and not screen._console_attach_reconcile_running
                )

            for _ in range(50):
                if reconcile_ended():
                    break
                await pilot.pause(0.1)
            assert app.screen is screen and reconcile_ended(), (
                "Console attach reconcile never ended before the poll check "
                "(_console_attach_reconciled and not "
                "_console_attach_reconcile_running): "
                f"reconciled={screen._console_attach_reconciled}, "
                f"running={screen._console_attach_reconcile_running}, "
                f"sync_complete={screen._console_attach_sync_complete}, "
                f"view_started={screen._console_attach_view_started}, "
                f"retry_exhausted={screen._console_attach_reconcile_retry_exhausted}"
            )
            assert await pump_runs(screen, 30.0), (
                "the Console never ran a callback posted after its attach "
                "reconcile ended, so a deferred poll arm could not have run"
            )

        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await pilot.pause()
        await wait_for_attachment(chat)

        controller = chat._ensure_console_chat_controller()
        store = chat._ensure_console_chat_store()
        session_id = store.active_session_id
        assert session_id, "the rig must have an active session"
        wake = controller.fleet_wake

        # -- control leg: leave and return with NOTHING delivering -------
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await pilot.pause()
        control = app.screen
        await wait_for_attachment(control)
        assert control._console_transcript_sync_timer is None, (
            "returning to Console with nothing in flight armed the poll "
            "anyway -- the delivery leg below would prove nothing"
        )

        # -- the real leg: a wake begins while Console is unmounted ------
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        assert control not in app.screen_stack, "Console must actually unmount"
        # Harness precondition ONLY: stand in for `_attempt` having marked
        # a delivery in flight. Everything after this line is production.
        from tldw_chatbook.Chat.console_fleet_wake import _WakeDelivery

        conversation_id = controller._agent_conversation_id(session_id)
        wake._active[conversation_id] = _WakeDelivery(session_id)
        try:
            await app.handle_screen_navigation(NavigateToScreen("chat"))
            await pilot.pause()
            reopened = app.screen
            assert isinstance(reopened, ChatScreen), type(reopened).__name__
            await wait_for_attachment(reopened)

            assert reopened._console_transcript_sync_timer is not None, (
                "Console opened during a wake delivery with no transcript "
                f"poll armed: reconciled={reopened._console_attach_reconciled}, "
                f"delivering={wake.delivering_session_ids()}, "
                f"same_controller={reopened._console_chat_controller is controller}"
            )
        finally:
            wake._active.pop(conversation_id, None)


@pytest.mark.unit
def test_the_runtime_is_disposed_by_the_apps_shutdown_lifecycles():
    """`dispose()` is app-exit work and must be registered as such.

    The runtime survives every navigation now, so nothing else ends it.
    """
    import inspect

    from tldw_chatbook.app import TldwCli

    source = inspect.getsource(TldwCli._shutdown_app_owned_lifecycles)
    assert "_shutdown_console_runtime" in source, source
    disposer = inspect.getsource(TldwCli._shutdown_console_runtime)
    assert "dispose_console_runtime" in disposer, disposer


@pytest.mark.unit
def test_sync_constructed_app_starts_canvas_policy_watch_in_running_lifecycle(
    monkeypatch,
):
    """The real app loop observes disable even when no preview was opened."""
    from tldw_chatbook import app as app_module
    from tldw_chatbook.Canvas import config_policy as canvas_policy_module

    canvas_policy = {"enabled": True}
    monkeypatch.setattr(
        canvas_policy_module,
        "get_canvas_execution_enabled",
        lambda: canvas_policy["enabled"],
    )
    # The factory's constructor patches expire before compose reads config.
    # Scope the splash override to this test; this module shares its profile.
    get_cli_setting = app_module.get_cli_setting

    def no_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return get_cli_setting(section, key, default)

    set_app_global(monkeypatch, "get_cli_setting", no_splash)
    # Shipping CLI construction happens before Textual creates its loop.
    # Home keeps Canvas unwarmed; Console mount itself creates its controller.
    app = _build_test_app(configured_default="home")
    runtime = app.console_runtime
    assert isinstance(runtime, ConsoleRuntime)
    assert runtime._canvas_policy_watch_task is None

    async def exercise_app_lifecycle() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            await asyncio.wait_for(
                asyncio.shield(app._initial_screen_setup_task), timeout=30.0
            )
            assert app.current_tab == "home"
            await _wait_for_selector(app.screen, pilot, "#home-header-line")
            watcher = runtime._canvas_policy_watch_task
            assert watcher is not None
            assert not watcher.done()
            assert runtime.canvas_gateway is None
            assert runtime.canvas_controller is None

            # Starting the lifecycle again must retain the sole watcher.
            runtime.start_async_lifecycles()
            runtime.start_async_lifecycles()
            assert runtime._canvas_policy_watch_task is watcher

            canvas_policy["enabled"] = False
            # Await only the watcher: no gate read is allowed to latch the
            # disabled interval on behalf of the lifecycle under test.
            await asyncio.wait_for(asyncio.shield(watcher), 30)
            canvas_policy["enabled"] = True

            assert runtime.canvas_enabled() is False

        assert runtime._disposed is True
        assert runtime._canvas_policy_watch_task is None
        runtime.start_async_lifecycles()
        assert runtime._canvas_policy_watch_task is None
        await runtime.dispose()
        assert runtime._canvas_policy_watch_task is None

    asyncio.run(exercise_app_lifecycle())


@pytest.mark.unit
def test_raw_cli_runtime_is_app_owned_unarmed_and_reads_config_replacements():
    """The app owns one launch-local arm bit over its latest config object."""
    from tldw_chatbook.app import TldwCli

    initializer = inspect.getsource(TldwCli.__init__)
    config_load = initializer.index("self.app_config = load_settings()")
    raw_runtime = initializer.index("self.raw_cli_runtime")
    next_owner = initializer.index("self.library_new_profile_admission")
    assert config_load < raw_runtime < next_owner, initializer

    app = _build_test_app(config_overrides={"console": {"raw_cli_permitted": True}})
    runtime = app.raw_cli_runtime
    assert runtime.permitted is True
    assert runtime.armed is False

    app.app_config = {"console": {"raw_cli_permitted": "true"}}
    assert runtime.arm().armed is False
    app.app_config = {"console": {"raw_cli_permitted": 1}}
    assert runtime.arm().armed is False
    app.app_config = {"console": {"raw_cli_permitted": True}}
    assert runtime.arm().armed is True
    assert app.raw_cli_runtime is runtime
    runtime.shutdown()


@pytest.mark.unit
def test_terminal_manager_is_app_owned_unarmed_and_reads_config_replacements():
    """The app lazily owns one launch-local Terminal arm over latest config."""
    from tldw_chatbook.app import TldwCli

    initializer = inspect.getsource(TldwCli.__init__)
    config_load = initializer.index("self.app_config = load_settings()")
    terminal_manager = initializer.index("self._terminal_session_manager")
    console_runtime = initializer.index("self.console_runtime")
    assert config_load < terminal_manager < console_runtime, initializer

    app = _build_test_app(config_overrides={"console": {"raw_cli_permitted": True}})
    assert app._terminal_session_manager is None

    from tldw_chatbook.Terminal.session_manager import TerminalSessionManager

    manager = app.terminal_session_manager
    assert isinstance(manager, TerminalSessionManager)
    assert manager.permitted is True
    assert manager.armed is False

    app.app_config = {"console": {"raw_cli_permitted": "true"}}
    assert manager.arm(acknowledge_disclosure=True).armed is False
    app.app_config = {"console": {"raw_cli_permitted": 1}}
    assert manager.arm(acknowledge_disclosure=True).armed is False
    app.app_config = {"console": {"raw_cli_permitted": True}}
    assert manager.arm(acknowledge_disclosure=True).armed is True
    assert app.terminal_session_manager is manager
    manager.disarm()


@pytest.mark.asyncio
async def test_a_console_shutdown_error_still_shuts_down_every_later_owner(
    monkeypatch,
):
    """TASK-40716: a retained cleanup keeps its custody; exit closes the rest."""
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Utils import egress

    ran: list[str] = []

    def owner(name, error=None):
        async def shutdown(*_args, **_kwargs):
            ran.append(name)
            if error is not None:
                raise error

        return shutdown

    unresolved = RuntimeError("workflow_original_shutdown_unresolved")
    for name in (
        "_shutdown_recovery_service",
        "_stop_backup_maintenance_monitor",
        "_shutdown_collections_capture_runtime",
        "_shutdown_notes_sync_runtime",
        "_shutdown_actor_pack_import",
        "_shutdown_actor_pack_export",
        "_shutdown_raw_cli_runtime",
        "_shutdown_terminal_session_manager",
        "_shutdown_console_settings_durability",
        "_shutdown_persona_buddy",
        "_shutdown_console_image_edits",
        "_shutdown_file_notes_session_owner",
    ):
        monkeypatch.setattr(TldwCli, name, owner(name))
    monkeypatch.setattr(
        TldwCli, "_shutdown_console_runtime", owner("console", unresolved)
    )
    monkeypatch.setattr(
        egress, "close_pooled_default_sessions", lambda: ran.append("egress pools")
    )
    app = object.__new__(TldwCli)
    app.change_review_consent_service = SimpleNamespace(
        begin_close=lambda: ran.append("change review close"),
        shutdown=lambda timeout: ran.append("change review shutdown"),
    )
    app._llamacpp_snapshot_service = SimpleNamespace(shutdown=owner("llamacpp"))
    app._audio_cpp_artifact_lease_coordinator = SimpleNamespace(
        shutdown=owner("audio leases")
    )
    app.audio_cpp_model_install_owner = SimpleNamespace(shutdown=owner("audio models"))
    app._meeting_session_owner = SimpleNamespace(
        shutdown=lambda: ran.append("meeting")
    )

    with pytest.raises(RuntimeError, match="workflow_original_shutdown_unresolved"):
        await app._shutdown_app_owned_lifecycles()
    assert ran[ran.index("console") :] == [
        "console",
        "change review shutdown",
        "_shutdown_persona_buddy",
        "llamacpp",
        "audio leases",
        "audio models",
        "meeting",
        "_shutdown_console_image_edits",
        "_shutdown_file_notes_session_owner",
        "egress pools",
    ]


@pytest.mark.asyncio
async def test_a_console_shutdown_error_behind_an_earlier_one_is_logged(
    monkeypatch,
):
    """Only the first owner failure is raised; every later one is logged."""
    from loguru import logger

    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Utils import egress

    async def nothing(*_args, **_kwargs):
        return None

    async def console(*_args, **_kwargs):
        raise LookupError("controlled Console shutdown failure")

    async def lab_close():
        raise RuntimeError("controlled lab close failure")

    for name in (
        "_shutdown_recovery_service",
        "_stop_backup_maintenance_monitor",
        "_shutdown_collections_capture_runtime",
        "_shutdown_notes_sync_runtime",
        "_shutdown_actor_pack_import",
        "_shutdown_actor_pack_export",
        "_shutdown_raw_cli_runtime",
        "_shutdown_terminal_session_manager",
        "_shutdown_console_settings_durability",
        "_shutdown_persona_buddy",
        "_shutdown_console_image_edits",
        "_shutdown_file_notes_session_owner",
    ):
        monkeypatch.setattr(TldwCli, name, nothing)
    monkeypatch.setattr(TldwCli, "_shutdown_console_runtime", console)
    monkeypatch.setattr(egress, "close_pooled_default_sessions", lambda: None)
    app = object.__new__(TldwCli)
    app._chunking_lab_coordinator = SimpleNamespace(close=lab_close)
    app.audio_cpp_model_install_owner = SimpleNamespace(shutdown=nothing)
    app._meeting_session_owner = None
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(str(message)), level="ERROR")
    try:
        with pytest.raises(RuntimeError, match="controlled lab close failure"):
            await app._shutdown_app_owned_lifecycles()
    finally:
        logger.remove(sink)
    assert any(
        "App-owned lifecycle shutdown also failed type=LookupError" in line
        for line in logged
    ), logged


@pytest.mark.asyncio
async def test_raw_cli_runtime_shutdown_is_once_and_precedes_console_shutdown():
    """Both Textual shutdown paths share one raw-runtime shutdown task."""
    from tldw_chatbook.app import TldwCli

    calls: list[str] = []

    class Runtime:
        def shutdown(self) -> object:
            calls.append("raw")
            return object()

    app = object.__new__(TldwCli)
    app.raw_cli_runtime = Runtime()
    app._raw_cli_runtime_shutdown_task = None

    await TldwCli._shutdown_raw_cli_runtime(app)
    await TldwCli._shutdown_raw_cli_runtime(app)

    assert calls == ["raw"]
    source = inspect.getsource(TldwCli._shutdown_app_owned_lifecycles)
    raw = source.index("_shutdown_raw_cli_runtime")
    console = source.index("_shutdown_console_runtime")
    assert raw < console, source


@pytest.mark.asyncio
async def test_terminal_manager_shutdown_is_shared_and_shielded_from_waiter_cancel():
    """One app task owns the five-second drain and final handle closure."""
    from tldw_chatbook.app import TldwCli

    entered = asyncio.Event()
    release = asyncio.Event()
    calls: list[object] = []

    class Manager:
        async def shutdown(self, *, deadline_seconds: float) -> bool:
            calls.append(("shutdown", deadline_seconds))
            entered.set()
            await release.wait()
            return False

        def finalize_shutdown(self) -> None:
            calls.append("finalize")

    app = object.__new__(TldwCli)
    app.terminal_session_manager = Manager()
    app._terminal_session_manager_shutdown_task = None

    first = asyncio.create_task(TldwCli._shutdown_terminal_session_manager(app))
    await asyncio.wait_for(entered.wait(), 30)
    second = asyncio.create_task(TldwCli._shutdown_terminal_session_manager(app))
    await asyncio.sleep(0)

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert calls == [("shutdown", 5.0)]

    release.set()
    await asyncio.wait_for(second, 30)
    assert calls == [("shutdown", 5.0), "finalize"]

    source = inspect.getsource(TldwCli._shutdown_app_owned_lifecycles)
    terminal = source.index("_shutdown_terminal_session_manager")
    console = source.index("_shutdown_console_runtime")
    buddy = source.index("_shutdown_persona_buddy")
    assert terminal < console < buddy, source


@pytest.mark.asyncio
async def test_app_shutdown_drains_and_finalizes_a_real_terminal_manager():
    """The app boundary drives real manager cleanup through finalization."""
    from tldw_chatbook.Terminal.contracts import (
        AdmissionGate,
        BackendIdentity,
        CleanupAttempt,
        CleanupProof,
        TerminalLaunchRequest,
    )
    from tldw_chatbook.Terminal.session_manager import TerminalSessionManager
    from tldw_chatbook.app import TldwCli

    cleanup_entered = threading.Event()
    cleanup_release = threading.Event()

    class Backend:
        def __init__(self) -> None:
            self.finalize_calls = 0

        def start(
            self,
            _request: TerminalLaunchRequest,
            admission: AdmissionGate,
        ) -> BackendIdentity:
            return BackendIdentity(session_id=admission.token)

        def read(self, _maximum: int = 64 * 1024) -> bytes | None:
            return None

        def write(self, _data: bytes) -> None:
            return None

        def resize(self, _columns: int, _rows: int) -> None:
            return None

        def request_priority_close(self) -> None:
            return None

        def cleanup(self, _attempt: CleanupAttempt) -> CleanupProof:
            cleanup_entered.set()
            assert cleanup_release.wait(30)
            return CleanupProof()

        def finalize_shutdown(self) -> None:
            self.finalize_calls += 1

    backend = Backend()
    manager = TerminalSessionManager(lambda: True, lambda: backend)
    manager.arm(acknowledge_disclosure=True)
    created = manager.create_session(
        TerminalLaunchRequest(
            name="app-shutdown-integration",
            shell="default",
            start_directory=str(Path.cwd()),
            columns=80,
            rows=24,
        )
    )
    assert created.admitted is True

    app = object.__new__(TldwCli)
    app.terminal_session_manager = manager
    app._terminal_session_manager_shutdown_task = None

    first = asyncio.create_task(TldwCli._shutdown_terminal_session_manager(app))
    assert await asyncio.to_thread(cleanup_entered.wait, 1)
    second = asyncio.create_task(TldwCli._shutdown_terminal_session_manager(app))

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert backend.finalize_calls == 0

    cleanup_release.set()
    await asyncio.wait_for(second, 30)
    assert backend.finalize_calls == 1


@pytest.mark.unit
def test_persona_buddy_is_app_owned_and_shutdown_after_console_producers():
    """Console producers stop before Buddy drains, which precedes profiles.

    TASK-21103 rewrote what the construction half of this pin means. The
    controller is no longer built inside ``__init__`` — importing it drags
    Persona_Visual and PIL (1.28 s cold) onto the boot path, so the eager
    wiring became the lazy ``persona_buddy_controller`` property over
    ``_build_persona_buddy_controller``. The construction SEMANTICS the old
    pin protected (portrait loader partial over the local persona service)
    moved there intact, and ``__init__`` must stay construction-free. The
    shutdown half is unchanged in meaning: Console producers stop first,
    then Buddy drains — but the disposer must now PEEK the slot rather than
    read the property, or a never-built controller would be constructed
    (importing PIL) purely to be shut down.
    """
    import inspect

    from tldw_chatbook.app import TldwCli

    initializer = inspect.getsource(TldwCli.__init__)
    assert "PersonaBuddyController(" not in initializer, (
        "eager Buddy construction is back in __init__ (TASK-21103 regression)"
    )
    slot = initializer.index("self._persona_buddy_controller")
    # TASK-43755: the construction also passes the tools check's predicate.
    console_runtime = initializer.index("= ConsoleRuntime(")
    assert slot < console_runtime, (
        "the controller slot must exist before ConsoleRuntime reads the "
        "persona_buddy_controller property"
    )

    assert isinstance(
        inspect.getattr_static(TldwCli, "persona_buddy_controller"), property
    )
    builder = inspect.getsource(TldwCli._build_persona_buddy_controller)
    assert "PersonaBuddyController(" in builder, builder
    assert "portrait_loader=partial(" in builder, builder
    assert "load_local_persona_portrait" in builder, builder
    guard = builder.index('"local_character_persona_service"')
    construction = builder.index("PersonaBuddyController(")
    assert guard < construction, builder

    source = inspect.getsource(TldwCli._shutdown_app_owned_lifecycles)
    buddy = source.index("_shutdown_persona_buddy")
    console = source.index("_shutdown_console_runtime")
    assert console < buddy, source
    disposer = inspect.getsource(TldwCli._shutdown_persona_buddy)
    assert "self._persona_buddy_controller" in disposer, disposer
    assert "controller.shutdown()" in disposer, disposer
    assert "self.persona_buddy_controller.shutdown" not in disposer, (
        "shutdown must peek the slot, never the constructing property"
    )


@pytest.mark.unit
def test_lazy_persona_buddy_property_defers_and_ensure_constructs():
    """The lazy controller property's three states behave as designed.

    TASK-21103 behavior pins, on a skeletal ``TldwCli``:

    - disabled preferences: the passive property returns None WITHOUT
      constructing (the every-screen-mount reconcile early-out stays free of
      the Persona_Visual/PIL import);
    - disabled preferences, explicit feature use:
      ``ensure_persona_buddy_controller()`` constructs anyway (this is what
      lets Workbench "Use for Buddy" enable from a disabled state), and the
      passive property then returns the same cached instance;
    - enabled preferences: the first passive read constructs, and the
      construction is cached (same object on the second read).
    - the setter installs a test double the property returns verbatim.
    """
    from tldw_chatbook.app import TldwCli

    def skeleton(enabled: bool) -> TldwCli:
        app = object.__new__(TldwCli)
        app._persona_buddy_controller = None
        app._persona_buddy_controller_lock = threading.Lock()
        app.app_config = {"persona_buddy": {"enabled": enabled}}
        app.local_character_persona_service = object()
        app.chachanotes_db = object()
        app.call_after_refresh = lambda *args, **kwargs: None
        return app

    disabled = skeleton(enabled=False)
    assert disabled.persona_buddy_controller is None
    assert disabled._persona_buddy_controller is None, (
        "the passive property constructed a controller for a disabled profile"
    )

    ensured = disabled.ensure_persona_buddy_controller()
    assert ensured is not None
    assert disabled.persona_buddy_controller is ensured

    enabled = skeleton(enabled=True)
    first = enabled.persona_buddy_controller
    assert first is not None
    assert enabled.persona_buddy_controller is first

    injected = object()
    enabled.persona_buddy_controller = injected
    assert enabled.persona_buddy_controller is injected


@pytest.mark.unit
@pytest.mark.bootstrap_profile
def test_actor_pack_recovery_precedes_character_persona_surfaces(monkeypatch):
    """Cross-store recovery is gated ahead of every affected surface.

    task-21106 rewrote what this pin means. Recovery no longer runs inside
    ``_wire_character_persona_services`` — synchronous SQLite during
    ``__init__`` cost every boot and crashed the test app factory — so the
    old ``local_service < coordinator < recover() < scope`` source ordering
    is gone by design. The guarantee it protected now has three seams, and
    this test pins all of them:

    - the deferred-startup worker kicks ``ensure_actor_pack_recovery`` on a
      thread right after first paint (ahead of any user-driven Console/Buddy
      persona read);
    - the Personas surface awaits the same idempotent gate before its first
      library read (behavioral proof in test_actor_pack_recovery_seam.py);
    - the coordinator itself runs ``ensure_recovered`` before admitting a
      ``create_persona`` mutation, so no caller ordering can bypass it.
    """
    import inspect

    from tldw_chatbook.Actor_Packs.persona_coordinator import (
        PersonaActorPackCoordinator,
    )
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    wiring = inspect.getsource(TldwCli._wire_character_persona_services)
    # TASK-32873: the direct constructor became the factory
    # (build_persona_service) after the backup-recovery participant work;
    # the ORDERING contract is unchanged -- service before coordinator
    # before scope -- only the construction seam moved.
    local_service = wiring.index("build_persona_service(")
    coordinator = wiring.index("PersonaActorPackCoordinator(")
    scope = wiring.index("CharacterPersonaScopeService(")
    assert local_service < coordinator < scope, wiring
    assert ".recover()" not in wiring, (
        "recovery is back on the construction path (task-21106 regression)"
    )

    # TASK-22215 moved the deferred-startup kick behind the boot-worker
    # stagger policy: `_schedule_deferred_startup_work` opens the gate, the
    # policy names the row, and the app's starter table calls the gate's
    # `ensure_actor_pack_recovery`. Recovery is still FIRST in that order --
    # it is a prefetch for a surface that would otherwise run SQLite recovery
    # on the event loop -- and the behavioral proof that it actually runs
    # after first paint lives in Tests/UI/test_actor_pack_recovery_seam.py
    # and Tests/App/test_boot_worker_stagger_policy.py.
    from tldw_chatbook import app_startup
    from tldw_chatbook.Utils.boot_worker_policy import STAGGERED_BOOT_WORKER_KEYS

    deferred = inspect.getsource(app_startup._schedule_deferred_startup_work)
    assert "_start_staggered_boot_workers" in deferred, deferred
    delegated = []
    monkeypatch.setattr(
        app_startup,
        "_schedule_deferred_startup_work",
        lambda app, **dependencies: delegated.append(app),
    )
    app = object()
    TldwCli._schedule_deferred_startup_work(app)
    assert delegated == [app]
    assert STAGGERED_BOOT_WORKER_KEYS[0] == "actor_pack_recovery", (
        f"recovery must stay first in the staggered boot order; observed "
        f"{STAGGERED_BOOT_WORKER_KEYS!r}"
    )
    starters = inspect.getsource(TldwCli.boot_worker_starters)
    assert "ensure_actor_pack_recovery" in starters, starters

    personas_load = inspect.getsource(PersonasScreen._load_after_mount)
    assert "ensure_actor_pack_recovery" in personas_load, personas_load

    create = inspect.getsource(PersonaActorPackCoordinator.create_persona)
    assert create.index("self.ensure_recovered()") < create.index(
        "self._blocked_intent_ids"
    ), create

    # TASK-21103 moved Buddy construction out of ``__init__`` into the lazy
    # ``_build_persona_buddy_controller``. The ordering guarantee this stanza
    # pinned — Buddy is only ever wired to a fully constructed local persona
    # service — is now enforced by the builder itself: it reads the service
    # defensively and defers (returns None, retried on next access) until
    # ``_wire_character_persona_services`` has run.
    builder = inspect.getsource(TldwCli._build_persona_buddy_controller)
    guard = builder.index('"local_character_persona_service"')
    buddy = builder.index("PersonaBuddyController(")
    assert guard < buddy, builder
    assert "PersonaBuddyController(" not in inspect.getsource(TldwCli.__init__)


@pytest.mark.asyncio
async def test_app_fences_console_then_drains_buddy_before_profile_teardown(
    monkeypatch: pytest.MonkeyPatch,
):
    """Repeated cancellation cannot skip either ordered app-owned drain."""
    from textual.app import App

    from tldw_chatbook.app import TldwCli

    terminal_entered = asyncio.Event()
    terminal_release = asyncio.Event()
    console_entered = asyncio.Event()
    console_release = asyncio.Event()
    buddy_entered = asyncio.Event()
    buddy_release = asyncio.Event()
    events: list[str] = []

    class Buddy:
        async def shutdown(self) -> None:
            events.append("buddy-start")
            buddy_entered.set()
            await buddy_release.wait()
            events.append("buddy-finished")

    class ProfileService:
        def teardown(self) -> None:
            events.append("profile-teardown")

    class AsyncOwner:
        async def shutdown(self) -> None:
            events.append("later-owner")

    async def later_lifecycle() -> None:
        events.append("later-lifecycle")

    async def no_op_lifecycle() -> None:
        return None

    terminal_task: asyncio.Task[None] | None = None

    async def terminal_runner() -> None:
        events.append("terminal-start")
        terminal_entered.set()
        await terminal_release.wait()
        events.append("terminal-finished")

    async def shutdown_terminal_manager() -> None:
        nonlocal terminal_task
        if terminal_task is None:
            terminal_task = asyncio.create_task(terminal_runner())
        await asyncio.shield(terminal_task)

    console_task: asyncio.Task[None] | None = None

    async def console_runner() -> None:
        events.append("console-start")
        console_entered.set()
        await console_release.wait()
        events.append("console-finished")

    async def shutdown_console_runtime() -> None:
        nonlocal console_task
        if console_task is None:
            console_task = asyncio.create_task(console_runner())
        await asyncio.shield(console_task)

    app = object.__new__(TldwCli)
    app._persona_buddy_controller_lock = threading.Lock()
    app.persona_buddy_controller = Buddy()
    app._persona_buddy_shutdown_task = None
    app._audio_cpp_artifact_lease_coordinator = None
    app.audio_cpp_model_install_owner = AsyncOwner()
    app._meeting_session_owner = None
    app._shutdown_notes_sync_runtime = no_op_lifecycle
    app._shutdown_raw_cli_runtime = no_op_lifecycle
    app._shutdown_terminal_session_manager = shutdown_terminal_manager
    app._shutdown_console_image_edits = later_lifecycle
    app._shutdown_console_runtime = shutdown_console_runtime
    app._shutdown_file_notes_session_owner = later_lifecycle
    profile_service = ProfileService()

    async def profile_teardown(_app: App[None]) -> None:
        profile_service.teardown()

    monkeypatch.setattr(App, "_shutdown", profile_teardown)
    draining = asyncio.create_task(TldwCli._shutdown(app))
    await asyncio.wait_for(terminal_entered.wait(), 30)
    assert events == ["terminal-start"]
    assert not draining.done()

    draining.cancel()
    await asyncio.sleep(0)
    draining.cancel()
    await asyncio.sleep(0)
    assert not draining.done()
    assert not console_entered.is_set()
    assert not buddy_entered.is_set()

    terminal_release.set()
    await asyncio.wait_for(console_entered.wait(), 30)
    assert events[:3] == [
        "terminal-start",
        "terminal-finished",
        "console-start",
    ]

    console_release.set()
    await asyncio.wait_for(buddy_entered.wait(), 30)
    assert events[2:5] == ["console-start", "console-finished", "buddy-start"]
    assert "profile-teardown" not in events

    buddy_release.set()
    with pytest.raises(asyncio.CancelledError):
        await draining

    assert events.index("terminal-finished") < events.index("console-start")
    assert events.index("console-finished") < events.index("buddy-start")
    assert events.index("buddy-finished") < events.index("profile-teardown")
    assert events[-1] == "profile-teardown"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_clearing_agent_handoff_in_mounted_composer_persists_before_exit(
    tmp_path,
):
    import json
    from Tests.Chat.test_console_chat_start import _create_handoff, _restore_handoff

    app = _build_manually_mounted_console_app(
        config_overrides={"splash_screen": {"enabled": False}}
    )
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    from tldw_chatbook.config import get_cli_setting

    assert get_cli_setting("splash_screen", "enabled", True) is False
    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app.current_tab = "chat"
        await _wait_for_selector(chat, pilot, "#console-native-composer")
        for _ in range(50):
            if chat._console_attach_reconciled:
                break
            await pilot.pause(0.1)
        assert chat._console_attach_reconciled and app.screen is chat
        store = chat._ensure_console_chat_store()
        conversation = _create_handoff(store)
        target = _restore_handoff(store, conversation)
        store.switch_session(target.id)
        chat._session._sync_console_session_draft()
        await chat._sync_native_console_chat_ui()
        composer = chat.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause()
        assert composer.draft_text() == "original"
        await pilot.press("ctrl+u")
        await pilot.pause()
        assert composer.draft_text() == ""
        assert await store.drain_agent_handoff(target.id)
        row = app.chachanotes_db.get_conversation_by_id(conversation)
        handoff = json.loads(row["metadata"])["console_agent_handoff"]
        assert handoff["draft"] == "" and handoff["draft_revision"] == 2


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_accepted_agent_chat_start_has_visible_stop_in_mounted_target(
    tmp_path, _register_runtime_database_owners
):
    from threading import Event
    from textual.widgets import Button
    from Tests.Chat.test_console_chat_start import _native_start_rig

    controller, store, runs, source, target, chain, request = await _native_start_rig(
        tmp_path
    )
    entered, release = Event(), Event()
    original_reply = controller._agent_bridge.run_reply

    def paused_reply(*args, **kwargs):
        entered.set()
        assert release.wait(120)
        return original_reply(*args, **kwargs)

    controller._agent_bridge.run_reply = paused_reply
    app = _build_manually_mounted_console_app(
        config_overrides={"splash_screen": {"enabled": False}}
    )
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    from tldw_chatbook.config import get_cli_setting

    assert get_cli_setting("splash_screen", "enabled", True) is False
    rig_registered = False
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            chat = ChatScreen(app)
            await app.push_screen(chat)
            app.current_tab = "chat"
            await _wait_for_selector(chat, pilot, "#console-native-composer")
            for _ in range(50):
                if chat._console_attach_reconciled:
                    break
                await pilot.pause(0.1)
            assert chat._console_attach_reconciled and app.screen is chat
            runtime = app.console_runtime
            runtime.set_chat_store(store)
            runtime.set_agent_bridge(controller._agent_bridge)
            bind_runtime_app(controller, runtime)
            runtime.set_chat_controller(controller)
            _register_runtime_database_owners(runtime, runs)
            _register_runtime_database_owners(runtime, store.persistence.db)
            rig_registered = True
            try:
                start = asyncio.create_task(controller._chat_start.start(request))
                assert (await start).launch_status == "started"
                assert await asyncio.to_thread(entered.wait, 30)
                store.switch_session(target.id)
                await chat._sync_native_console_chat_ui()
                await pilot.pause()
                await _wait_for_selector(
                    chat, pilot, "#console-stop-generation.console-stop-active"
                )
                stop = chat.query_one("#console-stop-generation", Button)
                assert controller.run_state.status is ConsoleRunStatus.STREAMING
                assert stop.display and stop.region.width > 0
                assert stop.region.right <= stop.parent.region.right
                assert (
                    str(chat.query_one("#console-send-message", Button).label)
                    != "Preparing..."
                )
                assert not chat._console_setup_modal_blocking()
                assert app.screen is chat and runtime.view is chat
                stop_calls = []
                stop_active = controller.stop_active_run

                def observe_stop(*args, **kwargs):
                    result = stop_active(*args, **kwargs)
                    stop_calls.append((store.active_session_id, result))
                    return result

                controller.stop_active_run = observe_stop
                assert not stop.disabled
                assert await pilot.click("#console-stop-generation")
                for _ in range(50):
                    if stop_calls:
                        break
                    await pilot.pause(0.1)
                assert stop_calls == [(target.id, True)], (
                    stop_calls,
                    stop.disabled,
                    str(stop.label),
                    chat._console_setup_modal_blocking(),
                )
                owned = tuple(controller._chat_start.tasks())
                assert owned
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(asyncio.gather(*owned)), 0.5)
                assert target.id in controller.fleet_wake._automatic_primary_claims
                release.set()
                await asyncio.gather(*controller._chat_start.tasks())
                assert (
                    controller.run_state_for(target.id).status
                    is ConsoleRunStatus.STOPPED
                )
                assert runs.automatic_work.snapshot(chain).used["generation"] == 1
            finally:
                release.set()
    finally:
        release.set()
        await controller.shutdown()
        if not rig_registered:
            runs.close()
            store.persistence.db.close_connection()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "test_accepted_agent_chat_start_has_visible_stop_in_mounted_target",
        "test_prepared_native_start_allows_mounted_manual_send",
        "test_native_acceptance_consumes_only_open_target_revision",
    ],
)
async def test_native_rig_mount_failure_retires_unregistered_owners(
    tmp_path, monkeypatch, case, _register_runtime_database_owners
):
    """A failed mount still drains and closes its exact uninstalled rig."""
    import sqlite3
    from contextlib import asynccontextmanager

    from Tests.Chat import test_console_chat_start as rigs

    class MountFailure(Exception):
        pass

    captured = {}
    original_rig = rigs._native_start_rig

    async def capture_rig(path):
        result = await original_rig(path)
        controller, store, runs, *_ = result
        captured.update(
            controller=controller,
            runs=runs,
            chat=store.persistence.db,
            runs_connection=runs._held_connection(),
            chat_connection=store.persistence.db.get_connection(),
        )
        return result

    original_app = _build_manually_mounted_console_app

    def failed_mount_app(**kwargs):
        app = original_app(**kwargs)

        @asynccontextmanager
        async def failed_mount(**_kwargs):
            raise MountFailure
            yield  # pragma: no cover - preserve the async context manager protocol

        monkeypatch.setattr(app, "run_test", failed_mount)
        return app

    monkeypatch.setattr(rigs, "_native_start_rig", capture_rig)
    monkeypatch.setitem(
        globals(), "_build_manually_mounted_console_app", failed_mount_app
    )
    kwargs = {
        "tmp_path": tmp_path,
        "_register_runtime_database_owners": _register_runtime_database_owners,
    }
    if case == "test_native_acceptance_consumes_only_open_target_revision":
        kwargs["later_edit"] = "unchanged"
    try:
        with pytest.raises(MountFailure):
            await globals()[case](**kwargs)
        for connection in (captured["runs_connection"], captured["chat_connection"]):
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
    finally:
        if captured:
            await captured["controller"].shutdown()
            captured["runs"].close()
            captured["chat"].close_connection()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_prepared_native_start_allows_mounted_manual_send(
    tmp_path, _register_runtime_database_owners
):
    from textual.widgets import Button
    from tldw_chatbook.config import get_user_data_dir
    from Tests.Chat.test_console_chat_start import _native_start_rig

    controller, store, runs, source, target, chain, request = await _native_start_rig(
        tmp_path
    )
    entered = asyncio.Event()
    original = controller._resolve_for_send_bounded
    calls = 0

    async def held(selection):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await asyncio.Event().wait()
        return await original(selection)

    controller._resolve_for_send_bounded = held
    app = _build_manually_mounted_console_app(
        config_overrides={"splash_screen": {"enabled": False}},
        user_data_dir=get_user_data_dir(),
    )
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    from tldw_chatbook.config import get_cli_setting

    assert get_cli_setting("splash_screen", "enabled", True) is False
    rig_registered = False
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            chat = ChatScreen(app)
            await app.push_screen(chat)
            app.current_tab = "chat"
            await _wait_for_selector(chat, pilot, "#console-native-composer")
            for _ in range(50):
                if chat._console_attach_reconciled:
                    break
                await pilot.pause(0.1)
            assert chat._console_attach_reconciled and app.screen is chat
            runtime = app.console_runtime
            assert await asyncio.to_thread(controller._scratch_spaces.dispose)
            controller._scratch_spaces = runtime._scratch_spaces
            controller._owns_scratch_spaces = False
            runtime.set_chat_store(store)
            runtime.set_agent_bridge(controller._agent_bridge)
            bind_runtime_app(controller, runtime)
            runtime.set_chat_controller(controller)
            _register_runtime_database_owners(runtime, runs)
            _register_runtime_database_owners(runtime, store.persistence.db)
            rig_registered = True
            store.switch_session(target.id)
            chat._session._sync_console_session_draft()
            await chat._sync_native_console_chat_ui()
            composer = chat.query_one("#console-native-composer", ConsoleComposerBar)
            assert composer.draft_text() == "original"
            from dataclasses import replace

            store.replace_session_settings(
                target.id, chat._session._blank_console_session_settings()
            )
            trust = await app.ensure_local_skill_trust_service()
            assert app.local_skills_service.trust_service is trust
            request = replace(
                request,
                configuration=await controller.capture_turn_configuration_snapshot(
                    target.id,
                    context_provider=chat._session._build_console_turn_execution_context,
                ),
                context_epoch=store.conversation_context_epoch(target.id),
            )
            assert controller._chat_start._target_unchanged(request)
            start = asyncio.create_task(controller._chat_start.start(request))
            try:
                readiness = asyncio.create_task(entered.wait())
                try:
                    done, _ = await asyncio.wait(
                        {readiness, start},
                        timeout=30,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    assert start not in done, start.result()
                    assert readiness in done and readiness.result()
                finally:
                    readiness.cancel()
                    await asyncio.gather(readiness, return_exceptions=True)
                chat._sync_console_composer_action_state(can_save_chatbook=False)
                await pilot.pause()
                send = chat.query_one("#console-send-message", Button)
                assert controller._chat_start.is_prepared(target.id)
                assert not send.disabled and str(send.label).startswith("Send")
                assert not chat._console_setup_modal_blocking()
                assert await pilot.click("#console-send-message")
                assert (await asyncio.wait_for(start, 30)).launch_status == "not_started"
                for _ in range(50):
                    if controller.run_state_for(target.id).status in {
                        ConsoleRunStatus.COMPLETED,
                        ConsoleRunStatus.FAILED,
                    }:
                        break
                    await pilot.pause(0.1)
                rows = store.persistence.db.get_messages_for_conversation(
                    request.conversation_id
                )
                users = [row for row in rows if row["sender"] == "user"]
                assert len(users) == 1 and users[0]["content"] == "original"
                assert "agent_chat_start" not in str(users[0]["metadata_json"])
                assert runs.automatic_work.snapshot(chain).used["generation"] == 0
            finally:
                controller._chat_start.withdraw_prepared(target.id, "test_cleanup")
                await asyncio.gather(start, return_exceptions=True)
    finally:
        await controller.shutdown()
        if not rig_registered:
            runs.close()
            store.persistence.db.close_connection()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_edit",
    [
        "unchanged",
        "caret_only",
        "selection_only",
        "replacement",
        "same_text",
        "switch_away",
    ],
)
async def test_native_acceptance_consumes_only_open_target_revision(
    tmp_path, later_edit, _register_runtime_database_owners
):
    """The accepted handoff cannot resurrect an unchanged visible composer."""
    import json
    from Tests.Chat.test_console_chat_start import _native_start_rig

    controller, store, runs, source, target, chain, request = await _native_start_rig(
        tmp_path
    )
    entered, release = asyncio.Event(), asyncio.Event()
    resolve = controller._resolve_for_send_bounded

    async def held_readiness(selection):
        entered.set()
        await release.wait()
        return await resolve(selection)

    controller._resolve_for_send_bounded = held_readiness
    app = _build_manually_mounted_console_app(
        config_overrides={"splash_screen": {"enabled": False}}
    )
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    from tldw_chatbook.config import get_cli_setting

    assert get_cli_setting("splash_screen", "enabled", True) is False
    rig_registered = False
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            chat = ChatScreen(app)
            await app.push_screen(chat)
            app.current_tab = "chat"
            await _wait_for_selector(chat, pilot, "#console-native-composer")
            for _ in range(50):
                if chat._console_attach_reconciled:
                    break
                await pilot.pause(0.1)
            assert chat._console_attach_reconciled and app.screen is chat
            runtime = app.console_runtime
            runtime.set_chat_store(store)
            runtime.set_agent_bridge(controller._agent_bridge)
            bind_runtime_app(controller, runtime)
            runtime.set_chat_controller(controller)
            _register_runtime_database_owners(runtime, runs)
            _register_runtime_database_owners(runtime, store.persistence.db)
            rig_registered = True
            await chat._sync_native_console_chat_ui()
            composer = chat.query_one("#console-native-composer", ConsoleComposerBar)
            store.switch_session(source.id)
            chat._session._sync_console_session_draft()
            composer.load_draft("source composer sentinel")
            chat._session._sync_console_session_draft()
            assert source.draft == "source composer sentinel"
            source_workspace = source.workspace_id
            from dataclasses import replace

            # Shipping creation persists destination defaults before launch.
            # The minimal ledger rig lacks them; use the actual mounted owner.
            store.replace_session_settings(
                target.id, chat._session._blank_console_session_settings()
            )
            trust = await app.ensure_local_skill_trust_service()
            assert app.local_skills_service.trust_service is trust
            request = replace(
                request,
                configuration=controller.resolve_turn_configuration_snapshot(target.id),
            )
            submit = controller.submit_draft
            results = []

            async def observe_submit(*args, **kwargs):
                result = await submit(*args, **kwargs)
                results.append(result)
                return result

            controller.submit_draft = observe_submit
            start = asyncio.create_task(controller._chat_start.start(request))
            try:
                readiness = asyncio.create_task(entered.wait())
                try:
                    done, _ = await asyncio.wait(
                        {readiness, start},
                        timeout=30,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    assert start not in done, start.result()
                    assert readiness in done and readiness.result(), {
                        "start_done": start.done(),
                        "start_stack": [
                            (frame.f_code.co_name, frame.f_lineno)
                            for frame in start.get_stack()
                        ],
                        "preparation_tasks": [
                            (
                                task.done(),
                                [
                                    (frame.f_code.co_name, frame.f_lineno)
                                    for frame in task.get_stack()
                                ],
                            )
                            for task in controller._chat_start._tasks
                        ],
                    }
                finally:
                    readiness.cancel()
                    await asyncio.gather(readiness, return_exceptions=True)
                # Reattach through the actual mounted lifecycle while the
                # app-owned native preparation is live. The original view
                # reconciled before this rig installed its controller.
                await app.pop_screen()
                store.switch_session(target.id)
                chat = ChatScreen(app)
                await app.push_screen(chat)
                await _wait_for_selector(chat, pilot, "#console-native-composer")
                for _ in range(50):
                    if chat._console_attach_reconciled:
                        break
                    await pilot.pause(0.1)
                assert chat._console_attach_reconciled
                assert chat._console_transcript_sync_timer is not None
                composer = chat.query_one(
                    "#console-native-composer", ConsoleComposerBar
                )
                composer.focus()
                await pilot.pause()
                assert composer.draft_text() == "original"
                assert target.agent_handoff_state == "pending"
                assert controller._chat_start.is_prepared(target.id)
                assert controller._chat_start._target_unchanged(request), {
                    "settings_equal": target.settings
                    == request.configuration.session_settings,
                    "epoch": (
                        store.conversation_context_epoch(target.id),
                        request.context_epoch,
                    ),
                    "revision": (target.agent_handoff_revision, request.draft_revision),
                    "draft": target.draft,
                    "workspace": (target.workspace_id, request.workspace_id),
                    "evidence": controller._has_explicit_staged_evidence(target.id),
                    "attachments": store.pending_attachments(target.id),
                    "prefill": store.session_one_shot_prefill(target.id),
                    "queue": controller.prompt_queue_coordinator.controls_generation(
                        target.id
                    ),
                }
                original_snapshot = composer.capture_draft_snapshot()
                if later_edit == "caret_only":
                    await pilot.press("left")
                elif later_edit == "selection_only":
                    await pilot.press("ctrl+a")
                if later_edit in {"caret_only", "selection_only"}:
                    navigated = composer.capture_draft_snapshot()
                    assert navigated != original_snapshot
                    assert navigated.segments == original_snapshot.segments
                    assert navigated.edit_serial == original_snapshot.edit_serial
                    assert navigated.generation == original_snapshot.generation
                    if later_edit == "caret_only":
                        assert navigated.cursor_index != original_snapshot.cursor_index
                        assert navigated.selection == original_snapshot.selection
                    else:
                        assert navigated.selection != original_snapshot.selection
                        assert navigated.cursor_index == original_snapshot.cursor_index
                publish = store.publish_agent_handoff_consumed

                def after_receipt(session_id, revision):
                    publish(session_id, revision)
                    if later_edit in {"replacement", "same_text"}:
                        # A genuine later revision can have identical text; it
                        # is authored after acceptance and must survive.
                        composer.load_draft(
                            "later target edit"
                            if later_edit == "replacement"
                            else "original"
                        )
                        store.set_session_draft(target.id, composer.draft_text())

                store.publish_agent_handoff_consumed = after_receipt
                if later_edit == "switch_away":
                    chat._session._capture_console_draft_switch_snapshot()
                    assert chat._session._console_draft_switch_snapshot is not None
                release.set()
                outcome = await asyncio.wait_for(start, 30)
                assert outcome.launch_status == "started", (
                    outcome,
                    [result.visible_copy for result in results],
                )
                expected = {
                    "unchanged": "",
                    "caret_only": "",
                    "selection_only": "",
                    "replacement": "later target edit",
                    "same_text": "original",
                    "switch_away": "",
                }[later_edit]
                if later_edit == "switch_away":
                    # Qualify the switch-away save path before same-session
                    # polling can consume the mounted receipt.
                    store.switch_session(source.id)
                    chat._session._sync_console_session_draft()
                    assert target.draft == ""
                    assert composer.draft_text() == "source composer sentinel"
                    store.switch_session(target.id)
                    chat._session._sync_console_session_draft()
                # The other cases observe normal mounted polling before any
                # explicit synchronization saves or switches the target.
                for _ in range(50):
                    await pilot.pause(0.1)
                    if composer.draft_text() == expected:
                        break
                assert composer.draft_text() == expected
                assert target.draft == expected
                from textual.widgets import Static

                painted = composer.query_one("#console-command-visible-text", Static)
                assert painted.region.width > 0
                if later_edit in {
                    "unchanged",
                    "caret_only",
                    "selection_only",
                    "switch_away",
                }:
                    assert "original" not in str(painted.content)
                await asyncio.gather(*controller._chat_start.tasks())
                assert app.focused is composer
                # Another save and navigation cannot put the accepted prompt
                # back into the unchanged target.
                chat._session._sync_console_session_draft()
                store.switch_session(source.id)
                chat._session._sync_console_session_draft()
                await chat._sync_native_console_chat_ui()
                assert composer.draft_text() == "source composer sentinel"
                assert source.draft == "source composer sentinel"
                assert source.workspace_id == source_workspace
                store.switch_session(target.id)
                chat._session._sync_console_session_draft()
                await chat._sync_native_console_chat_ui()
                assert composer.draft_text() == expected and target.draft == expected
                row = store.persistence.db.get_conversation_by_id(
                    request.conversation_id
                )
                handoff = json.loads(row["metadata"])["console_agent_handoff"]
                assert handoff["state"] == "consumed" and handoff["draft"] == ""
                assert handoff["draft_revision"] == 2 and handoff["accepted_attempt_id"]
                users = [
                    row
                    for row in store.persistence.db.get_messages_for_conversation(
                        request.conversation_id
                    )
                    if row["sender"] == "user"
                ]
                assert len(users) == 1 and users[0]["content"] == "original"
                assert "agent_chat_start" in users[0]["metadata_json"]
                assert controller.provider_gateway.calls == 1
                assert runs.automatic_work.snapshot(chain).used["generation"] == 1
                assert not controller._chat_start.tasks()
                assert target.id not in controller.fleet_wake._automatic_primary_claims
            finally:
                release.set()
                await asyncio.gather(start, return_exceptions=True)
    finally:
        release.set()
        await controller.shutdown()
        if not rig_registered:
            runs.close()
            store.persistence.db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_image_retirement_failure_cannot_skip_terminal_and_speech_cleanup(failure):
    calls = []

    async def ready():
        pass

    async def close_images():
        calls.append("images")
        raise failure("image retirement")

    screen = SimpleNamespace(
        _hooks=SimpleNamespace(cancel_pending=lambda: None),
        _release_claimed_conversation_settings_return=lambda: None,
        _console_runtime=lambda: SimpleNamespace(detach_view=lambda *_: calls.append("detach")),
        _flush_sidebar_state_now=ready,
        _finalize_guardian_visit=ready,
        _terminal=SimpleNamespace(detach_workspace=lambda: calls.append("terminal")),
        _message=SimpleNamespace(invalidate_console_speech_context=lambda: calls.append("speech")),
        _console_auto_speak=SimpleNamespace(unmount=lambda: calls.append("auto-speak")),
        _image=SimpleNamespace(
            _recovered_images_close_admission=lambda: calls.append("sealed"),
            _recovered_images_close=close_images,
            _h3_image_edit_registry=lambda: SimpleNamespace(),
        ),
    )
    screen._console_chat_store = None
    screen.app_instance = SimpleNamespace()
    screen._video = SimpleNamespace(_drain_pending_console_videos=lambda: None)
    screen._fleet = SimpleNamespace(_stop_console_fleet_survivor_tick=lambda: None)
    screen._context_spend = SimpleNamespace(_stop_console_cost_ttl_timer=lambda: None)
    screen._stop_console_transcript_sync_timer = lambda: None
    screen._stop_console_environment_poll_timer = lambda: None
    screen._stop_console_credential_poll_timer = lambda: None
    screen._console_draft_spend_refresh = SimpleNamespace(stop=lambda: None)
    screen._teardown_console_roleplay_persistence = ready
    screen._hands_free = SimpleNamespace(teardown=lambda: None, uninstall_console_hands_free_store_tap=lambda: None)
    screen._realtime = SimpleNamespace(teardown=ready)
    screen._dictation = SimpleNamespace(teardown=ready)
    screen._console_original_attempt_previews = {}
    with pytest.raises(failure, match="image retirement"):
        await ChatScreen.on_unmount(screen)
    assert calls[:2] == ["detach", "sealed"]
    assert all(calls.index(name) < calls.index("images") for name in ("terminal", "speech", "auto-speak"))


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("source_stops", [False, True], ids=["complete", "source-stop"])
async def test_cold_native_start_commits_both_receipts(
    tmp_path, _register_runtime_database_owners, source_stops
):
    """A cold handoff keeps its original receipts and preacceptance withdrawal."""
    import json
    from tldw_chatbook.config import get_user_data_dir
    from Tests.Chat.test_console_chat_start import _native_start_rig

    controller, store, runs, source, target, chain, request = await _native_start_rig(
        tmp_path
    )
    app = _build_manually_mounted_console_app(
        config_overrides={"splash_screen": {"enabled": False}},
        user_data_dir=get_user_data_dir(),
    )
    persist_seeded_config(app, "splash_screen")
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    from tldw_chatbook.config import get_cli_setting

    assert get_cli_setting("splash_screen", "enabled", True) is False
    rig_registered = False
    try:
        async with app.run_test(size=(160, 48)):
            # Settle startup's real MCP permission owner before capturing the handoff.
            service = app.unified_mcp_service
            assert await asyncio.to_thread(lambda: service.permission_store) is not None
            runtime = app.console_runtime
            assert await asyncio.to_thread(controller._scratch_spaces.dispose)
            controller._scratch_spaces = runtime._scratch_spaces
            controller._owns_scratch_spaces = False
            runtime.set_chat_store(store)
            runtime.set_agent_bridge(controller._agent_bridge)
            bind_runtime_app(controller, runtime)
            runtime.set_chat_controller(controller)
            _register_runtime_database_owners(runtime, runs)
            _register_runtime_database_owners(runtime, store.persistence.db)
            rig_registered = True
            from dataclasses import replace

            chat = ChatScreen(app)
            # Compose the same IO-free facade used by the Console skill discovery.
            assert app.skills_scope_service is not None
            store.replace_session_settings(
                target.id, chat._session._blank_console_session_settings()
            )
            local_skills = vars(app).get("_local_skills_service")
            assert vars(app).get("_local_skill_trust_service") is None
            assert local_skills is None or vars(local_skills).get("_trust_service") is None
            request = replace(
                request,
                configuration=await controller.capture_turn_configuration_snapshot(
                    target.id,
                    context_provider=chat._session._build_console_turn_execution_context,
                ),
                context_epoch=store.conversation_context_epoch(target.id),
            )
            assert request.configuration.skill_capture_pending
            assert controller._chat_start._target_unchanged(request)
            assert store.active_session_id == source.id
            if source_stops:
                entered = asyncio.Event()

                async def held(_selection):
                    entered.set()
                    await asyncio.Event().wait()

                controller._resolve_for_send_bounded = held
                start = asyncio.create_task(controller._chat_start.start(request))
                try:
                    await asyncio.wait_for(entered.wait(), 30)
                    assert len(runtime._turn_custody) == 1
                    assert controller._chat_start.is_prepared(target.id)
                    controller._signal_stop(session_id=source.id)
                    outcome = await asyncio.wait_for(start, 30)
                    assert outcome.launch_status == "not_started", outcome
                    await asyncio.wait_for(asyncio.gather(*controller._chat_start.tasks()), 30)
                    assert not runtime._turn_custody
                    assert not controller._fleet_wake._automatic_primary_claims
                    assert not controller.prompt_queue_coordinator.controls_generation(target.id)
                    assert runs.automatic_work.snapshot(chain).used["generation"] == 0
                    assert not store.persistence.db.get_messages_for_conversation(
                        request.conversation_id
                    )
                    assert await store.drain_agent_handoff(target.id)
                    assert target.draft == request.opening_prompt
                    return
                finally:
                    controller._chat_start.withdraw_prepared(target.id, "test_cleanup")
                    await asyncio.gather(start, return_exceptions=True)
            outcome = await asyncio.wait_for(controller._chat_start.start(request), 20)
            assert outcome.launch_status == "started", outcome
            await asyncio.wait_for(asyncio.gather(*controller._chat_start.tasks()), 20)
            attempt = runs.automatic_work.read_chat_start_attempt(
                request.attempt_id, owner_id=controller._fleet_wake.runtime_owner_id
            )
            assert attempt.state == "completed"
            assert runs.automatic_work.snapshot(chain).used["generation"] == 1
            db = store.persistence.db
            rows = db.get_messages_for_conversation(request.conversation_id)
            users = [row for row in rows if row["sender"] == "user"]
            assert len(users) == 1 and users[0]["content"] == request.opening_prompt
            metadata = json.loads(users[0]["metadata_json"])
            assert metadata["agent_chat_start"]["attempt_id"] == request.attempt_id
            assert any(
                row["sender"] == "assistant" and row["content"] == "target answer"
                for row in rows
            )
            assert store.active_session_id == source.id
            assert not controller.prompt_queue_coordinator.controls_generation(target.id)
            assert not controller._fleet_wake._automatic_primary_claims
            assert not runtime._turn_custody
            assert not controller._chat_start.tasks()
    finally:
        await controller.shutdown()
        if not rig_registered:
            runs.close()
            store.persistence.db.close_connection()


@pytest.mark.asyncio
async def test_native_prefill_owner_survives_view_detach_and_consumes_before_reopen(
    tmp_path,
):
    from textual.widgets import TextArea

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal import (
        ConsoleReasoningPrefillModal,
    )

    app = _build_test_app()
    _attach_real_dbs(app, tmp_path)
    _configure_native_ready_console(app)
    async with app.run_test(size=(160, 48)) as pilot:
        chat = ChatScreen(app)
        await app.push_screen(chat)
        app._initial_screen_pushed = True
        app.current_tab = "chat"
        await pilot.pause()
        await _wait_for_selector(chat, pilot, "#console-native-composer")
        store = chat._ensure_console_chat_store()
        owner = store.active_session_id
        runtime = chat._console_runtime()
        state = store.reasoning_prefill_state(owner)
        state.set_next(PrefillValue(text="native once"))
        state.reserve("accepted-turn")
        state.begin_attempt("accepted-turn", "attempt")
        await app.handle_screen_navigation(NavigateToScreen("library"))
        await pilot.pause()
        revision = state.editor_revision
        assert state.settle(
            "accepted-turn", attempt_id="attempt", outcome="complete", dispatched=True
        )
        assert state.editor_revision > revision
        await app.handle_screen_navigation(NavigateToScreen("chat"))
        await pilot.pause()
        reopened = app.screen
        await _wait_for_selector(reopened, pilot, "#console-native-composer")
        assert reopened._console_runtime() is runtime
        assert (
            reopened._ensure_console_chat_store().reasoning_prefill_state(owner)
            is state
        )
        await reopened._dispatch_console_command(
            reopened._console_command_registry.parse("/reasoning-prefill")
        )
        await pilot.pause()
        assert isinstance(app.screen, ConsoleReasoningPrefillModal)
        assert app.screen.query_one("#reasoning-next_send-text", TextArea).text == ""
